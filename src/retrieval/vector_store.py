"""
Vector store: persistent ChromaDB collection for cybersecurity knowledge chunks.
Handles idempotent ingestion, cosine-similarity search, source management,
and collection statistics.
"""

import hashlib
from dataclasses import dataclass
from typing import Any

import chromadb
from llama_index.core import Document

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_PATH,
    MIN_SIMILARITY_SCORE,
    TOP_K_RESULTS,
)
from src.ingestion.embedder import Embedder
from src.utils.logger import logger

_ADD_BATCH_SIZE = 500


@dataclass
class RetrievalResult:
    """A single retrieved chunk with its metadata and similarity score."""

    text: str
    metadata: dict[str, Any]
    score: float


class VectorStore:
    """Manages the ChromaDB persistent vector collection."""

    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self._collection = self._client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = Embedder()
        logger.info(
            "VectorStore ready — collection '{}' has {} document(s)",
            CHROMA_COLLECTION_NAME,
            self._collection.count(),
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def add_documents(self, chunks: list[Document]) -> dict[str, int]:
        """Add embedded chunks to the collection, skipping duplicates.

        Chunk IDs are derived from source_file + chunk_index so re-ingesting
        the same file is always idempotent.

        Args:
            chunks: Embedded Document objects (output from Embedder.embed_chunks).

        Returns:
            Dict with keys 'added' and 'skipped'.
        """
        if not chunks:
            return {"added": 0, "skipped": 0}

        ids, documents, embeddings, metadatas = [], [], [], []
        for chunk in chunks:
            chunk_id = self._make_chunk_id(chunk)
            ids.append(chunk_id)
            documents.append(chunk.get_content())
            embeddings.append(chunk.embedding)
            metadatas.append(chunk.metadata or {})

        # Find which IDs already exist
        existing = set(self._collection.get(ids=ids)["ids"])
        new_mask = [i for i, cid in enumerate(ids) if cid not in existing]
        skipped = len(ids) - len(new_mask)

        if not new_mask:
            logger.info("All {} chunks already ingested — skipping", len(ids))
            return {"added": 0, "skipped": skipped}

        # Batch-insert new chunks
        for batch_start in range(0, len(new_mask), _ADD_BATCH_SIZE):
            batch_idx = new_mask[batch_start : batch_start + _ADD_BATCH_SIZE]
            self._collection.add(
                ids=[ids[i] for i in batch_idx],
                documents=[documents[i] for i in batch_idx],
                embeddings=[embeddings[i] for i in batch_idx],
                metadatas=[metadatas[i] for i in batch_idx],
            )

        logger.info("Added {} new chunk(s), skipped {} duplicate(s)", len(new_mask), skipped)
        return {"added": len(new_mask), "skipped": skipped}

    def similarity_search(
        self,
        query_text: str,
        top_k: int = TOP_K_RESULTS,
        min_score: float = MIN_SIMILARITY_SCORE,
    ) -> list[RetrievalResult]:
        """Embed a query and return the top-k most similar chunks.

        Args:
            query_text: The user's question.
            top_k: Maximum number of chunks to retrieve.
            min_score: Minimum cosine similarity threshold (0–1).

        Returns:
            List of RetrievalResult objects sorted by score descending.
        """
        if self._collection.count() == 0:
            logger.warning("Collection is empty — no results to return")
            return []

        query_embedding = self._embedder._embed_model.get_text_embedding(query_text)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieval_results: list[RetrievalResult] = []
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            score = 1.0 - (distance / 2.0)
            if score >= min_score:
                retrieval_results.append(
                    RetrievalResult(text=doc, metadata=meta, score=round(score, 4))
                )

        retrieval_results.sort(key=lambda r: r.score, reverse=True)
        logger.debug("Query returned {} result(s) above min_score {}", len(retrieval_results), min_score)
        return retrieval_results

    def get_collection_stats(self) -> dict[str, Any]:
        """Return high-level statistics about the collection.

        Returns:
            Dict with total_documents, unique_sources, collection_name, db_path.
        """
        total = self._collection.count()
        sources = self._get_unique_sources()
        return {
            "collection_name": CHROMA_COLLECTION_NAME,
            "db_path": CHROMA_DB_PATH,
            "total_chunks": total,
            "unique_sources": len(sources),
        }

    def delete_source(self, source_file: str) -> int:
        """Delete all chunks belonging to a specific source file.

        Args:
            source_file: The filename (as stored in metadata) to remove.

        Returns:
            Number of chunks deleted.
        """
        results = self._collection.get(
            where={"source_file": source_file},
            include=["documents"],
        )
        ids_to_delete = results["ids"]
        if not ids_to_delete:
            logger.warning("No chunks found for source '{}'", source_file)
            return 0
        self._collection.delete(ids=ids_to_delete)
        logger.info("Deleted {} chunk(s) for source '{}'", len(ids_to_delete), source_file)
        return len(ids_to_delete)

    def list_sources(self) -> list[dict[str, Any]]:
        """Return a list of all unique source files with their chunk counts.

        Returns:
            List of dicts: {filename, chunk_count, ingested_at}.
        """
        sources = self._get_unique_sources()
        result = []
        for src, data in sources.items():
            result.append(
                {
                    "filename": src,
                    "chunk_count": data["chunk_count"],
                    "ingested_at": data.get("ingested_at", "unknown"),
                }
            )
        return sorted(result, key=lambda x: x["filename"])

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _make_chunk_id(chunk: Document) -> str:
        """Deterministic chunk ID from source_file + chunk_index."""
        meta = chunk.metadata or {}
        source = meta.get("source_file", "unknown")
        idx = meta.get("chunk_index", 0)
        raw = f"{source}::{idx}"
        return hashlib.md5(raw.encode()).hexdigest()  # noqa: S324

    def _get_unique_sources(self) -> dict[str, Any]:
        """Aggregate per-source statistics from collection metadata."""
        if self._collection.count() == 0:
            return {}

        all_meta = self._collection.get(include=["metadatas"])["metadatas"]
        sources: dict[str, Any] = {}
        for meta in all_meta:
            src = meta.get("source_file", "unknown")
            if src not in sources:
                sources[src] = {
                    "chunk_count": 0,
                    "ingested_at": meta.get("ingested_at", "unknown"),
                }
            sources[src]["chunk_count"] += 1
        return sources
