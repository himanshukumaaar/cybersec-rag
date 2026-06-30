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
    text: str
    metadata: dict[str, Any]
    score: float


class VectorStore:

    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        self._collection = self._client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = Embedder()
        logger.info(
            "VectorStore ready — '{}' has {} chunk(s)",
            CHROMA_COLLECTION_NAME,
            self._collection.count(),
        )

    def add_documents(self, chunks: list[Document]) -> dict[str, int]:
        if not chunks:
            return {"added": 0, "skipped": 0}

        ids, documents, embeddings, metadatas = [], [], [], []
        for chunk in chunks:
            ids.append(self._make_chunk_id(chunk))
            documents.append(chunk.get_content())
            embeddings.append(chunk.embedding)
            metadatas.append(chunk.metadata or {})

        existing = set(self._collection.get(ids=ids)["ids"])
        new_idx = [i for i, cid in enumerate(ids) if cid not in existing]
        skipped = len(ids) - len(new_idx)

        if not new_idx:
            logger.info("All {} chunks already ingested — nothing added", len(ids))
            return {"added": 0, "skipped": skipped}

        for batch_start in range(0, len(new_idx), _ADD_BATCH_SIZE):
            batch = new_idx[batch_start : batch_start + _ADD_BATCH_SIZE]
            self._collection.add(
                ids=[ids[i] for i in batch],
                documents=[documents[i] for i in batch],
                embeddings=[embeddings[i] for i in batch],
                metadatas=[metadatas[i] for i in batch],
            )

        logger.info("Added {} new chunk(s), skipped {} duplicate(s)", len(new_idx), skipped)
        return {"added": len(new_idx), "skipped": skipped}

    def similarity_search(
        self,
        query_text: str,
        top_k: int = TOP_K_RESULTS,
        min_score: float = MIN_SIMILARITY_SCORE,
    ) -> list[RetrievalResult]:
        if self._collection.count() == 0:
            logger.warning("Collection is empty")
            return []

        query_embedding = self._embedder._embed_model.get_text_embedding(query_text)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            score = 1.0 - (distance / 2.0)
            if score >= min_score:
                hits.append(RetrievalResult(text=doc, metadata=meta, score=round(score, 4)))

        hits.sort(key=lambda r: r.score, reverse=True)
        logger.debug("Got {} result(s) above threshold {}", len(hits), min_score)
        return hits

    def get_collection_stats(self) -> dict[str, Any]:
        sources = self._get_unique_sources()
        return {
            "collection_name": CHROMA_COLLECTION_NAME,
            "db_path": CHROMA_DB_PATH,
            "total_chunks": self._collection.count(),
            "unique_sources": len(sources),
        }

    def delete_source(self, source_file: str) -> int:
        results = self._collection.get(
            where={"source_file": source_file},
            include=["documents"],
        )
        ids_to_delete = results["ids"]
        if not ids_to_delete:
            logger.warning("No chunks found for '{}'", source_file)
            return 0
        self._collection.delete(ids=ids_to_delete)
        logger.info("Deleted {} chunk(s) for '{}'", len(ids_to_delete), source_file)
        return len(ids_to_delete)

    def list_sources(self) -> list[dict[str, Any]]:
        sources = self._get_unique_sources()
        return sorted(
            [
                {
                    "filename": src,
                    "chunk_count": data["chunk_count"],
                    "ingested_at": data.get("ingested_at", "unknown"),
                }
                for src, data in sources.items()
            ],
            key=lambda x: x["filename"],
        )

    @staticmethod
    def _make_chunk_id(chunk: Document) -> str:
        meta = chunk.metadata or {}
        raw = f"{meta.get('source_file', 'unknown')}::{meta.get('chunk_index', 0)}"
        return hashlib.md5(raw.encode()).hexdigest()

    def _get_unique_sources(self) -> dict[str, Any]:
        if self._collection.count() == 0:
            return {}

        sources: dict[str, Any] = {}
        for meta in self._collection.get(include=["metadatas"])["metadatas"]:
            src = meta.get("source_file", "unknown")
            if src not in sources:
                sources[src] = {"chunk_count": 0, "ingested_at": meta.get("ingested_at", "unknown")}
            sources[src]["chunk_count"] += 1
        return sources
