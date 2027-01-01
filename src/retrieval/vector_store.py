import hashlib
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from llama_index.core import Document

from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DB_PATH,
    MIN_SIMILARITY_SCORE,
    TOP_K_RESULTS,
)
from src.ingestion.embedder import Embedder, get_configured_embedding_model_id
from src.utils.logger import logger

_ADD_BATCH_SIZE = 500
_COLLECTION_MAX_LEN = 63
_DISTANCE_TOLERANCE = 1e-6


@dataclass
class RetrievalResult:
    text: str
    metadata: dict[str, Any]
    score: float


def _normalize_source_path(raw: str) -> str:
    if not raw or raw == "unknown":
        return "unknown"
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate.resolve().as_posix()
    return os.path.normpath(raw).replace("\\", "/")


def _validate_embedding(vector: Any) -> list[float]:
    if not isinstance(vector, (list, tuple)) or len(vector) == 0:
        raise ValueError("Embedding vector must be a non-empty sequence of numbers.")
    validated: list[float] = []
    for val in vector:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError("Embedding vector contains an invalid non-finite value.")
        validated.append(float(val))
    return validated


def _validate_distance(distance: Any) -> float:
    if isinstance(distance, bool) or not isinstance(distance, (int, float)):
        raise ValueError("Vector store returned a non-numeric cosine distance.")
    value = float(distance)
    if not math.isfinite(value):
        raise ValueError("Vector store returned a non-finite cosine distance.")
    if value < -_DISTANCE_TOLERANCE or value > 2.0 + _DISTANCE_TOLERANCE:
        raise ValueError(f"Vector store returned an out-of-range cosine distance: {value}")
    return min(2.0, max(0.0, value))


def build_collection_name(base_name: str, model_id: str) -> str:
    sanitized_base = re.sub(r"[^a-zA-Z0-9._-]+", "_", base_name).strip("._-") or "cybersec"
    sanitized_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("._-").lower()
    candidate = f"{sanitized_base}_{sanitized_model}"
    if len(candidate) <= _COLLECTION_MAX_LEN:
        return candidate
    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:8]
    prefix_len = _COLLECTION_MAX_LEN - len(digest) - 1
    trimmed = candidate[:prefix_len].rstrip("._-")
    return f"{trimmed}_{digest}"


class VectorStore:

    def __init__(
        self,
        db_path: str | None = None,
        collection_name: str | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        self._db_path = db_path or CHROMA_DB_PATH
        self._embedder = embedder or Embedder()
        model_id = getattr(self._embedder, "model_id", None) or get_configured_embedding_model_id()
        self._collection_name = collection_name or build_collection_name(
            CHROMA_COLLECTION_NAME, model_id
        )
        self._client = chromadb.PersistentClient(path=self._db_path)
        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine", "embedding_model": model_id},
        )
        logger.info(
            "VectorStore ready — '{}' has {} chunk(s)",
            self._collection_name,
            self._collection.count(),
        )

    @property
    def collection_name(self) -> str:
        return self._collection_name

    @property
    def embedder(self) -> Embedder:
        return self._embedder

    def embed_chunks(self, chunks: list[Document]) -> list[Document]:
        return self._embedder.embed_chunks(chunks)

    def add_documents(self, chunks: list[Document]) -> dict[str, int]:
        if not chunks:
            return {"added": 0, "skipped": 0, "deleted": 0}

        grouped: dict[str, list[tuple[str, str, list[float], dict[str, Any]]]] = defaultdict(list)
        expected_dim: int | None = None
        for chunk in chunks:
            meta = dict(chunk.metadata or {})
            source_file = str(meta.get("source_file", "unknown"))
            source_path = _normalize_source_path(str(meta.get("source_path") or source_file))
            text = chunk.get_content()
            vector = _validate_embedding(chunk.embedding)
            if expected_dim is None:
                expected_dim = len(vector)
            elif len(vector) != expected_dim:
                raise ValueError(
                    f"Inconsistent embedding dimensions: expected {expected_dim}, got {len(vector)}."
                )
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            meta["source_file"] = source_file
            meta["source_path"] = source_path
            meta["content_hash"] = content_hash
            chunk_id = self._make_chunk_id(text, meta)
            grouped[source_path].append((chunk_id, text, vector, meta))

        total_added = 0
        total_skipped = 0
        total_deleted = 0

        for source_path, entries in grouped.items():
            deduped_entries: dict[str, tuple[str, str, list[float], dict[str, Any]]] = {}
            for entry in entries:
                deduped_entries[entry[0]] = entry
            incoming_ids = set(deduped_entries.keys())
            existing_ids = set(
                self._collection.get(where={"source_path": source_path}, include=[])["ids"]
            )

            new_ids = [cid for cid in deduped_entries if cid not in existing_ids]
            total_skipped += len(entries) - len(new_ids)
            inserted_ids: list[str] = []

            try:
                for batch_start in range(0, len(new_ids), _ADD_BATCH_SIZE):
                    batch_ids = new_ids[batch_start : batch_start + _ADD_BATCH_SIZE]
                    batch_items = [deduped_entries[cid] for cid in batch_ids]
                    self._collection.add(
                        ids=[item[0] for item in batch_items],
                        documents=[item[1] for item in batch_items],
                        embeddings=[item[2] for item in batch_items],
                        metadatas=[item[3] for item in batch_items],
                    )
                    inserted_ids.extend(batch_ids)
            except Exception:
                if inserted_ids:
                    try:
                        self._collection.delete(ids=inserted_ids)
                    except Exception:
                        logger.warning("Failed to roll back partial ingestion for '{}'", source_path)
                raise

            total_added += len(inserted_ids)

            stale_ids = list(existing_ids - incoming_ids)
            if stale_ids:
                self._collection.delete(ids=stale_ids)
                total_deleted += len(stale_ids)

        logger.info(
            "Stored chunks — added: {}, skipped: {}, deleted stale: {}",
            total_added,
            total_skipped,
            total_deleted,
        )
        return {"added": total_added, "skipped": total_skipped, "deleted": total_deleted}

    def similarity_search(
        self,
        query_text: str,
        top_k: int = TOP_K_RESULTS,
        min_score: float = MIN_SIMILARITY_SCORE,
    ) -> list[RetrievalResult]:
        if self._collection.count() == 0:
            logger.warning("Collection is empty")
            return []

        query_embedding = _validate_embedding(self._embedder.embed_query(query_text))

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
            clean_distance = _validate_distance(distance)
            score = round(1.0 - clean_distance, 4)
            if score >= min_score:
                hits.append(RetrievalResult(text=doc, metadata=meta, score=score))

        hits.sort(key=lambda r: r.score, reverse=True)
        logger.debug("Got {} result(s) above threshold {}", len(hits), min_score)
        return hits

    def get_collection_stats(self) -> dict[str, Any]:
        sources = self._get_unique_sources()
        return {
            "collection_name": self._collection_name,
            "db_path": self._db_path,
            "total_chunks": self._collection.count(),
            "unique_sources": len(sources),
        }

    def delete_source(self, source_identifier: str) -> int:
        normalized = _normalize_source_path(source_identifier)
        results = self._collection.get(
            where={"source_path": normalized},
            include=[],
        )
        ids_to_delete = results["ids"]

        if not ids_to_delete:
            by_name = self._collection.get(
                where={"source_file": source_identifier},
                include=["metadatas"],
            )
            matching_paths = sorted(
                {
                    str(meta.get("source_path") or meta.get("source_file", "unknown"))
                    for meta in (by_name["metadatas"] or [])
                }
            )
            if len(matching_paths) > 1:
                raise ValueError(
                    f"Multiple sources share filename '{source_identifier}'. "
                    f"Pass a full source path: {', '.join(matching_paths)}"
                )
            ids_to_delete = by_name["ids"]

        if not ids_to_delete:
            logger.warning("No chunks found for '{}'", source_identifier)
            return 0
        self._collection.delete(ids=ids_to_delete)
        logger.info("Deleted {} chunk(s) for '{}'", len(ids_to_delete), source_identifier)
        return len(ids_to_delete)

    def list_sources(self) -> list[dict[str, Any]]:
        sources = self._get_unique_sources()
        return sorted(
            [
                {
                    "source_path": src_path,
                    "filename": data["filename"],
                    "chunk_count": data["chunk_count"],
                    "ingested_at": data.get("ingested_at", "unknown"),
                }
                for src_path, data in sources.items()
            ],
            key=lambda x: x["source_path"],
        )

    @staticmethod
    def _make_chunk_id(chunk_or_text: Document | str, metadata: dict[str, Any] | None = None) -> str:
        if isinstance(chunk_or_text, Document):
            text = chunk_or_text.get_content()
            meta = chunk_or_text.metadata or {}
        else:
            text = chunk_or_text
            meta = metadata or {}

        source_key = _normalize_source_path(str(meta.get("source_path") or meta.get("source_file", "unknown")))
        if "page_number" in meta:
            location = f"page:{meta['page_number']}"
        elif meta.get("heading"):
            location = f"heading:{meta['heading']}"
        elif "line_start" in meta:
            location = f"line:{meta['line_start']}"
        else:
            location = "none"

        chunk_index = meta.get("chunk_index", 0)
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        raw = f"{source_key}::{location}::{chunk_index}::{content_hash}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _get_unique_sources(self) -> dict[str, Any]:
        if self._collection.count() == 0:
            return {}

        sources: dict[str, Any] = {}
        for meta in self._collection.get(include=["metadatas"])["metadatas"]:
            src_path = str(meta.get("source_path") or meta.get("source_file", "unknown"))
            filename = str(meta.get("source_file", src_path))
            if src_path not in sources:
                sources[src_path] = {
                    "filename": filename,
                    "chunk_count": 0,
                    "ingested_at": meta.get("ingested_at", "unknown"),
                }
            sources[src_path]["chunk_count"] += 1
        return sources

