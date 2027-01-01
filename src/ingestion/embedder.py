import math
import threading
from typing import Any

from llama_index.core import Document

from config import (
    EMBEDDING_MODEL,
    HUGGINGFACE_EMBEDDING_MODEL,
    OPENAI_API_KEY,
    OPENAI_EMBEDDING_MODEL,
)
from src.utils.logger import logger

_BATCH_SIZE = 100
_MODEL_CACHE: dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()


def get_configured_embedding_model_id() -> str:
    provider = EMBEDDING_MODEL.strip().lower()
    if provider == "openai":
        return f"openai:{OPENAI_EMBEDDING_MODEL}"
    if provider == "huggingface":
        return f"huggingface:{HUGGINGFACE_EMBEDDING_MODEL}"
    raise ValueError(
        f"Unsupported EMBEDDING_MODEL '{EMBEDDING_MODEL}'. Use 'openai' or 'huggingface'."
    )


def clear_model_cache() -> None:
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


class Embedder:

    def __init__(self) -> None:
        self._model_id = get_configured_embedding_model_id()
        self._embed_model = self._get_or_build_model(self._model_id)
        logger.info("Embedder ready: {}", self._model_id)

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_query(self, query_text: str) -> list[float]:
        if not query_text.strip():
            raise ValueError("Query text must not be empty.")
        vector = self._embed_model.get_text_embedding(query_text)
        return self._validate_vector(vector)

    def embed_chunks(self, chunks: list[Document]) -> list[Document]:
        if not chunks:
            return chunks

        total_batches = math.ceil(len(chunks) / _BATCH_SIZE)
        logger.info("Embedding {} chunk(s) in {} batch(es)", len(chunks), total_batches)

        embedded: list[Document] = []
        expected_dim: int | None = None
        for batch_num, start in enumerate(range(0, len(chunks), _BATCH_SIZE), start=1):
            batch = chunks[start : start + _BATCH_SIZE]
            texts = [doc.get_content() for doc in batch]

            logger.debug("Batch {}/{} ({} chunks)", batch_num, total_batches, len(batch))
            vectors = self._embed_model.get_text_embedding_batch(texts)
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Embedding count mismatch: expected {len(batch)}, got {len(vectors)}."
                )

            for doc, vector in zip(batch, vectors):
                clean = self._validate_vector(vector)
                if expected_dim is None:
                    expected_dim = len(clean)
                elif len(clean) != expected_dim:
                    raise RuntimeError(
                        f"Inconsistent embedding dimensions: expected {expected_dim}, got {len(clean)}."
                    )
                doc.embedding = clean
            embedded.extend(batch)

        logger.info("Done — embedded {} chunk(s)", len(embedded))
        return embedded

    @staticmethod
    def _validate_vector(vector: Any) -> list[float]:
        if not isinstance(vector, (list, tuple)) or len(vector) == 0:
            raise RuntimeError("Embedding model returned an empty vector.")
        clean: list[float] = []
        for value in vector:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise RuntimeError("Embedding model returned an invalid non-finite value.")
            clean.append(float(value))
        return clean

    @classmethod
    def _get_or_build_model(cls, model_id: str) -> Any:
        with _CACHE_LOCK:
            if model_id in _MODEL_CACHE:
                return _MODEL_CACHE[model_id]
            model = cls._build_embed_model()
            _MODEL_CACHE[model_id] = model
            return model

    @classmethod
    def _build_embed_model(cls) -> Any:
        provider = EMBEDDING_MODEL.strip().lower()
        if provider == "openai":
            return cls._build_openai_embedder()
        if provider == "huggingface":
            return cls._build_hf_embedder()
        raise ValueError(
            f"Unsupported EMBEDDING_MODEL '{EMBEDDING_MODEL}'. Use 'openai' or 'huggingface'."
        )

    @staticmethod
    def _build_openai_embedder() -> Any:
        if not OPENAI_API_KEY:
            raise RuntimeError(
                "EMBEDDING_MODEL is set to 'openai' but OPENAI_API_KEY is not set. "
                "Set OPENAI_API_KEY or explicitly set EMBEDDING_MODEL=huggingface."
            )
        try:
            from llama_index.embeddings.openai import OpenAIEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI embedding package is not installed. Run: pip install llama-index-embeddings-openai"
            ) from exc
        try:
            logger.info("Using OpenAI embeddings: {}", OPENAI_EMBEDDING_MODEL)
            return OpenAIEmbedding(model=OPENAI_EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize OpenAI embedding model '{OPENAI_EMBEDDING_MODEL}': {exc}"
            ) from exc

    @staticmethod
    def _build_hf_embedder() -> Any:
        try:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "HuggingFace embedding dependencies are not installed. "
                "Install llama-index-embeddings-huggingface and sentence-transformers."
            ) from exc
        try:
            logger.info("Using HuggingFace embeddings: {}", HUGGINGFACE_EMBEDDING_MODEL)
            return HuggingFaceEmbedding(model_name=HUGGINGFACE_EMBEDDING_MODEL)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize HuggingFace embedding model '{HUGGINGFACE_EMBEDDING_MODEL}': {exc}"
            ) from exc

