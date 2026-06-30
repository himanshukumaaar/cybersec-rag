"""
Embedder: generates embedding vectors for document chunks.
Uses OpenAI text-embedding-3-small by default; falls back to
HuggingFace BAAI/bge-small-en-v1.5 when no OpenAI key is configured.
"""

import math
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


class Embedder:
    """Embeds LlamaIndex Document chunks using OpenAI or HuggingFace models."""

    def __init__(self) -> None:
        self._embed_model = self._build_embed_model()
        logger.info("Embedder initialised with model: {}", self._embed_model.__class__.__name__)

    # ── Public API ─────────────────────────────────────────────────────────────

    def embed_chunks(self, chunks: list[Document]) -> list[Document]:
        """Attach embedding vectors to a list of Document chunks.

        Processes chunks in batches of 100 to respect API rate limits.

        Args:
            chunks: List of LlamaIndex Document objects (output from TextChunker).

        Returns:
            Same list with `embedding` attribute populated on each Document.
        """
        if not chunks:
            return chunks

        total_batches = math.ceil(len(chunks) / _BATCH_SIZE)
        logger.info("Embedding {} chunk(s) in {} batch(es)…", len(chunks), total_batches)

        embedded: list[Document] = []
        for batch_num, start in enumerate(range(0, len(chunks), _BATCH_SIZE), start=1):
            batch = chunks[start : start + _BATCH_SIZE]
            texts = [doc.get_content() for doc in batch]

            logger.debug("Embedding batch {}/{} ({} chunks)…", batch_num, total_batches, len(batch))
            vectors = self._embed_model.get_text_embedding_batch(texts)

            for doc, vector in zip(batch, vectors):
                doc.embedding = vector
            embedded.extend(batch)

        logger.info("Finished embedding {} chunk(s)", len(embedded))
        return embedded

    # ── Private helpers ────────────────────────────────────────────────────────

    def _build_embed_model(self) -> Any:
        """Instantiate the embedding model based on config.

        Returns OpenAI embedder if OPENAI_API_KEY is set and EMBEDDING_MODEL
        is 'openai'; otherwise falls back to HuggingFace.
        """
        use_openai = EMBEDDING_MODEL.lower() == "openai" and bool(OPENAI_API_KEY)

        if use_openai:
            try:
                from llama_index.embeddings.openai import OpenAIEmbedding  # type: ignore

                logger.info("Using OpenAI embedding model: {}", OPENAI_EMBEDDING_MODEL)
                return OpenAIEmbedding(
                    model=OPENAI_EMBEDDING_MODEL,
                    api_key=OPENAI_API_KEY,
                )
            except Exception as exc:
                logger.warning("Failed to initialise OpenAI embedder ({}). Falling back to HuggingFace.", exc)

        return self._build_huggingface_embedder()

    @staticmethod
    def _build_huggingface_embedder() -> Any:
        """Build HuggingFace local embedder (downloads model on first use ~130 MB)."""
        try:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # type: ignore

            logger.info("Using HuggingFace embedding model: {}", HUGGINGFACE_EMBEDDING_MODEL)
            return HuggingFaceEmbedding(model_name=HUGGINGFACE_EMBEDDING_MODEL)
        except ImportError:
            raise RuntimeError(
                "Neither OpenAI key nor HuggingFace dependencies are available. "
                "Set OPENAI_API_KEY in .env or install sentence-transformers."
            )
