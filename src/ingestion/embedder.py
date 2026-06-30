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

    def __init__(self) -> None:
        self._embed_model = self._build_embed_model()
        logger.info("Embedder ready: {}", self._embed_model.__class__.__name__)

    def embed_chunks(self, chunks: list[Document]) -> list[Document]:
        if not chunks:
            return chunks

        total_batches = math.ceil(len(chunks) / _BATCH_SIZE)
        logger.info("Embedding {} chunk(s) in {} batch(es)", len(chunks), total_batches)

        embedded: list[Document] = []
        for batch_num, start in enumerate(range(0, len(chunks), _BATCH_SIZE), start=1):
            batch = chunks[start : start + _BATCH_SIZE]
            texts = [doc.get_content() for doc in batch]

            logger.debug("Batch {}/{} ({} chunks)", batch_num, total_batches, len(batch))
            vectors = self._embed_model.get_text_embedding_batch(texts)

            for doc, vector in zip(batch, vectors):
                doc.embedding = vector
            embedded.extend(batch)

        logger.info("Done — embedded {} chunk(s)", len(embedded))
        return embedded

    def _build_embed_model(self) -> Any:
        use_openai = EMBEDDING_MODEL.lower() == "openai" and bool(OPENAI_API_KEY)

        if use_openai:
            try:
                from llama_index.embeddings.openai import OpenAIEmbedding
                logger.info("Using OpenAI embeddings: {}", OPENAI_EMBEDDING_MODEL)
                return OpenAIEmbedding(model=OPENAI_EMBEDDING_MODEL, api_key=OPENAI_API_KEY)
            except Exception as exc:
                logger.warning("OpenAI embedder failed ({}), falling back to HuggingFace", exc)

        return self._build_hf_embedder()

    @staticmethod
    def _build_hf_embedder() -> Any:
        try:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            logger.info("Using HuggingFace embeddings: {}", HUGGINGFACE_EMBEDDING_MODEL)
            return HuggingFaceEmbedding(model_name=HUGGINGFACE_EMBEDDING_MODEL)
        except ImportError:
            raise RuntimeError(
                "No embedding model available. Set OPENAI_API_KEY or install sentence-transformers."
            )
