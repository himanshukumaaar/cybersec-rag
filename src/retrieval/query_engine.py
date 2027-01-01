from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from llama_index.core import Document

from config import (
    LLM_PROVIDER,
    MAX_QUESTION_LENGTH,
    MIN_SIMILARITY_SCORE,
    TOP_K_RESULTS,
)
from src.llm.response import LLMResponse
from src.retrieval.vector_store import RetrievalResult, VectorStore
from src.utils.logger import logger

_NO_RESULTS_MESSAGE = (
    "No relevant content found in your uploaded notes for this question. "
    "Try uploading more documents or rephrasing your query."
)


@dataclass
class QueryResult:
    question: str
    answer: str
    sources: list[dict[str, Any]]
    similarity_scores: list[float]
    tokens_used: int
    model: str


class QueryEngine:

    def __init__(
        self,
        provider: str | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self._vector_store = vector_store or VectorStore()
        selected = (provider or LLM_PROVIDER).strip().lower()
        if selected not in ("claude", "openai"):
            raise ValueError(f"Unknown provider '{selected}'. Use 'claude' or 'openai'.")
        self._provider = selected
        self._llm: Any | None = None
        logger.info("QueryEngine ready — provider: {}", self._provider)

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def embedder(self) -> Any:
        return self._vector_store.embedder

    def get_stats(self) -> dict[str, Any]:
        return self._vector_store.get_collection_stats()

    def list_sources(self) -> list[dict[str, Any]]:
        return self._vector_store.list_sources()

    def embed_chunks(self, chunks: list[Document]) -> list[Document]:
        return self._vector_store.embed_chunks(chunks)

    def add_documents(self, chunks: list[Document]) -> dict[str, int]:
        return self._vector_store.add_documents(chunks)

    def _get_llm_client(self) -> Any:
        if self._llm is None:
            self._llm = self._build_llm_client(self._provider)
        return self._llm

    @staticmethod
    def _validate_question(question: str) -> str:
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        if len(cleaned) > MAX_QUESTION_LENGTH:
            raise ValueError(
                f"Question exceeds the maximum length of {MAX_QUESTION_LENGTH} characters."
            )
        return cleaned

    def query(self, question: str) -> QueryResult:
        cleaned = self._validate_question(question)
        try:
            chunks = self._vector_store.similarity_search(cleaned, TOP_K_RESULTS, MIN_SIMILARITY_SCORE)
        except Exception as exc:
            logger.exception("Retrieval failed during query")
            raise RuntimeError("Failed to search your uploaded notes. Check the logs for details.") from exc

        if not chunks:
            return QueryResult(
                question=cleaned,
                answer=_NO_RESULTS_MESSAGE,
                sources=[],
                similarity_scores=[],
                tokens_used=0,
                model=self._provider,
            )

        llm = self._get_llm_client()
        response: LLMResponse = llm.ask(cleaned, chunks)

        return QueryResult(
            question=cleaned,
            answer=response.answer,
            sources=self.format_sources(chunks),
            similarity_scores=[c.score for c in chunks],
            tokens_used=response.tokens_used,
            model=response.model,
        )

    def stream_query(self, question: str) -> Iterator[str]:
        try:
            cleaned = self._validate_question(question)
            chunks = self._vector_store.similarity_search(
                cleaned, TOP_K_RESULTS, MIN_SIMILARITY_SCORE
            )
        except ValueError as exc:
            yield f"Error: {exc}"
            return
        except Exception:
            logger.exception("Retrieval failed during streaming query")
            yield "Error: Failed to search your uploaded notes. Check the logs for details."
            return

        if not chunks:
            yield _NO_RESULTS_MESSAGE
            return

        emitted_text = False
        try:
            llm = self._get_llm_client()
            for token in llm.stream_ask(cleaned, chunks):
                if token and token.strip():
                    emitted_text = True
                if token:
                    yield token
        except (ValueError, RuntimeError) as exc:
            logger.error("Streaming query failed: {}", type(exc).__name__)
            yield f"\n\nError: {exc}"
            return
        except Exception:
            logger.exception("Unexpected error during streaming query")
            yield "\n\nError: Unable to generate a response right now. Check the logs for details."
            return

        if not emitted_text:
            yield "Error: The language model returned an empty response. Please try again."
            return

        yield "\n\n---\n**Sources:**\n" + self._format_sources_text(chunks)

    def format_sources(self, chunks: list[RetrievalResult]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        result = []
        for chunk in chunks:
            meta = chunk.metadata
            src = meta.get("source_path") or meta.get("source_file", "unknown")
            filename = meta.get("source_file", src)
            location = self._location_string(meta)
            key = f"{src}::{location}"
            if key not in seen:
                seen.add(key)
                result.append({
                    "source_path": src,
                    "filename": filename,
                    "location": location,
                    "score": chunk.score,
                })
        return result

    def switch_provider(self, provider: str) -> None:
        selected = provider.strip().lower()
        if selected not in ("claude", "openai"):
            raise ValueError(f"Unknown provider '{selected}'. Use 'claude' or 'openai'.")
        self._provider = selected
        self._llm = None
        logger.info("Switched to provider: {}", selected)

    @staticmethod
    def _build_llm_client(provider: str) -> Any:
        if provider == "claude":
            from src.llm.claude_client import ClaudeClient
            return ClaudeClient()
        if provider == "openai":
            from src.llm.openai_client import OpenAIClient
            return OpenAIClient()
        raise ValueError(f"Unknown LLM provider: '{provider}'")

    def _format_sources_text(self, chunks: list[RetrievalResult]) -> str:
        return "\n".join(
            f"- **{s['filename']}** — {s['location']} (score: {s['score']:.2f})"
            for s in self.format_sources(chunks)
        )

    @staticmethod
    def _location_string(meta: dict[str, Any]) -> str:
        if "page_number" in meta:
            return f"Page {meta['page_number']}"
        if meta.get("heading"):
            return f"Section: {meta['heading']}"
        if "line_start" in meta:
            return f"Line {meta['line_start']}"
        return f"Chunk {meta.get('chunk_index', '?')}"

