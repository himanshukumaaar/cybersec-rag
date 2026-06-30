from dataclasses import dataclass, field
from typing import Any, Iterator

from config import LLM_PROVIDER, MIN_SIMILARITY_SCORE, TOP_K_RESULTS
from src.llm.claude_client import LLMResponse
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

    def __init__(self, provider: str | None = None) -> None:
        self._vector_store = VectorStore()
        self._provider = (provider or LLM_PROVIDER).lower()
        self._llm = self._build_llm_client(self._provider)
        logger.info("QueryEngine ready — provider: {}", self._provider)

    def query(self, question: str) -> QueryResult:
        chunks = self._vector_store.similarity_search(question, TOP_K_RESULTS, MIN_SIMILARITY_SCORE)

        if not chunks:
            return QueryResult(
                question=question,
                answer=_NO_RESULTS_MESSAGE,
                sources=[],
                similarity_scores=[],
                tokens_used=0,
                model=self._provider,
            )

        response: LLMResponse = self._llm.ask(question, chunks)

        return QueryResult(
            question=question,
            answer=response.answer,
            sources=self.format_sources(chunks),
            similarity_scores=[c.score for c in chunks],
            tokens_used=response.tokens_used,
            model=response.model,
        )

    def stream_query(self, question: str) -> Iterator[str]:
        chunks = self._vector_store.similarity_search(question, TOP_K_RESULTS, MIN_SIMILARITY_SCORE)

        if not chunks:
            yield _NO_RESULTS_MESSAGE
            return

        yield from self._llm.stream_ask(question, chunks)

        yield "\n\n---\n**Sources:**\n" + self._format_sources_text(chunks)

    def format_sources(self, chunks: list[RetrievalResult]) -> list[dict[str, Any]]:
        seen: set[str] = set()
        result = []
        for chunk in chunks:
            meta = chunk.metadata
            src = meta.get("source_file", "unknown")
            location = self._location_string(meta)
            key = f"{src}::{location}"
            if key not in seen:
                seen.add(key)
                result.append({"filename": src, "location": location, "score": chunk.score})
        return result

    def switch_provider(self, provider: str) -> None:
        provider = provider.lower()
        if provider not in ("claude", "openai"):
            raise ValueError(f"Unknown provider '{provider}'. Use 'claude' or 'openai'.")
        self._provider = provider
        self._llm = self._build_llm_client(provider)
        logger.info("Switched to provider: {}", provider)

    @staticmethod
    def _build_llm_client(provider: str) -> Any:
        if provider == "claude":
            from src.llm.claude_client import ClaudeClient
            return ClaudeClient()
        elif provider == "openai":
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
