"""
Query engine: orchestrates similarity search + LLM response generation.
Routes to Claude or OpenAI based on the configured LLM_PROVIDER.
"""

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
    """Full result from a RAG query."""

    question: str
    answer: str
    sources: list[dict[str, Any]]
    similarity_scores: list[float]
    tokens_used: int
    model: str


class QueryEngine:
    """Retrieves relevant chunks and calls the configured LLM client."""

    def __init__(self, provider: str | None = None) -> None:
        self._vector_store = VectorStore()
        self._provider = (provider or LLM_PROVIDER).lower()
        self._llm = self._build_llm_client(self._provider)
        logger.info("QueryEngine ready — provider: {}", self._provider)

    # ── Public API ─────────────────────────────────────────────────────────────

    def query(self, question: str) -> QueryResult:
        """Run a full RAG query: retrieve → build prompt → call LLM → return.

        Args:
            question: The user's natural-language question.

        Returns:
            QueryResult with answer, sources, scores, and token usage.
        """
        chunks = self._vector_store.similarity_search(
            question, TOP_K_RESULTS, MIN_SIMILARITY_SCORE
        )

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
        """Stream the LLM response token by token, then yield the sources block.

        Args:
            question: The user's question.

        Yields:
            String tokens from the LLM, then a formatted Sources block.
        """
        chunks = self._vector_store.similarity_search(
            question, TOP_K_RESULTS, MIN_SIMILARITY_SCORE
        )

        if not chunks:
            yield _NO_RESULTS_MESSAGE
            return

        yield from self._llm.stream_ask(question, chunks)

        # Append sources after the stream completes
        sources_block = "\n\n---\n**Sources:**\n" + self._format_sources_text(chunks)
        yield sources_block

    def format_sources(self, chunks: list[RetrievalResult]) -> list[dict[str, Any]]:
        """Convert retrieved chunks into a deduplicated list of source dicts.

        Args:
            chunks: Retrieved RetrievalResult objects.

        Returns:
            List of dicts: {filename, location, score}.
        """
        seen: set[str] = set()
        result: list[dict[str, Any]] = []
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
        """Hot-switch the LLM provider mid-session.

        Args:
            provider: 'claude' or 'openai'.
        """
        provider = provider.lower()
        if provider not in ("claude", "openai"):
            raise ValueError(f"Unknown provider '{provider}'. Choose 'claude' or 'openai'.")
        self._provider = provider
        self._llm = self._build_llm_client(provider)
        logger.info("Switched to provider: {}", provider)

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _build_llm_client(provider: str) -> Any:
        """Instantiate the correct LLM client for the given provider."""
        if provider == "claude":
            from src.llm.claude_client import ClaudeClient
            return ClaudeClient()
        elif provider == "openai":
            from src.llm.openai_client import OpenAIClient
            return OpenAIClient()
        else:
            raise ValueError(f"Unknown LLM provider: '{provider}'")

    def _format_sources_text(self, chunks: list[RetrievalResult]) -> str:
        """Format sources as a plain-text list for appending to streamed output."""
        sources = self.format_sources(chunks)
        lines = [
            f"- **{s['filename']}** — {s['location']} (score: {s['score']:.2f})"
            for s in sources
        ]
        return "\n".join(lines)

    @staticmethod
    def _location_string(meta: dict[str, Any]) -> str:
        """Human-readable location from chunk metadata."""
        if "page_number" in meta:
            return f"Page {meta['page_number']}"
        if "heading" in meta and meta["heading"]:
            return f"Section: {meta['heading']}"
        if "line_start" in meta:
            return f"Line {meta['line_start']}"
        return f"Chunk {meta.get('chunk_index', '?')}"
