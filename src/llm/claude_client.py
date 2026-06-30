"""
Claude LLM client: wraps the Anthropic SDK for RAG-style question answering.
Supports both blocking and streaming responses with exponential backoff on
rate limit errors.
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Iterator

import anthropic

from config import ANTHROPIC_API_KEY, LLM_MODEL_CLAUDE
from src.llm.prompt_builder import build_query_prompt, build_system_prompt
from src.retrieval.vector_store import RetrievalResult
from src.utils.logger import logger

_MAX_RETRIES = 3
_BASE_BACKOFF = 2.0  # seconds


@dataclass
class LLMResponse:
    """Structured response from an LLM call."""

    answer: str
    model: str
    tokens_used: int
    retrieved_chunks: list[RetrievalResult] = field(default_factory=list)


class ClaudeClient:
    """Calls Claude claude-sonnet-4-6 with cybersecurity RAG prompts."""

    def __init__(self) -> None:
        if not ANTHROPIC_API_KEY:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file."
            )
        self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self._system_prompt = build_system_prompt()
        logger.info("ClaudeClient initialised with model '{}'", LLM_MODEL_CLAUDE)

    # ── Public API ─────────────────────────────────────────────────────────────

    def ask(
        self,
        question: str,
        context_chunks: list[RetrievalResult],
    ) -> LLMResponse:
        """Send a RAG query to Claude and return the full response.

        Retries up to _MAX_RETRIES times on rate-limit errors with
        exponential backoff.

        Args:
            question: The user's question.
            context_chunks: Retrieved chunks from the vector store.

        Returns:
            LLMResponse with the answer text, model name, and token usage.
        """
        query_prompt = build_query_prompt(question, context_chunks)

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = self._client.messages.create(
                    model=LLM_MODEL_CLAUDE,
                    max_tokens=2048,
                    system=self._system_prompt,
                    messages=[{"role": "user", "content": query_prompt}],
                )
                answer = response.content[0].text
                tokens = response.usage.input_tokens + response.usage.output_tokens
                return LLMResponse(
                    answer=answer,
                    model=LLM_MODEL_CLAUDE,
                    tokens_used=tokens,
                    retrieved_chunks=context_chunks,
                )
            except anthropic.RateLimitError as exc:
                if attempt == _MAX_RETRIES:
                    raise RuntimeError(f"Claude rate limit hit after {_MAX_RETRIES} retries") from exc
                wait = _BASE_BACKOFF ** attempt
                logger.warning("Rate limit hit (attempt {}). Retrying in {:.1f}s…", attempt, wait)
                time.sleep(wait)
            except anthropic.APIError as exc:
                raise RuntimeError(f"Claude API error: {exc}") from exc

        raise RuntimeError("Unreachable")  # pragma: no cover

    def stream_ask(
        self,
        question: str,
        context_chunks: list[RetrievalResult],
    ) -> Iterator[str]:
        """Stream Claude's response token by token.

        Args:
            question: The user's question.
            context_chunks: Retrieved chunks from the vector store.

        Yields:
            Text delta strings as they arrive from the API.
        """
        query_prompt = build_query_prompt(question, context_chunks)

        with self._client.messages.stream(
            model=LLM_MODEL_CLAUDE,
            max_tokens=2048,
            system=self._system_prompt,
            messages=[{"role": "user", "content": query_prompt}],
        ) as stream:
            for text_delta in stream.text_stream:
                yield text_delta
