"""
OpenAI LLM client: wraps the OpenAI SDK for RAG-style question answering.
Identical interface to ClaudeClient so providers can be swapped transparently.
"""

import time
from typing import Iterator

import openai

from config import LLM_MODEL_OPENAI, OPENAI_API_KEY
from src.llm.claude_client import LLMResponse
from src.llm.prompt_builder import build_query_prompt, build_system_prompt
from src.retrieval.vector_store import RetrievalResult
from src.utils.logger import logger

_MAX_RETRIES = 3
_BASE_BACKOFF = 2.0


class OpenAIClient:
    """Calls GPT-4o with cybersecurity RAG prompts.

    Exposes an identical interface to ClaudeClient for transparent provider
    switching at runtime.
    """

    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to your .env file."
            )
        self._client = openai.OpenAI(api_key=OPENAI_API_KEY)
        self._system_prompt = build_system_prompt()
        logger.info("OpenAIClient initialised with model '{}'", LLM_MODEL_OPENAI)

    # ── Public API ─────────────────────────────────────────────────────────────

    def ask(
        self,
        question: str,
        context_chunks: list[RetrievalResult],
    ) -> LLMResponse:
        """Send a RAG query to GPT-4o and return the full response.

        Args:
            question: The user's question.
            context_chunks: Retrieved chunks from the vector store.

        Returns:
            LLMResponse with answer, model name, and token usage.
        """
        query_prompt = build_query_prompt(question, context_chunks)

        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = self._client.chat.completions.create(
                    model=LLM_MODEL_OPENAI,
                    messages=[
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user", "content": query_prompt},
                    ],
                    max_tokens=2048,
                )
                answer = response.choices[0].message.content or ""
                tokens = response.usage.total_tokens if response.usage else 0
                return LLMResponse(
                    answer=answer,
                    model=LLM_MODEL_OPENAI,
                    tokens_used=tokens,
                    retrieved_chunks=context_chunks,
                )
            except openai.RateLimitError as exc:
                if attempt == _MAX_RETRIES:
                    raise RuntimeError(f"OpenAI rate limit hit after {_MAX_RETRIES} retries") from exc
                wait = _BASE_BACKOFF ** attempt
                logger.warning("Rate limit hit (attempt {}). Retrying in {:.1f}s…", attempt, wait)
                time.sleep(wait)
            except openai.APIError as exc:
                raise RuntimeError(f"OpenAI API error: {exc}") from exc

        raise RuntimeError("Unreachable")  # pragma: no cover

    def stream_ask(
        self,
        question: str,
        context_chunks: list[RetrievalResult],
    ) -> Iterator[str]:
        """Stream GPT-4o's response token by token.

        Args:
            question: The user's question.
            context_chunks: Retrieved chunks from the vector store.

        Yields:
            Text delta strings as they arrive from the API.
        """
        query_prompt = build_query_prompt(question, context_chunks)

        stream = self._client.chat.completions.create(
            model=LLM_MODEL_OPENAI,
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": query_prompt},
            ],
            max_tokens=2048,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
