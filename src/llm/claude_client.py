import time
from collections.abc import Iterator

import anthropic

from config import (
    ANTHROPIC_API_KEY,
    LLM_MAX_RETRIES,
    LLM_MODEL_CLAUDE,
    LLM_TIMEOUT_SECONDS,
)
from src.llm.prompt_builder import build_query_prompt, build_system_prompt
from src.llm.types import LLMResponse
from src.retrieval.vector_store import RetrievalResult
from src.utils.logger import logger

_BASE_BACKOFF = 2.0


class ClaudeClient:

    def __init__(self) -> None:
        if not ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY is not set. Add it to your .env file.")
        self._client = anthropic.Anthropic(
            api_key=ANTHROPIC_API_KEY,
            timeout=LLM_TIMEOUT_SECONDS,
            max_retries=0,
        )
        self._system_prompt = build_system_prompt()
        logger.info("Claude client ready — model: {}", LLM_MODEL_CLAUDE)

    def ask(self, question: str, context_chunks: list[RetrievalResult]) -> LLMResponse:
        query_prompt = build_query_prompt(question, context_chunks)
        max_attempts = LLM_MAX_RETRIES + 1

        for attempt in range(1, max_attempts + 1):
            try:
                response = self._client.messages.create(
                    model=LLM_MODEL_CLAUDE,
                    max_tokens=2048,
                    system=self._system_prompt,
                    messages=[{"role": "user", "content": query_prompt}],
                )
                text_parts = [
                    getattr(block, "text", "")
                    for block in (response.content or [])
                    if getattr(block, "type", "text") == "text"
                ]
                answer = "".join(text_parts).strip()
                if not answer:
                    raise RuntimeError("Claude returned an empty response. Please try again.")
                usage = getattr(response, "usage", None)
                input_tokens = getattr(usage, "input_tokens", 0) or 0
                output_tokens = getattr(usage, "output_tokens", 0) or 0
                return LLMResponse(
                    answer=answer,
                    model=LLM_MODEL_CLAUDE,
                    tokens_used=input_tokens + output_tokens,
                    retrieved_chunks=context_chunks,
                )
            except (
                anthropic.RateLimitError,
                anthropic.APITimeoutError,
                anthropic.APIConnectionError,
                anthropic.InternalServerError,
            ) as exc:
                if attempt == max_attempts:
                    logger.error("Claude request failed after {} attempt(s): {}", attempt, type(exc).__name__)
                    raise RuntimeError(
                        "Claude is temporarily unavailable or timed out. Please try again later."
                    ) from exc
                wait = _BASE_BACKOFF ** attempt
                logger.warning(
                    "Claude transient error {} (attempt {}/{}), retrying in {:.1f}s",
                    type(exc).__name__,
                    attempt,
                    max_attempts,
                    wait,
                )
                time.sleep(wait)
            except anthropic.AuthenticationError as exc:
                logger.error("Claude authentication failed")
                raise RuntimeError(
                    "Claude authentication failed. Check your ANTHROPIC_API_KEY configuration."
                ) from exc
            except anthropic.APIError as exc:
                logger.error("Claude API error: {}", type(exc).__name__)
                raise RuntimeError("Claude returned an API error. Please try again.") from exc

        raise RuntimeError("Claude request failed unexpectedly.")

    def stream_ask(self, question: str, context_chunks: list[RetrievalResult]) -> Iterator[str]:
        query_prompt = build_query_prompt(question, context_chunks)
        max_attempts = LLM_MAX_RETRIES + 1

        for attempt in range(1, max_attempts + 1):
            emitted_any = False
            try:
                with self._client.messages.stream(
                    model=LLM_MODEL_CLAUDE,
                    max_tokens=2048,
                    system=self._system_prompt,
                    messages=[{"role": "user", "content": query_prompt}],
                ) as stream:
                    for text_delta in stream.text_stream:
                        if text_delta:
                            emitted_any = True
                            yield text_delta
                if not emitted_any:
                    raise RuntimeError("Claude returned an empty response. Please try again.")
                return
            except (
                anthropic.RateLimitError,
                anthropic.APITimeoutError,
                anthropic.APIConnectionError,
                anthropic.InternalServerError,
            ) as exc:
                if emitted_any or attempt == max_attempts:
                    logger.error(
                        "Claude stream failed (attempt {}, emitted={}): {}",
                        attempt,
                        emitted_any,
                        type(exc).__name__,
                    )
                    raise RuntimeError(
                        "Claude streaming was interrupted or timed out. Please try again."
                    ) from exc
                wait = _BASE_BACKOFF ** attempt
                logger.warning(
                    "Claude stream transient error {} (attempt {}/{}), retrying in {:.1f}s",
                    type(exc).__name__,
                    attempt,
                    max_attempts,
                    wait,
                )
                time.sleep(wait)
            except anthropic.AuthenticationError as exc:
                logger.error("Claude stream authentication failed")
                raise RuntimeError(
                    "Claude authentication failed. Check your ANTHROPIC_API_KEY configuration."
                ) from exc
            except anthropic.APIError as exc:
                logger.error("Claude stream API error: {}", type(exc).__name__)
                raise RuntimeError("Claude returned an API error while streaming.") from exc

