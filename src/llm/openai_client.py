import time
from collections.abc import Iterator

import openai

from config import (
    LLM_MAX_RETRIES,
    LLM_MODEL_OPENAI,
    LLM_TIMEOUT,
    OPENAI_API_KEY,
)
from src.llm.prompt_builder import build_query_prompt, build_system_prompt
from src.llm.response import LLMResponse
from src.retrieval.vector_store import RetrievalResult
from src.utils.logger import logger

_BASE_BACKOFF = 2.0


class OpenAIClient:

    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")
        self._client = openai.OpenAI(
            api_key=OPENAI_API_KEY,
            timeout=LLM_TIMEOUT,
            max_retries=0,
        )
        self._system_prompt = build_system_prompt()
        logger.info("OpenAI client ready — model: {}", LLM_MODEL_OPENAI)

    def ask(self, question: str, context_chunks: list[RetrievalResult]) -> LLMResponse:
        query_prompt = build_query_prompt(question, context_chunks)
        max_attempts = LLM_MAX_RETRIES + 1

        for attempt in range(1, max_attempts + 1):
            try:
                response = self._client.chat.completions.create(
                    model=LLM_MODEL_OPENAI,
                    messages=[
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user", "content": query_prompt},
                    ],
                    max_tokens=2048,
                )
                choices = response.choices or []
                content = choices[0].message.content if choices and choices[0].message else ""
                answer = (content or "").strip()
                if not answer:
                    raise RuntimeError("OpenAI returned an empty response. Please try again.")
                tokens = response.usage.total_tokens if response.usage else 0
                return LLMResponse(
                    answer=answer,
                    model=LLM_MODEL_OPENAI,
                    tokens_used=tokens,
                    retrieved_chunks=context_chunks,
                )
            except (
                openai.RateLimitError,
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.InternalServerError,
            ) as exc:
                if attempt == max_attempts:
                    logger.error("OpenAI request failed after {} attempt(s): {}", attempt, type(exc).__name__)
                    raise RuntimeError(
                        "OpenAI is temporarily unavailable or timed out. Please try again later."
                    ) from exc
                wait = _BASE_BACKOFF ** attempt
                logger.warning(
                    "OpenAI transient error {} (attempt {}/{}), retrying in {:.1f}s",
                    type(exc).__name__,
                    attempt,
                    max_attempts,
                    wait,
                )
                time.sleep(wait)
            except openai.AuthenticationError as exc:
                logger.error("OpenAI authentication failed")
                raise RuntimeError(
                    "OpenAI authentication failed. Check your OPENAI_API_KEY configuration."
                ) from exc
            except openai.APIError as exc:
                logger.error("OpenAI API error: {}", type(exc).__name__)
                raise RuntimeError("OpenAI returned an API error. Please try again.") from exc

        raise RuntimeError("OpenAI request failed unexpectedly.")

    def stream_ask(self, question: str, context_chunks: list[RetrievalResult]) -> Iterator[str]:
        query_prompt = build_query_prompt(question, context_chunks)
        max_attempts = LLM_MAX_RETRIES + 1

        for attempt in range(1, max_attempts + 1):
            emitted_any = False
            try:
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
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta_obj = getattr(choices[0], "delta", None)
                    delta = getattr(delta_obj, "content", None)
                    if isinstance(delta, str) and delta:
                        emitted_any = True
                        yield delta
                if not emitted_any:
                    raise RuntimeError("OpenAI returned an empty response. Please try again.")
                return
            except (
                openai.RateLimitError,
                openai.APITimeoutError,
                openai.APIConnectionError,
                openai.InternalServerError,
            ) as exc:
                if emitted_any or attempt == max_attempts:
                    logger.error(
                        "OpenAI stream failed (attempt {}, emitted={}): {}",
                        attempt,
                        emitted_any,
                        type(exc).__name__,
                    )
                    raise RuntimeError(
                        "OpenAI streaming was interrupted or timed out. Please try again."
                    ) from exc
                wait = _BASE_BACKOFF ** attempt
                logger.warning(
                    "OpenAI stream transient error {} (attempt {}/{}), retrying in {:.1f}s",
                    type(exc).__name__,
                    attempt,
                    max_attempts,
                    wait,
                )
                time.sleep(wait)
            except openai.AuthenticationError as exc:
                logger.error("OpenAI stream authentication failed")
                raise RuntimeError(
                    "OpenAI authentication failed. Check your OPENAI_API_KEY configuration."
                ) from exc
            except openai.APIError as exc:
                logger.error("OpenAI stream API error: {}", type(exc).__name__)
                raise RuntimeError("OpenAI returned an API error while streaming.") from exc

