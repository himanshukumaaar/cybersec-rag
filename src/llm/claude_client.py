import time
from dataclasses import dataclass, field
from typing import Iterator

import anthropic

from config import ANTHROPIC_API_KEY, LLM_MODEL_CLAUDE
from src.llm.prompt_builder import build_query_prompt, build_system_prompt
from src.retrieval.vector_store import RetrievalResult
from src.utils.logger import logger

_MAX_RETRIES = 3
_BASE_BACKOFF = 2.0


@dataclass
class LLMResponse:
    answer: str
    model: str
    tokens_used: int
    retrieved_chunks: list[RetrievalResult] = field(default_factory=list)


class ClaudeClient:

    def __init__(self) -> None:
        if not ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY is not set. Add it to your .env file.")
        self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self._system_prompt = build_system_prompt()
        logger.info("Claude client ready — model: {}", LLM_MODEL_CLAUDE)

    def ask(self, question: str, context_chunks: list[RetrievalResult]) -> LLMResponse:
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
                    raise RuntimeError(f"Rate limit hit after {_MAX_RETRIES} retries") from exc
                wait = _BASE_BACKOFF ** attempt
                logger.warning("Rate limited (attempt {}), retrying in {:.1f}s", attempt, wait)
                time.sleep(wait)
            except anthropic.APIError as exc:
                raise RuntimeError(f"Claude API error: {exc}") from exc

        raise RuntimeError("Unreachable")

    def stream_ask(self, question: str, context_chunks: list[RetrievalResult]) -> Iterator[str]:
        query_prompt = build_query_prompt(question, context_chunks)

        with self._client.messages.stream(
            model=LLM_MODEL_CLAUDE,
            max_tokens=2048,
            system=self._system_prompt,
            messages=[{"role": "user", "content": query_prompt}],
        ) as stream:
            for text_delta in stream.text_stream:
                yield text_delta
