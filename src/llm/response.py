from dataclasses import dataclass, field

from src.retrieval.vector_store import RetrievalResult


@dataclass
class LLMResponse:
    answer: str
    model: str
    tokens_used: int
    retrieved_chunks: list[RetrievalResult] = field(default_factory=list)
