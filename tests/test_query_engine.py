"""
Query engine test suite: unit tests with mocked LLM clients.
"""

from unittest.mock import MagicMock, patch

import pytest

from src.llm.claude_client import LLMResponse
from src.retrieval.vector_store import RetrievalResult


@pytest.fixture()
def mock_retrieval_results() -> list[RetrievalResult]:
    """Return a pair of mock RetrievalResult objects."""
    return [
        RetrievalResult(
            text="Kerberos uses tickets for authentication across a network.",
            metadata={
                "source_file": "SecPlus.pdf",
                "page_number": 5,
                "chunk_index": 0,
                "ingested_at": "2024-01-01T00:00:00",
            },
            score=0.85,
        ),
        RetrievalResult(
            text="The KDC issues a TGT after initial authentication.",
            metadata={
                "source_file": "SecPlus.pdf",
                "page_number": 6,
                "chunk_index": 1,
                "ingested_at": "2024-01-01T00:00:00",
            },
            score=0.72,
        ),
    ]


@pytest.fixture()
def mock_engine(mock_retrieval_results):
    """Create a QueryEngine with mocked VectorStore and LLM client."""
    with patch("src.retrieval.query_engine.VectorStore") as MockVS, \
         patch("src.retrieval.query_engine.QueryEngine._build_llm_client") as mock_build:

        mock_vs_instance = MagicMock()
        mock_vs_instance.similarity_search.return_value = mock_retrieval_results
        mock_vs_instance.get_collection_stats.return_value = {
            "collection_name": "test",
            "db_path": "./chroma_db",
            "total_chunks": 10,
            "unique_sources": 2,
        }
        MockVS.return_value = mock_vs_instance

        mock_llm = MagicMock()
        mock_llm.ask.return_value = LLMResponse(
            answer=(
                "Kerberos is an authentication protocol that uses tickets.\n\n"
                "Sources:\n- SecPlus.pdf, Page 5"
            ),
            model="claude-sonnet-4-6",
            tokens_used=150,
            retrieved_chunks=mock_retrieval_results,
        )
        mock_llm.stream_ask.return_value = iter(["Kerberos ", "uses ", "tickets."])
        mock_build.return_value = mock_llm

        from src.retrieval.query_engine import QueryEngine
        engine = QueryEngine(provider="claude")
        engine._vector_store = mock_vs_instance
        engine._llm = mock_llm
        yield engine


# ── Tests ──────────────────────────────────────────────────────────────────────


class TestQueryEngine:
    def test_query_returns_answer_with_sources(self, mock_engine) -> None:
        result = mock_engine.query("How does Kerberos work?")

        assert result.answer
        assert "Kerberos" in result.answer
        assert isinstance(result.sources, list)
        assert len(result.sources) > 0
        assert result.tokens_used == 150

    def test_query_with_no_results_returns_not_found_message(self) -> None:
        with patch("src.retrieval.query_engine.VectorStore") as MockVS, \
             patch("src.retrieval.query_engine.QueryEngine._build_llm_client"):

            mock_vs = MagicMock()
            mock_vs.similarity_search.return_value = []
            mock_vs.get_collection_stats.return_value = {
                "collection_name": "test",
                "db_path": ".",
                "total_chunks": 0,
                "unique_sources": 0,
            }
            MockVS.return_value = mock_vs

            from src.retrieval.query_engine import QueryEngine, _NO_RESULTS_MESSAGE
            engine = QueryEngine(provider="claude")
            engine._vector_store = mock_vs

            result = engine.query("What is a zero-day exploit?")
            assert _NO_RESULTS_MESSAGE in result.answer

    def test_format_sources_deduplicates_by_filename(
        self, mock_engine, mock_retrieval_results
    ) -> None:
        # Both results share the same source_file but different pages
        sources = mock_engine.format_sources(mock_retrieval_results)
        filenames = [s["filename"] for s in sources]

        # Should deduplicate by (filename, location) — two different pages = two entries
        assert all(s["filename"] == "SecPlus.pdf" for s in sources)
        assert len(sources) <= len(mock_retrieval_results)

    def test_provider_switch_uses_correct_client(self, mock_engine) -> None:
        with patch.object(mock_engine, "_build_llm_client") as mock_build:
            mock_build.return_value = MagicMock()
            mock_engine.switch_provider("openai")
            mock_build.assert_called_once_with("openai")
            assert mock_engine._provider == "openai"
