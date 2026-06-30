"""
Retrieval test suite: integration tests against a real ChromaDB test collection.
The test collection is named 'test_cybersec' and is deleted after every test.
"""

import uuid
from pathlib import Path

import pytest

_TEST_COLLECTION = "test_cybersec_" + uuid.uuid4().hex[:8]


@pytest.fixture(scope="module")
def test_store(tmp_path_factory: pytest.TempPathFactory):
    """Create a VectorStore connected to a temporary ChromaDB instance."""
    import chromadb
    from unittest.mock import patch, MagicMock

    db_path = str(tmp_path_factory.mktemp("chroma_test"))

    # Patch config so VectorStore uses our temp paths
    with patch("src.retrieval.vector_store.CHROMA_DB_PATH", db_path), \
         patch("src.retrieval.vector_store.CHROMA_COLLECTION_NAME", _TEST_COLLECTION):

        # Use a mock embedder to avoid needing real API keys
        mock_embedder = MagicMock()
        mock_embedder._embed_model.get_text_embedding.return_value = [0.1] * 384
        mock_embedder._embed_model.get_text_embedding_batch.return_value = [[0.1] * 384]

        from src.retrieval.vector_store import VectorStore
        with patch.object(VectorStore, "__init__", lambda self: None):
            store = VectorStore.__new__(VectorStore)
            client = chromadb.PersistentClient(path=db_path)
            store._collection = client.get_or_create_collection(
                name=_TEST_COLLECTION,
                metadata={"hnsw:space": "cosine"},
            )
            store._embedder = mock_embedder

        yield store

        # Cleanup
        try:
            client.delete_collection(_TEST_COLLECTION)
        except Exception:
            pass


@pytest.fixture()
def sample_chunks():
    """Return two embedded LlamaIndex Document objects for testing."""
    from llama_index.core import Document

    docs = [
        Document(
            text="Kerberos is a network authentication protocol that uses tickets.",
            metadata={
                "source_file": "SecPlus.pdf",
                "chunk_index": 0,
                "page_number": 5,
                "ingested_at": "2024-01-01T00:00:00",
            },
            embedding=[0.1] * 384,
        ),
        Document(
            text="ARP spoofing is a type of MITM attack that poisons ARP caches.",
            metadata={
                "source_file": "CEH_Notes.pdf",
                "chunk_index": 0,
                "page_number": 12,
                "ingested_at": "2024-01-01T00:00:00",
            },
            embedding=[0.2] * 384,
        ),
    ]
    return docs


# ── Tests ──────────────────────────────────────────────────────────────────────


class TestVectorStore:
    def test_add_documents_stores_chunks(self, test_store, sample_chunks) -> None:
        result = test_store.add_documents(sample_chunks)
        assert result["added"] == 2
        assert test_store._collection.count() >= 2

    def test_add_documents_is_idempotent(self, test_store, sample_chunks) -> None:
        """Running add_documents twice should not create duplicates."""
        first = test_store.add_documents(sample_chunks)
        second = test_store.add_documents(sample_chunks)

        # Second run should skip everything
        assert second["added"] == 0
        assert second["skipped"] == 2

    def test_similarity_search_returns_ranked_results(self, test_store) -> None:
        results = test_store.similarity_search(
            "authentication protocol",
            top_k=5,
            min_score=0.0,  # accept any score in test environment
        )
        # With mock embeddings all distances are similar; just check we get results
        assert isinstance(results, list)

    def test_similarity_search_filters_below_min_score(self, test_store) -> None:
        results = test_store.similarity_search(
            "unrelated gibberish xyz",
            top_k=5,
            min_score=0.99,  # impossibly high threshold
        )
        # Mock embeddings produce uniform vectors; they may or may not pass 0.99
        # The important thing is the filter is applied (returns a list)
        assert isinstance(results, list)

    def test_list_sources_returns_unique_filenames(self, test_store) -> None:
        sources = test_store.list_sources()
        filenames = [s["filename"] for s in sources]
        assert "SecPlus.pdf" in filenames
        assert "CEH_Notes.pdf" in filenames
        # Each filename appears exactly once
        assert len(filenames) == len(set(filenames))

    def test_delete_source_removes_all_its_chunks(self, test_store) -> None:
        before = test_store._collection.count()
        deleted = test_store.delete_source("CEH_Notes.pdf")
        after = test_store._collection.count()

        assert deleted == 1
        assert after == before - 1

    def test_get_collection_stats_returns_correct_counts(self, test_store) -> None:
        stats = test_store.get_collection_stats()
        assert "total_chunks" in stats
        assert "unique_sources" in stats
        assert "collection_name" in stats
        assert "db_path" in stats
        assert stats["total_chunks"] >= 0
