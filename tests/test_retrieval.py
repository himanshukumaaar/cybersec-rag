import uuid

import pytest
from llama_index.core import Document

from src.retrieval.vector_store import VectorStore, build_collection_name


class FakeEmbedder:
    def __init__(self, model_id: str = "fake:unit-test-v1", vectors: dict[str, list[float]] | None = None) -> None:
        self.model_id = model_id
        self._vectors = vectors or {}

    def embed_query(self, query_text: str) -> list[float]:
        return self._vectors.get(query_text, [1.0, 0.0, 0.0])

    def embed_chunks(self, chunks: list[Document]) -> list[Document]:
        for chunk in chunks:
            chunk.embedding = self._vectors.get(chunk.get_content(), [1.0, 0.0, 0.0])
        return chunks


@pytest.fixture()
def fresh_store(tmp_path):
    embedder = FakeEmbedder(
        vectors={
            "auth": [1.0, 0.0, 0.0],
            "mixed": [0.8, 0.6, 0.0],
            "ortho": [0.0, 1.0, 0.0],
            "opposite": [-1.0, 0.0, 0.0],
        }
    )
    collection = "test_cybersec_" + uuid.uuid4().hex[:8]
    return VectorStore(db_path=str(tmp_path), collection_name=collection, embedder=embedder)


@pytest.fixture()
def sample_chunks():
    return [
        Document(
            text="Kerberos is a network authentication protocol that uses tickets.",
            metadata={
                "source_file": "SecPlus.pdf",
                "source_path": "certs/SecPlus.pdf",
                "chunk_index": 0,
                "page_number": 5,
                "ingested_at": "2024-01-01T00:00:00",
            },
            embedding=[1.0, 0.0, 0.0],
        ),
        Document(
            text="ARP spoofing is a type of MITM attack that poisons ARP caches.",
            metadata={
                "source_file": "CEH_Notes.pdf",
                "source_path": "certs/CEH_Notes.pdf",
                "chunk_index": 0,
                "page_number": 12,
                "ingested_at": "2024-01-01T00:00:00",
            },
            embedding=[0.0, 1.0, 0.0],
        ),
    ]


class TestVectorStore:
    def test_add_documents_stores_chunks_and_is_idempotent(self, fresh_store, sample_chunks) -> None:
        first = fresh_store.add_documents(sample_chunks)
        assert first == {"added": 2, "skipped": 0, "deleted": 0}
        assert fresh_store.get_collection_stats()["total_chunks"] == 2

        second = fresh_store.add_documents(sample_chunks)
        assert second == {"added": 0, "skipped": 2, "deleted": 0}
        assert fresh_store.get_collection_stats()["total_chunks"] == 2

    def test_multi_page_chunk_ids_are_unique(self) -> None:
        c1 = Document(
            text="Shared line content.",
            metadata={"source_path": "guide.pdf", "source_file": "guide.pdf", "page_number": 1, "chunk_index": 0},
        )
        c2 = Document(
            text="Shared line content.",
            metadata={"source_path": "guide.pdf", "source_file": "guide.pdf", "page_number": 2, "chunk_index": 0},
        )
        c3 = Document(
            text="Different content.",
            metadata={"source_path": "guide.pdf", "source_file": "guide.pdf", "page_number": 1, "chunk_index": 0},
        )
        id1 = VectorStore._make_chunk_id(c1)
        id2 = VectorStore._make_chunk_id(c2)
        id3 = VectorStore._make_chunk_id(c3)
        assert len({id1, id2, id3}) == 3

    def test_updating_file_replaces_old_chunks(self, fresh_store) -> None:
        v1 = [
            Document(
                text="Old Kerberos version one notes.",
                metadata={"source_file": "kerberos.md", "source_path": "notes/kerberos.md", "heading": "Intro", "chunk_index": 0},
                embedding=[1.0, 0.0, 0.0],
            ),
            Document(
                text="Old extra paragraph.",
                metadata={"source_file": "kerberos.md", "source_path": "notes/kerberos.md", "heading": "Extra", "chunk_index": 1},
                embedding=[0.9, 0.1, 0.0],
            ),
        ]
        assert fresh_store.add_documents(v1)["added"] == 2

        v2 = [
            Document(
                text="Updated Kerberos version two notes.",
                metadata={"source_file": "kerberos.md", "source_path": "notes/kerberos.md", "heading": "Intro", "chunk_index": 0},
                embedding=[1.0, 0.0, 0.0],
            ),
        ]
        update_result = fresh_store.add_documents(v2)
        assert update_result == {"added": 1, "skipped": 0, "deleted": 2}
        hits = fresh_store.similarity_search("auth", top_k=5, min_score=-1.0)
        assert len(hits) == 1
        assert "version two" in hits[0].text

    def test_same_filename_in_different_folders_coexist_and_delete_safely(self, fresh_store) -> None:
        chunks = [
            Document(
                text="Alpha folder content.",
                metadata={"source_file": "notes.md", "source_path": "alpha/notes.md", "heading": "A", "chunk_index": 0},
                embedding=[1.0, 0.0, 0.0],
            ),
            Document(
                text="Beta folder content.",
                metadata={"source_file": "notes.md", "source_path": "beta/notes.md", "heading": "B", "chunk_index": 0},
                embedding=[0.0, 1.0, 0.0],
            ),
        ]
        assert fresh_store.add_documents(chunks)["added"] == 2
        sources = fresh_store.list_sources()
        assert [s["source_path"] for s in sources] == ["alpha/notes.md", "beta/notes.md"]

        with pytest.raises(ValueError, match="Multiple sources share filename"):
            fresh_store.delete_source("notes.md")

        deleted = fresh_store.delete_source("alpha/notes.md")
        assert deleted == 1
        remaining = fresh_store.list_sources()
        assert [s["source_path"] for s in remaining] == ["beta/notes.md"]

    def test_similarity_search_uses_cosine_similarity_ranking_and_filtering(self, fresh_store) -> None:
        docs = [
            Document(
                text="exact match",
                metadata={"source_file": "a.md", "source_path": "a.md", "chunk_index": 0},
                embedding=[1.0, 0.0, 0.0],
            ),
            Document(
                text="partial match",
                metadata={"source_file": "b.md", "source_path": "b.md", "chunk_index": 0},
                embedding=[0.8, 0.6, 0.0],
            ),
            Document(
                text="orthogonal doc",
                metadata={"source_file": "c.md", "source_path": "c.md", "chunk_index": 0},
                embedding=[0.0, 1.0, 0.0],
            ),
            Document(
                text="opposite doc",
                metadata={"source_file": "d.md", "source_path": "d.md", "chunk_index": 0},
                embedding=[-1.0, 0.0, 0.0],
            ),
        ]
        fresh_store.add_documents(docs)

        ranked = fresh_store.similarity_search("auth", top_k=4, min_score=-1.0)
        assert [r.text for r in ranked] == [
            "exact match",
            "partial match",
            "orthogonal doc",
            "opposite doc",
        ]
        assert ranked[0].score == pytest.approx(1.0, abs=0.01)
        assert ranked[1].score == pytest.approx(0.8, abs=0.01)
        assert ranked[2].score == pytest.approx(0.0, abs=0.01)
        assert ranked[3].score == pytest.approx(-1.0, abs=0.01)

        filtered = fresh_store.similarity_search("auth", top_k=4, min_score=0.75)
        assert [r.text for r in filtered] == ["exact match", "partial match"]

    def test_collection_name_differs_per_embedding_model(self) -> None:
        openai_col = build_collection_name("cybersec_knowledge", "openai:text-embedding-3-small")
        hf_col = build_collection_name("cybersec_knowledge", "huggingface:BAAI/bge-small-en-v1.5")
        assert openai_col != hf_col
        assert len(openai_col) <= 63
        assert len(hf_col) <= 63

    def test_get_collection_stats_returns_correct_counts(self, fresh_store, sample_chunks) -> None:
        fresh_store.add_documents(sample_chunks)
        stats = fresh_store.get_collection_stats()
        assert stats["total_chunks"] == 2
        assert stats["unique_sources"] == 2
        assert stats["collection_name"] == fresh_store.collection_name
        assert stats["db_path"]

    def test_failed_update_preserves_previous_chunks(self, fresh_store) -> None:
        from unittest.mock import patch

        original = [
            Document(
                text="Original stable content.",
                metadata={"source_file": "doc.md", "source_path": "notes/doc.md", "chunk_index": 0},
                embedding=[1.0, 0.0, 0.0],
            )
        ]
        fresh_store.add_documents(original)

        updated = [
            Document(
                text="New replacement content.",
                metadata={"source_file": "doc.md", "source_path": "notes/doc.md", "chunk_index": 0},
                embedding=[1.0, 0.0, 0.0],
            )
        ]
        with (
            patch.object(fresh_store._collection, "add", side_effect=RuntimeError("db write failed")),
            pytest.raises(RuntimeError, match="db write failed"),
        ):
            fresh_store.add_documents(updated)

        hits = fresh_store.similarity_search("auth", top_k=5, min_score=-1.0)
        assert len(hits) == 1
        assert "Original stable content." in hits[0].text

    def test_invalid_cosine_distance_is_rejected(self, fresh_store, sample_chunks) -> None:
        from unittest.mock import patch

        fresh_store.add_documents(sample_chunks)
        for bad_distance in (float("nan"), float("inf"), -0.5, 2.5):
            fake_result = {
                "documents": [["doc"]],
                "metadatas": [[{"source_file": "a.md", "source_path": "a.md"}]],
                "distances": [[bad_distance]],
            }
            with (
                patch.object(fresh_store._collection, "query", return_value=fake_result),
                pytest.raises(ValueError, match="cosine distance"),
            ):
                fresh_store.similarity_search("auth", top_k=1, min_score=-1.0)

    def test_add_documents_rejects_inconsistent_or_invalid_embeddings(self, fresh_store) -> None:
        bad_chunks = [
            Document(text="a", metadata={"source_file": "a.md", "chunk_index": 0}, embedding=[1.0, 0.0, 0.0]),
            Document(text="b", metadata={"source_file": "a.md", "chunk_index": 1}, embedding=[1.0, 0.0]),
        ]
        with pytest.raises(ValueError, match="Inconsistent embedding dimensions"):
            fresh_store.add_documents(bad_chunks)

        nan_chunk = [
            Document(text="c", metadata={"source_file": "c.md", "chunk_index": 0}, embedding=[float("nan"), 0.0, 0.0]),
        ]
        with pytest.raises(ValueError, match="non-finite"):
            fresh_store.add_documents(nan_chunk)

    def test_normalized_source_paths_match_for_idempotency(self, fresh_store) -> None:
        c1 = Document(
            text="Same content.",
            metadata={"source_file": "notes.md", "source_path": "alpha/../alpha/notes.md", "chunk_index": 0},
            embedding=[1.0, 0.0, 0.0],
        )
        c2 = Document(
            text="Same content.",
            metadata={"source_file": "notes.md", "source_path": "alpha/notes.md", "chunk_index": 0},
            embedding=[1.0, 0.0, 0.0],
        )
        assert fresh_store.add_documents([c1]) == {"added": 1, "skipped": 0, "deleted": 0}
        assert fresh_store.add_documents([c2]) == {"added": 0, "skipped": 1, "deleted": 0}

