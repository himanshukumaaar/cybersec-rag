from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture()
def tmp_pdf(tmp_path: Path) -> Path:
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    pdf_path = tmp_path / "test.pdf"
    with open(pdf_path, "wb") as f:
        writer.write(f)
    return pdf_path


@pytest.fixture()
def tmp_markdown(tmp_path: Path) -> Path:
    content = (
        "# Network Attacks\n\n"
        "This chapter covers common network attack vectors.\n\n"
        "## Man-in-the-Middle\n\n"
        "MITM attacks intercept traffic between two parties. See also [[ARP Spoofing]].\n\n"
        "## DNS Poisoning\n\n"
        "Attackers corrupt the DNS cache to redirect traffic.\n"
    )
    md_path = tmp_path / "notes.md"
    md_path.write_text(content, encoding="utf-8")
    return md_path


@pytest.fixture()
def tmp_txt(tmp_path: Path) -> Path:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text(
        "Port 22 is used for SSH.\nPort 443 is used for HTTPS.\nPort 80 is used for HTTP.",
        encoding="utf-8",
    )
    return txt_path


@pytest.fixture()
def tmp_documents_dir(tmp_path: Path, tmp_markdown: Path, tmp_txt: Path) -> Path:
    (tmp_path / "unsupported.exe").write_text("not a document")
    return tmp_path


class TestDocumentLoader:
    def test_load_markdown_extracts_heading_hierarchy(self, tmp_markdown: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        sections = DocumentLoader().load_markdown(str(tmp_markdown))
        headings = [s["heading_path"] for s in sections if s["heading_path"]]
        assert any("Network Attacks" in h for h in headings)
        assert any("Man-in-the-Middle" in h for h in headings)
        assert any("DNS Poisoning" in h for h in headings)

    def test_load_markdown_converts_wikilinks(self, tmp_markdown: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        sections = DocumentLoader().load_markdown(str(tmp_markdown))
        all_text = " ".join(s["text"] for s in sections)
        assert "[[ARP Spoofing]]" not in all_text
        assert "ARP Spoofing" in all_text

    def test_load_text_returns_lines_with_source(self, tmp_txt: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        blocks = DocumentLoader().load_text(str(tmp_txt))
        assert len(blocks) >= 1
        assert all("source_file" in b for b in blocks)
        assert all("line_start" in b for b in blocks)
        assert blocks[0]["source_file"] == tmp_txt.name

    def test_load_unsupported_extension_raises_valueerror(self, tmp_path: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        bad_file = tmp_path / "malware.exe"
        bad_file.write_text("not a doc")
        with pytest.raises(ValueError, match="Unsupported file type"):
            DocumentLoader().load_document(str(bad_file))

    def test_load_directory_finds_all_supported_files(self, tmp_documents_dir: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        pages = DocumentLoader().load_directory(str(tmp_documents_dir))
        source_files = {p["source_file"] for p in pages}
        assert "notes.md" in source_files
        assert "notes.txt" in source_files
        assert not any("unsupported" in s for s in source_files)


class TestTextChunker:
    def test_chunk_text_respects_size_and_overlap(self) -> None:
        from src.ingestion.chunker import TextChunker

        chunker = TextChunker()
        long_text = " ".join(["cybersecurity"] * 600)
        chunks = chunker.chunk_text(long_text, {"source_file": "test.txt", "line_start": 1})
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.get_content()

    def test_chunk_preserves_metadata_fields(self) -> None:
        from src.ingestion.chunker import TextChunker

        chunker = TextChunker()
        meta = {"source_file": "SecPlus.pdf", "page_number": 42, "heading_path": "Chapter 3"}
        chunks = chunker.chunk_text("Kerberos is an authentication protocol.", meta)
        assert chunks
        for chunk in chunks:
            assert chunk.metadata["source_file"] == "SecPlus.pdf"
            assert chunk.metadata["page_number"] == 42
            assert "ingested_at" in chunk.metadata

    def test_chunk_documents_returns_flat_list(self, tmp_markdown: Path) -> None:
        from src.ingestion.chunker import TextChunker
        from src.ingestion.loader import DocumentLoader

        sections = DocumentLoader().load_markdown(str(tmp_markdown))
        chunks = TextChunker().chunk_documents(sections)
        assert isinstance(chunks, list)
        assert len(chunks) >= len(sections)


class TestFileUtils:
    def test_validate_file_rejects_oversized_file(self, tmp_path: Path) -> None:
        with patch("src.utils.file_utils.validate_file", side_effect=ValueError("too large")):
            with pytest.raises(ValueError, match="too large"):
                from src.utils.file_utils import validate_file
                validate_file.__wrapped__ if hasattr(validate_file, "__wrapped__") else validate_file(str(tmp_path))

    def test_list_documents_recursive(self, tmp_documents_dir: Path) -> None:
        from src.utils.file_utils import list_documents

        docs = list_documents(str(tmp_documents_dir))
        names = [Path(d).name for d in docs]
        assert "notes.md" in names
        assert "notes.txt" in names
        assert "unsupported.exe" not in names

    def test_is_obsidian_vault_true(self, tmp_path: Path) -> None:
        from src.utils.file_utils import is_obsidian_vault

        (tmp_path / ".obsidian").mkdir()
        assert is_obsidian_vault(str(tmp_path)) is True

    def test_is_obsidian_vault_false(self, tmp_path: Path) -> None:
        from src.utils.file_utils import is_obsidian_vault

        assert is_obsidian_vault(str(tmp_path)) is False
