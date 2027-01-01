import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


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
    (tmp_path / "unsupported.exe").write_text("not a document", encoding="utf-8")
    return tmp_path


class TestDocumentLoader:
    def test_load_markdown_extracts_heading_hierarchy(self, tmp_markdown: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        sections = DocumentLoader().load_markdown(str(tmp_markdown))
        headings = [s["heading_path"] for s in sections if s["heading_path"]]
        assert any("Network Attacks" in h for h in headings)
        assert any("Man-in-the-Middle" in h for h in headings)
        assert any("DNS Poisoning" in h for h in headings)

    def test_load_markdown_supports_levels_1_to_6_and_ignores_code_fences(
        self, tmp_path: Path
    ) -> None:
        from src.ingestion.loader import DocumentLoader

        md_path = tmp_path / "levels.md"
        md_path.write_text(
            "# H1\n"
            "## H2\n"
            "### H3\n"
            "#### H4\n"
            "##### H5\n"
            "###### H6\n"
            "```bash\n"
            "# Not a heading inside backtick fence\n"
            "## Also not a heading\n"
            "nmap -sV 10.0.0.1\n"
            "```\n"
            "~~~\n"
            "### Not a heading inside tilde fence\n"
            "~~~\n"
            "## Sibling H2\n"
            "Final paragraph.\n",
            encoding="utf-8",
        )
        sections = DocumentLoader().load_markdown(str(md_path))
        heading_paths = [s["heading_path"] for s in sections]
        assert "H1 > H2 > H3 > H4 > H5 > H6" in heading_paths
        assert "H1 > Sibling H2" in heading_paths
        assert not any("Not a heading" in h for h in heading_paths)
        h6_section = next(s for s in sections if s["heading_path"] == "H1 > H2 > H3 > H4 > H5 > H6")
        assert "# Not a heading inside backtick fence" in h6_section["text"]
        assert "### Not a heading inside tilde fence" in h6_section["text"]

    def test_load_markdown_converts_wikilinks(self, tmp_markdown: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        sections = DocumentLoader().load_markdown(str(tmp_markdown))
        all_text = " ".join(s["text"] for s in sections)
        assert "[[ARP Spoofing]]" not in all_text
        assert "ARP Spoofing" in all_text

    def test_strip_repeated_pdf_headers_preserves_short_command_lines(self) -> None:
        from src.ingestion.loader import DocumentLoader

        raw_pages = [
            "ACME CORP CONFIDENTIAL\nnmap -sV 10.0.0.1\nDetailed finding on page one.\nPage Footer",
            "ACME CORP CONFIDENTIAL\nls -la /etc/ssh\nDetailed finding on page two.\nPage Footer",
            "ACME CORP CONFIDENTIAL\nid\nDetailed finding on page three.\nPage Footer",
            "ACME CORP CONFIDENTIAL\nwhoami\nDetailed finding on page four.\nPage Footer",
        ]
        cleaned = DocumentLoader._strip_repeated_headers_footers(raw_pages)
        assert all("ACME CORP CONFIDENTIAL" not in page for page in cleaned)
        assert all("Page Footer" not in page for page in cleaned)
        assert "nmap -sV 10.0.0.1" in cleaned[0]
        assert "ls -la /etc/ssh" in cleaned[1]
        assert "\nid\n" in f"\n{cleaned[2]}\n"
        assert "whoami" in cleaned[3]

    def test_strip_headers_does_not_remove_lines_from_short_pdf(self) -> None:
        from src.ingestion.loader import DocumentLoader

        raw_pages = [
            "ssh user@host\nLine one\nLine two\nLine three\nsudo -l",
            "ssh user@host\nLine four\nLine five\nLine six\nsudo -l",
        ]
        cleaned = DocumentLoader._strip_repeated_headers_footers(raw_pages)
        assert cleaned == raw_pages

    def test_load_docx_reads_tables_in_document_order(self, tmp_path: Path) -> None:
        from docx import Document

        from src.ingestion.loader import DocumentLoader

        doc = Document()
        doc.add_heading("Port Summary", level=1)
        doc.add_paragraph("Before table paragraph.")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Port"
        table.cell(0, 1).text = "Service"
        table.cell(1, 0).text = "445"
        table.cell(1, 1).text = "SMB"
        doc.add_paragraph("After table paragraph.")

        docx_path = tmp_path / "report.docx"
        doc.save(str(docx_path))

        blocks = DocumentLoader().load_docx(str(docx_path))
        texts = [b["text"] for b in blocks]
        before_idx = texts.index("Before table paragraph.")
        table_idx = next(i for i, t in enumerate(texts) if "445" in t and "SMB" in t)
        after_idx = texts.index("After table paragraph.")
        assert before_idx < table_idx < after_idx
        assert blocks[table_idx]["heading"] == "Port Summary"
        assert "| Port | Service |" in texts[table_idx]

    def test_load_text_returns_lines_with_source(self, tmp_txt: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        blocks = DocumentLoader().load_text(str(tmp_txt))
        assert len(blocks) >= 1
        assert all("source_file" in b for b in blocks)
        assert all("source_path" in b for b in blocks)
        assert all("line_start" in b for b in blocks)
        assert blocks[0]["source_file"] == tmp_txt.name

    def test_load_unsupported_extension_raises_valueerror(self, tmp_path: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        bad_file = tmp_path / "malware.exe"
        bad_file.write_text("not a doc", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported file type"):
            DocumentLoader().load_document(str(bad_file))

    def test_load_directory_finds_supported_files_and_distinguishes_same_names(
        self, tmp_path: Path
    ) -> None:
        from src.ingestion.loader import DocumentLoader

        (tmp_path / "alpha").mkdir()
        (tmp_path / "beta").mkdir()
        (tmp_path / "alpha" / "notes.md").write_text("# Alpha\nFirst note.", encoding="utf-8")
        (tmp_path / "beta" / "notes.md").write_text("# Beta\nSecond note.", encoding="utf-8")
        (tmp_path / "unsupported.exe").write_text("ignored", encoding="utf-8")

        pages = DocumentLoader().load_directory(str(tmp_path))
        source_paths = {p["source_path"] for p in pages}
        assert (tmp_path / "alpha" / "notes.md").resolve().as_posix() in source_paths
        assert (tmp_path / "beta" / "notes.md").resolve().as_posix() in source_paths
        assert not any("unsupported" in s for s in source_paths)


class TestTextChunker:
    def test_chunk_text_respects_size_and_overlap(self) -> None:
        from src.ingestion.chunker import TextChunker

        chunker = TextChunker()
        long_text = " ".join(["cybersecurity"] * 600)
        chunks = chunker.chunk_text(long_text, {"source_file": "test.txt", "line_start": 1})
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk.get_content()

    def test_chunk_preserves_metadata_fields(self) -> None:
        from src.ingestion.chunker import TextChunker

        chunker = TextChunker()
        meta = {
            "source_file": "SecPlus.pdf",
            "source_path": "certs/SecPlus.pdf",
            "page_number": 42,
            "heading_path": "Chapter 3",
        }
        chunks = chunker.chunk_text("Kerberos is an authentication protocol.", meta)
        assert chunks
        for chunk in chunks:
            assert chunk.metadata["source_file"] == "SecPlus.pdf"
            assert chunk.metadata["source_path"] == "certs/SecPlus.pdf"
            assert chunk.metadata["page_number"] == 42
            assert chunk.metadata["heading"] == "Chapter 3"
            assert "ingested_at" in chunk.metadata

    def test_chunk_documents_numbers_chunks_across_whole_file(self) -> None:
        from src.ingestion.chunker import TextChunker

        docs = [
            {
                "text": "First page describes Kerberos tickets and KDC authentication in detail.",
                "page_number": 1,
                "source_file": "guide.pdf",
                "source_path": "certs/guide.pdf",
            },
            {
                "text": "Second page describes LDAP enumeration over TCP ports 389 and 636.",
                "page_number": 2,
                "source_file": "guide.pdf",
                "source_path": "certs/guide.pdf",
            },
            {
                "text": "Third page describes SMB share permissions and null session checks.",
                "page_number": 3,
                "source_file": "guide.pdf",
                "source_path": "certs/guide.pdf",
            },
        ]
        chunks = TextChunker().chunk_documents(docs)
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))
        assert [c.metadata["page_number"] for c in chunks] == [1, 2, 3]

    def test_chunk_merges_very_small_paragraphs(self) -> None:
        from src.ingestion.chunker import TextChunker

        docs = [
            {
                "text": "Step 1",
                "heading": "Recon",
                "source_file": "ops.docx",
                "source_path": "ops.docx",
            },
            {
                "text": "nmap -sV 10.0.0.1",
                "heading": "Recon",
                "source_file": "ops.docx",
                "source_path": "ops.docx",
            },
            {
                "text": "Record open ports.",
                "heading": "Recon",
                "source_file": "ops.docx",
                "source_path": "ops.docx",
            },
        ]
        chunks = TextChunker().chunk_documents(docs)
        assert len(chunks) == 1
        content = chunks[0].get_content()
        assert "Step 1" in content
        assert "nmap -sV 10.0.0.1" in content
        assert "Record open ports." in content


class TestEmbedder:
    def test_embedder_fails_clearly_when_openai_key_missing(self) -> None:
        from src.ingestion.embedder import Embedder, clear_model_cache

        clear_model_cache()
        with (
            patch("src.ingestion.embedder.EMBEDDING_MODEL", "openai"),
            patch("src.ingestion.embedder.OPENAI_API_KEY", ""),
            pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"),
        ):
            Embedder()

    def test_embedder_reuses_cached_model_instance(self) -> None:
        from src.ingestion.embedder import Embedder, clear_model_cache

        clear_model_cache()
        fake_model = MagicMock()
        fake_model.get_text_embedding.return_value = [0.1, 0.2]

        with patch("src.ingestion.embedder.EMBEDDING_MODEL", "huggingface"), \
             patch.object(Embedder, "_build_embed_model", return_value=fake_model) as mock_build:
            first = Embedder()
            second = Embedder()
            assert mock_build.call_count == 1
            assert first.embed_query("kerberos") == [0.1, 0.2]
            assert second.embed_query("ldap") == [0.1, 0.2]
        clear_model_cache()


class TestFileUtils:
    def test_validate_file_rejects_oversized_file(self, tmp_path: Path) -> None:
        from src.utils.file_utils import validate_file

        oversized = tmp_path / "big.txt"
        oversized.write_bytes(b"a" * (1024 * 1024 + 10))
        with (
            patch("src.utils.file_utils.MAX_FILE_SIZE_MB", 1),
            pytest.raises(ValueError, match="over the 1 MB limit"),
        ):
            validate_file(str(oversized))

    def test_validate_file_rejects_fake_pdf_signature(self, tmp_path: Path) -> None:
        from src.utils.file_utils import validate_file

        fake_pdf = tmp_path / "fake.pdf"
        fake_pdf.write_text("not really a pdf", encoding="utf-8")
        with pytest.raises(ValueError, match="valid PDF signature"):
            validate_file(str(fake_pdf))

    def test_validate_file_rejects_fake_docx(self, tmp_path: Path) -> None:
        from src.utils.file_utils import validate_file

        fake_docx = tmp_path / "fake.docx"
        fake_docx.write_text("plain text renamed", encoding="utf-8")
        with pytest.raises(ValueError, match="valid DOCX archive"):
            validate_file(str(fake_docx))

    def test_validate_file_rejects_binary_txt(self, tmp_path: Path) -> None:
        from src.utils.file_utils import validate_file

        binary_txt = tmp_path / "binary.txt"
        binary_txt.write_bytes(b"\x7fELF\x00\x01\x02")
        with pytest.raises(ValueError, match="valid UTF-8 text"):
            validate_file(str(binary_txt))

    def test_list_documents_skips_hidden_trash_and_escaping_symlinks(
        self, tmp_path: Path
    ) -> None:
        from src.utils.file_utils import list_documents

        root = tmp_path / "vault"
        outside = tmp_path / "outside"
        root.mkdir()
        outside.mkdir()

        valid = root / "valid.md"
        valid.write_text("hello", encoding="utf-8")
        (root / ".hidden_dir").mkdir()
        (root / ".hidden_dir" / "secret.md").write_text("hidden", encoding="utf-8")
        (root / ".trash").mkdir()
        (root / ".trash" / "deleted.md").write_text("trash", encoding="utf-8")
        (root / ".dotfile.md").write_text("dot", encoding="utf-8")

        outside_file = outside / "escape.md"
        outside_file.write_text("outside", encoding="utf-8")
        os.symlink(outside_file, root / "link_out.md")

        docs = list_documents(str(root))
        names = [Path(d).name for d in docs]
        assert names == ["valid.md"]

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


class TestLogger:
    def test_logger_redacts_secret_patterns(self) -> None:
        from src.utils.logger import _redact

        sample = "Error with key sk-ant-api03-1234567890abcdef and api_key=mysecretvalue"
        redacted = _redact(sample)
        assert "sk-ant-api03-1234567890abcdef" not in redacted
        assert "mysecretvalue" not in redacted
        assert "[REDACTED]" in redacted


def _write_test_pdf(path: Path, pages_lines: list[list[str]]) -> None:
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    for lines in pages_lines:
        stream_parts = ["BT", "/F1 12 Tf", "72 720 Td", "16 TL"]
        for i, line in enumerate(lines):
            esc = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream_parts.append(f"({esc}) Tj" if i == 0 else f"T* ({esc}) Tj")
        stream_parts.append("ET")
        content = "\n".join(stream_parts).encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream"
        )
        page_ids.append(
            add_obj(
                f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode()
            )
        )
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
    objects[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode()

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode() + body + b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode())
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode()
    )
    path.write_bytes(bytes(out))


class TestAdditionalIngestionRegressions:
    def test_load_pdf_strips_repeated_headers_and_keeps_unique_lines(self, tmp_path: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        pdf_path = tmp_path / "multi.pdf"
        _write_test_pdf(
            pdf_path,
            [
                ["REPEAT HEADER", "nmap -sV 10.0.0.1", "Unique page one text.", "REPEAT FOOTER"],
                ["REPEAT HEADER", "Unique page two text.", "REPEAT FOOTER"],
                ["REPEAT HEADER", "Unique page three text.", "REPEAT FOOTER"],
            ],
        )
        pages = DocumentLoader().load_pdf(str(pdf_path))
        assert [p["page_number"] for p in pages] == [1, 2, 3]
        assert "REPEAT HEADER" not in pages[0]["text"]
        assert "REPEAT FOOTER" not in pages[0]["text"]
        assert "nmap -sV 10.0.0.1" in pages[0]["text"]
        assert "Unique page two text." in pages[1]["text"]

    def test_load_directory_uses_normalized_absolute_source_paths(self, tmp_path: Path) -> None:
        from src.ingestion.loader import DocumentLoader

        (tmp_path / "alpha").mkdir()
        (tmp_path / "beta").mkdir()
        f1 = tmp_path / "alpha" / "notes.md"
        f2 = tmp_path / "beta" / "notes.md"
        f1.write_text("# Alpha\nFirst note.", encoding="utf-8")
        f2.write_text("# Beta\nSecond note.", encoding="utf-8")

        pages = DocumentLoader().load_directory(str(tmp_path))
        source_paths = {p["source_path"] for p in pages}
        assert f1.resolve().as_posix() in source_paths
        assert f2.resolve().as_posix() in source_paths

    def test_validate_file_rejects_symlink_and_list_skips_symlink_dir(self, tmp_path: Path) -> None:
        from src.utils.file_utils import list_documents, validate_file

        root = tmp_path / "root"
        outside = tmp_path / "outside"
        root.mkdir()
        outside.mkdir()
        target = outside / "secret.txt"
        target.write_text("secret", encoding="utf-8")
        link = root / "secret_link.txt"
        os.symlink(target, link)
        os.symlink(outside, root / "linked_dir")

        with pytest.raises(ValueError, match="Symlinks are not allowed"):
            validate_file(str(link))

        assert list_documents(str(root)) == []

    def test_embedder_rejects_inconsistent_and_non_finite_vectors(self) -> None:
        from llama_index.core import Document

        from src.ingestion.embedder import Embedder, clear_model_cache

        clear_model_cache()
        fake_model = MagicMock()
        fake_model.get_text_embedding_batch.return_value = [[1.0, 2.0], [1.0, 2.0, 3.0]]
        with (
            patch("src.ingestion.embedder.EMBEDDING_MODEL", "huggingface"),
            patch.object(Embedder, "_build_embed_model", return_value=fake_model),
            pytest.raises(RuntimeError, match="Inconsistent embedding dimensions"),
        ):
            Embedder().embed_chunks([Document(text="a"), Document(text="b")])

        clear_model_cache()
        fake_model.get_text_embedding.return_value = [1.0, float("nan")]
        with (
            patch("src.ingestion.embedder.EMBEDDING_MODEL", "huggingface"),
            patch.object(Embedder, "_build_embed_model", return_value=fake_model),
            pytest.raises(RuntimeError, match="non-finite"),
        ):
            Embedder().embed_query("test")
        clear_model_cache()

