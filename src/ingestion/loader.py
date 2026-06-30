"""
Document loader: reads PDF, Markdown, plain text, and DOCX files into a
standardised list of page/section dicts for downstream chunking.

Every loader returns a list of dicts with at minimum:
    {
        "text": str,
        "source_file": str,
        ... (format-specific keys like page_number, heading_path, line_start)
    }
"""

import re
from pathlib import Path
from typing import Any

from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from src.utils.file_utils import list_documents, validate_file
from src.utils.logger import logger


class DocumentLoader:
    """Loads documents from various formats into a standardised page dict list."""

    # ── Public API ─────────────────────────────────────────────────────────────

    def load_document(self, file_path: str) -> list[dict[str, Any]]:
        """Route to the correct loader based on file extension.

        Args:
            file_path: Path to the document.

        Returns:
            List of page/section dicts.

        Raises:
            ValueError: If the file type is unsupported.
        """
        validate_file(file_path)
        ext = Path(file_path).suffix.lower()
        logger.info("Loading '{}' ({})", Path(file_path).name, ext)

        loaders = {
            ".pdf": self.load_pdf,
            ".md": self.load_markdown,
            ".txt": self.load_text,
            ".docx": self.load_docx,
        }
        loader_fn = loaders.get(ext)
        if loader_fn is None:
            raise ValueError(f"No loader registered for extension '{ext}'")
        return loader_fn(file_path)

    def load_directory(self, directory_path: str) -> list[dict[str, Any]]:
        """Batch-load every supported file in a directory.

        Args:
            directory_path: Root directory to scan recursively.

        Returns:
            Flat list of page/section dicts across all documents.
        """
        files = list_documents(directory_path)
        if not files:
            logger.warning("No supported documents found in '{}'", directory_path)
            return []

        all_pages: list[dict[str, Any]] = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
        ) as progress:
            task = progress.add_task("Loading documents...", total=len(files))
            for file_path in files:
                try:
                    pages = self.load_document(file_path)
                    all_pages.extend(pages)
                    progress.advance(task)
                except Exception as exc:  # noqa: BLE001
                    logger.error("Failed to load '{}': {}", file_path, exc)
                    progress.advance(task)

        logger.info(
            "Loaded {} page/section(s) from {} file(s)", len(all_pages), len(files)
        )
        return all_pages

    # ── PDF ────────────────────────────────────────────────────────────────────

    def load_pdf(self, file_path: str) -> list[dict[str, Any]]:
        """Extract text page-by-page from a PDF.

        Args:
            file_path: Path to the PDF.

        Returns:
            List of dicts with keys: text, page_number, source_file.
        """
        try:
            import pypdf  # type: ignore[import-untyped]
        except ImportError:
            raise RuntimeError("pypdf is not installed. Run: pip install pypdf")

        pages: list[dict[str, Any]] = []
        source_file = Path(file_path).name

        try:
            reader = pypdf.PdfReader(file_path)
        except pypdf.errors.PdfReadError as exc:
            raise ValueError(f"Cannot read PDF '{source_file}': {exc}") from exc
        except Exception as exc:
            raise ValueError(f"Failed to open PDF '{source_file}': {exc}") from exc

        if reader.is_encrypted:
            raise ValueError(
                f"PDF '{source_file}' is encrypted. "
                "Please decrypt it before ingesting."
            )

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = self._strip_pdf_headers_footers(raw_text)
            if cleaned.strip():
                pages.append(
                    {
                        "text": cleaned,
                        "page_number": page_num,
                        "source_file": source_file,
                    }
                )

        logger.debug("Extracted {} page(s) from '{}'", len(pages), source_file)
        return pages

    # ── Markdown ───────────────────────────────────────────────────────────────

    def load_markdown(self, file_path: str) -> list[dict[str, Any]]:
        """Parse a Markdown file, preserving heading hierarchy.

        Handles Obsidian wiki-links by converting [[link]] → link.

        Args:
            file_path: Path to the .md file.

        Returns:
            List of dicts with keys: text, heading_path, source_file.
        """
        source_file = Path(file_path).name
        raw = Path(file_path).read_text(encoding="utf-8", errors="replace")
        raw = self._convert_wikilinks(raw)

        sections = self._split_markdown_sections(raw)
        result: list[dict[str, Any]] = []
        for section in sections:
            if section["text"].strip():
                result.append(
                    {
                        "text": section["text"],
                        "heading_path": section["heading_path"],
                        "source_file": source_file,
                    }
                )

        logger.debug("Extracted {} section(s) from '{}'", len(result), source_file)
        return result

    # ── Plain text ─────────────────────────────────────────────────────────────

    def load_text(self, file_path: str) -> list[dict[str, Any]]:
        """Read a plain text file, splitting into chunks of ~100 lines.

        Args:
            file_path: Path to the .txt file.

        Returns:
            List of dicts with keys: text, line_start, source_file.
        """
        source_file = Path(file_path).name
        lines = Path(file_path).read_text(encoding="utf-8", errors="replace").splitlines()

        BLOCK_SIZE = 100
        result: list[dict[str, Any]] = []
        for i in range(0, max(len(lines), 1), BLOCK_SIZE):
            block = "\n".join(lines[i : i + BLOCK_SIZE])
            if block.strip():
                result.append(
                    {
                        "text": block,
                        "line_start": i + 1,
                        "source_file": source_file,
                    }
                )

        logger.debug("Extracted {} block(s) from '{}'", len(result), source_file)
        return result

    # ── DOCX ───────────────────────────────────────────────────────────────────

    def load_docx(self, file_path: str) -> list[dict[str, Any]]:
        """Extract paragraphs from a DOCX file, preserving heading levels.

        Args:
            file_path: Path to the .docx file.

        Returns:
            List of dicts with keys: text, heading, source_file.
        """
        try:
            from docx import Document  # type: ignore[import-untyped]
        except ImportError:
            raise RuntimeError("python-docx is not installed. Run: pip install python-docx")

        source_file = Path(file_path).name
        doc = Document(file_path)
        result: list[dict[str, Any]] = []
        current_heading = ""

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            if para.style.name.startswith("Heading"):
                current_heading = text
            result.append(
                {
                    "text": text,
                    "heading": current_heading,
                    "source_file": source_file,
                }
            )

        logger.debug("Extracted {} paragraph(s) from '{}'", len(result), source_file)
        return result

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _strip_pdf_headers_footers(text: str) -> str:
        """Heuristically remove short lines at the top and bottom of a page.

        Lines with fewer than 5 words at the very start or end of the extracted
        text are treated as headers/footers and removed.
        """
        lines = text.splitlines()
        if len(lines) <= 4:
            return text

        def _is_short(line: str) -> bool:
            return len(line.split()) < 5

        # Strip from top
        start = 0
        while start < 2 and start < len(lines) and _is_short(lines[start]):
            start += 1

        # Strip from bottom
        end = len(lines)
        while end > len(lines) - 2 and end > start and _is_short(lines[end - 1]):
            end -= 1

        return "\n".join(lines[start:end])

    @staticmethod
    def _convert_wikilinks(text: str) -> str:
        """Replace Obsidian [[wiki-links]] with their display text.

        [[Page Name]] → Page Name
        [[Page Name|Alias]] → Alias
        """
        # [[Page|Alias]] → Alias
        text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
        # [[Page]] → Page
        text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
        return text

    @staticmethod
    def _split_markdown_sections(text: str) -> list[dict[str, Any]]:
        """Split markdown into sections bounded by ATX headings (# / ## / ###).

        Returns a list of dicts with 'heading_path' and 'text'.
        """
        heading_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
        sections: list[dict[str, Any]] = []
        heading_stack: list[str] = []  # tracks current h1 / h2 / h3
        last_end = 0

        for match in heading_pattern.finditer(text):
            # Flush previous section's content
            content = text[last_end : match.start()].strip()
            if content and sections:
                sections[-1]["text"] += "\n" + content
            elif content:
                sections.append(
                    {"heading_path": "", "text": content}
                )

            level = len(match.group(1))  # number of # characters
            title = match.group(2).strip()

            # Update heading stack
            if level == 1:
                heading_stack = [title]
            elif level == 2:
                heading_stack = heading_stack[:1] + [title]
            else:
                heading_stack = heading_stack[:2] + [title]

            sections.append(
                {
                    "heading_path": " > ".join(heading_stack),
                    "text": f"{'#' * level} {title}",
                }
            )
            last_end = match.end()

        # Flush remaining content after last heading
        tail = text[last_end:].strip()
        if tail:
            if sections:
                sections[-1]["text"] += "\n" + tail
            else:
                sections.append({"heading_path": "", "text": tail})

        return sections
