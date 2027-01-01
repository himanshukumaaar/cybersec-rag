import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
)

from src.utils.file_utils import list_documents, validate_file
from src.utils.logger import logger

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_HEADER_FOOTER_SCAN_LINES = 2
_MIN_PAGES_FOR_STRIP = 3
_REPEAT_PAGE_RATIO = 0.6


class DocumentLoader:

    def load_document(self, file_path: str, source_path: str | None = None) -> list[dict[str, Any]]:
        validate_file(file_path)
        ext = Path(file_path).suffix.lower()
        resolved_source = source_path or str(Path(file_path).resolve())
        logger.info("Loading '{}' ({})", Path(file_path).name, ext)

        loaders = {
            ".pdf": self.load_pdf,
            ".md": self.load_markdown,
            ".txt": self.load_text,
            ".docx": self.load_docx,
        }
        loader_fn = loaders.get(ext)
        if loader_fn is None:
            raise ValueError(f"No loader for extension '{ext}'")
        return loader_fn(file_path, source_path=resolved_source)

    def load_directory(self, directory_path: str) -> list[dict[str, Any]]:
        root = Path(directory_path).resolve()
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
                    rel_source = Path(file_path).resolve().relative_to(root).as_posix()
                    pages = self.load_document(file_path, source_path=rel_source)
                    all_pages.extend(pages)
                except (FileNotFoundError, ValueError, RuntimeError, PermissionError, OSError) as exc:
                    logger.error("Failed to load '{}': {}", Path(file_path).name, exc)
                finally:
                    progress.advance(task)

        logger.info("Loaded {} page/section(s) from {} file(s)", len(all_pages), len(files))
        return all_pages

    def load_pdf(self, file_path: str, source_path: str | None = None) -> list[dict[str, Any]]:
        try:
            import pypdf
        except ImportError as exc:
            raise RuntimeError("pypdf is not installed. Run: pip install pypdf") from exc

        source_file = Path(file_path).name
        resolved_source = source_path or str(Path(file_path).resolve())

        try:
            reader = pypdf.PdfReader(file_path)
        except pypdf.errors.PdfReadError as exc:
            raise ValueError(f"Cannot read PDF '{source_file}': {exc}") from exc
        except Exception as exc:
            raise ValueError(f"Failed to open '{source_file}': {exc}") from exc

        if reader.is_encrypted:
            raise ValueError(f"'{source_file}' is encrypted — please decrypt it first.")

        raw_pages = [page.extract_text() or "" for page in reader.pages]
        cleaned_pages = self._strip_repeated_headers_footers(raw_pages)

        pages = []
        for page_num, cleaned in enumerate(cleaned_pages, start=1):
            if cleaned.strip():
                pages.append({
                    "text": cleaned,
                    "page_number": page_num,
                    "source_file": source_file,
                    "source_path": resolved_source,
                })

        logger.debug("Extracted {} page(s) from '{}'", len(pages), source_file)
        return pages

    def load_markdown(self, file_path: str, source_path: str | None = None) -> list[dict[str, Any]]:
        source_file = Path(file_path).name
        resolved_source = source_path or str(Path(file_path).resolve())
        raw = Path(file_path).read_text(encoding="utf-8", errors="replace")

        result = []
        for section in self._split_markdown_sections(raw):
            text = section["text"]
            if text.strip():
                result.append({
                    "text": text,
                    "heading_path": section["heading_path"],
                    "source_file": source_file,
                    "source_path": resolved_source,
                })

        logger.debug("Extracted {} section(s) from '{}'", len(result), source_file)
        return result

    def load_text(self, file_path: str, source_path: str | None = None) -> list[dict[str, Any]]:
        source_file = Path(file_path).name
        resolved_source = source_path or str(Path(file_path).resolve())
        lines = Path(file_path).read_text(encoding="utf-8", errors="replace").splitlines()

        block_size = 100
        result = []
        for i in range(0, max(len(lines), 1), block_size):
            block = "\n".join(lines[i : i + block_size])
            if block.strip():
                result.append({
                    "text": block,
                    "line_start": i + 1,
                    "source_file": source_file,
                    "source_path": resolved_source,
                })

        logger.debug("Extracted {} block(s) from '{}'", len(result), source_file)
        return result

    def load_docx(self, file_path: str, source_path: str | None = None) -> list[dict[str, Any]]:
        try:
            from docx import Document
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError as exc:
            raise RuntimeError(
                "python-docx is not installed. Run: pip install python-docx"
            ) from exc

        source_file = Path(file_path).name
        resolved_source = source_path or str(Path(file_path).resolve())
        doc = Document(file_path)
        result: list[dict[str, Any]] = []
        current_heading = ""

        for child in doc.element.body.iterchildren():
            tag = child.tag
            if tag.endswith("}p"):
                para = Paragraph(child, doc)
                text = para.text.strip()
                if not text:
                    continue
                style_name = para.style.name if para.style and para.style.name else ""
                if style_name.startswith("Heading"):
                    current_heading = text
                result.append({
                    "text": text,
                    "heading": current_heading,
                    "source_file": source_file,
                    "source_path": resolved_source,
                })
            elif tag.endswith("}tbl"):
                table_text = self._extract_docx_table_text(Table(child, doc))
                if table_text:
                    result.append({
                        "text": table_text,
                        "heading": current_heading,
                        "source_file": source_file,
                        "source_path": resolved_source,
                    })

        logger.debug("Extracted {} block(s) from '{}'", len(result), source_file)
        return result

    @staticmethod
    def _extract_docx_table_text(table: Any) -> str:
        rows: list[str] = []
        for row in table.rows:
            seen_tcs: set[int] = set()
            cells: list[str] = []
            for cell in row.cells:
                tc_id = id(cell._tc)
                if tc_id in seen_tcs:
                    continue
                seen_tcs.add(tc_id)
                cell_text = " ".join(cell.text.split())
                cells.append(cell_text)
            if any(cells):
                rows.append("| " + " | ".join(cells) + " |")
        return "\n".join(rows)

    @staticmethod
    def _strip_repeated_headers_footers(raw_pages: list[str]) -> list[str]:
        if len(raw_pages) < _MIN_PAGES_FOR_STRIP:
            return raw_pages

        threshold = max(2, math.ceil(len(raw_pages) * _REPEAT_PAGE_RATIO))
        header_counts: Counter[str] = Counter()
        footer_counts: Counter[str] = Counter()
        split_pages = [page.splitlines() for page in raw_pages]

        for lines in split_pages:
            non_empty = [line.strip() for line in lines if line.strip()]
            if not non_empty:
                continue
            for candidate in set(non_empty[:_HEADER_FOOTER_SCAN_LINES]):
                header_counts[candidate] += 1
            for candidate in set(non_empty[-_HEADER_FOOTER_SCAN_LINES:]):
                footer_counts[candidate] += 1

        repeated_headers = {line for line, count in header_counts.items() if count >= threshold}
        repeated_footers = {line for line, count in footer_counts.items() if count >= threshold}

        if not repeated_headers and not repeated_footers:
            return raw_pages

        cleaned_pages: list[str] = []
        for lines in split_pages:
            non_empty_indices = [idx for idx, line in enumerate(lines) if line.strip()]
            if not non_empty_indices:
                cleaned_pages.append("")
                continue

            drop_indices: set[int] = set()
            for idx in non_empty_indices[:_HEADER_FOOTER_SCAN_LINES]:
                if lines[idx].strip() in repeated_headers:
                    drop_indices.add(idx)
            for idx in non_empty_indices[-_HEADER_FOOTER_SCAN_LINES:]:
                if lines[idx].strip() in repeated_footers:
                    drop_indices.add(idx)

            kept = [line for idx, line in enumerate(lines) if idx not in drop_indices]
            cleaned_pages.append("\n".join(kept))

        return cleaned_pages

    @staticmethod
    def _convert_wikilinks(text: str) -> str:
        text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
        text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
        return text

    @classmethod
    def _split_markdown_sections(cls, text: str) -> list[dict[str, Any]]:
        sections: list[dict[str, Any]] = []
        heading_stack: list[tuple[int, str]] = []
        current_heading_path = ""
        current_lines: list[str] = []

        fence_char: str | None = None
        fence_len = 0

        def flush() -> None:
            content = "\n".join(current_lines).strip()
            if content:
                sections.append({"heading_path": current_heading_path, "text": content})
            current_lines.clear()

        for line in text.splitlines():
            if fence_char is not None:
                current_lines.append(line)
                close_pattern = rf"^ {{0,3}}{re.escape(fence_char)}{{{fence_len},}}\s*$"
                if re.match(close_pattern, line):
                    fence_char = None
                    fence_len = 0
                continue

            fence_match = _FENCE_OPEN_RE.match(line)
            if fence_match:
                marker = fence_match.group(1)
                fence_char = marker[0]
                fence_len = len(marker)
                current_lines.append(line)
                continue

            heading_match = _HEADING_RE.match(line)
            if heading_match:
                flush()
                level = len(heading_match.group(1))
                title = cls._convert_wikilinks(heading_match.group(2).strip())

                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current_heading_path = " > ".join(item[1] for item in heading_stack)
                current_lines.append(f"{'#' * level} {title}")
                continue

            current_lines.append(cls._convert_wikilinks(line))

        flush()
        return sections

