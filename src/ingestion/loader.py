import re
from pathlib import Path
from typing import Any

from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn

from src.utils.file_utils import list_documents, validate_file
from src.utils.logger import logger


class DocumentLoader:

    def load_document(self, file_path: str) -> list[dict[str, Any]]:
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
            raise ValueError(f"No loader for extension '{ext}'")
        return loader_fn(file_path)

    def load_directory(self, directory_path: str) -> list[dict[str, Any]]:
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
                except Exception as exc:
                    logger.error("Failed to load '{}': {}", file_path, exc)
                finally:
                    progress.advance(task)

        logger.info("Loaded {} page/section(s) from {} file(s)", len(all_pages), len(files))
        return all_pages

    def load_pdf(self, file_path: str) -> list[dict[str, Any]]:
        try:
            import pypdf
        except ImportError:
            raise RuntimeError("pypdf is not installed. Run: pip install pypdf")

        source_file = Path(file_path).name

        try:
            reader = pypdf.PdfReader(file_path)
        except pypdf.errors.PdfReadError as exc:
            raise ValueError(f"Cannot read PDF '{source_file}': {exc}") from exc
        except Exception as exc:
            raise ValueError(f"Failed to open '{source_file}': {exc}") from exc

        if reader.is_encrypted:
            raise ValueError(f"'{source_file}' is encrypted — please decrypt it first.")

        pages = []
        for page_num, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = self._strip_headers_footers(raw)
            if cleaned.strip():
                pages.append({"text": cleaned, "page_number": page_num, "source_file": source_file})

        logger.debug("Extracted {} page(s) from '{}'", len(pages), source_file)
        return pages

    def load_markdown(self, file_path: str) -> list[dict[str, Any]]:
        source_file = Path(file_path).name
        raw = Path(file_path).read_text(encoding="utf-8", errors="replace")
        raw = self._convert_wikilinks(raw)

        result = []
        for section in self._split_markdown_sections(raw):
            if section["text"].strip():
                result.append({
                    "text": section["text"],
                    "heading_path": section["heading_path"],
                    "source_file": source_file,
                })

        logger.debug("Extracted {} section(s) from '{}'", len(result), source_file)
        return result

    def load_text(self, file_path: str) -> list[dict[str, Any]]:
        source_file = Path(file_path).name
        lines = Path(file_path).read_text(encoding="utf-8", errors="replace").splitlines()

        block_size = 100
        result = []
        for i in range(0, max(len(lines), 1), block_size):
            block = "\n".join(lines[i : i + block_size])
            if block.strip():
                result.append({"text": block, "line_start": i + 1, "source_file": source_file})

        logger.debug("Extracted {} block(s) from '{}'", len(result), source_file)
        return result

    def load_docx(self, file_path: str) -> list[dict[str, Any]]:
        try:
            from docx import Document
        except ImportError:
            raise RuntimeError("python-docx is not installed. Run: pip install python-docx")

        source_file = Path(file_path).name
        doc = Document(file_path)
        result = []
        current_heading = ""

        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            if para.style.name.startswith("Heading"):
                current_heading = text
            result.append({"text": text, "heading": current_heading, "source_file": source_file})

        logger.debug("Extracted {} paragraph(s) from '{}'", len(result), source_file)
        return result

    @staticmethod
    def _strip_headers_footers(text: str) -> str:
        lines = text.splitlines()
        if len(lines) <= 4:
            return text

        def short(line: str) -> bool:
            return len(line.split()) < 5

        start = 0
        while start < 2 and start < len(lines) and short(lines[start]):
            start += 1

        end = len(lines)
        while end > len(lines) - 2 and end > start and short(lines[end - 1]):
            end -= 1

        return "\n".join(lines[start:end])

    @staticmethod
    def _convert_wikilinks(text: str) -> str:
        text = re.sub(r"\[\[([^\]|]+)\|([^\]]+)\]\]", r"\2", text)
        text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
        return text

    @staticmethod
    def _split_markdown_sections(text: str) -> list[dict[str, Any]]:
        heading_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
        sections: list[dict[str, Any]] = []
        heading_stack: list[str] = []
        last_end = 0

        for match in heading_pattern.finditer(text):
            content = text[last_end : match.start()].strip()
            if content and sections:
                sections[-1]["text"] += "\n" + content
            elif content:
                sections.append({"heading_path": "", "text": content})

            level = len(match.group(1))
            title = match.group(2).strip()

            if level == 1:
                heading_stack = [title]
            elif level == 2:
                heading_stack = heading_stack[:1] + [title]
            else:
                heading_stack = heading_stack[:2] + [title]

            sections.append({
                "heading_path": " > ".join(heading_stack),
                "text": f"{'#' * level} {title}",
            })
            last_end = match.end()

        tail = text[last_end:].strip()
        if tail:
            if sections:
                sections[-1]["text"] += "\n" + tail
            else:
                sections.append({"heading_path": "", "text": tail})

        return sections
