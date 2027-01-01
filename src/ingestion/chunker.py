import re
from datetime import datetime, timezone
from typing import Any

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, MIN_CHUNK_CHARS
from src.utils.logger import logger

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


class TextChunker:

    def __init__(self) -> None:
        self._splitter = SentenceSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

    def chunk_documents(self, document_list: list[dict[str, Any]]) -> list[Document]:
        merged_docs = self._merge_small_entries(document_list)
        all_chunks: list[Document] = []
        file_counters: dict[str, int] = {}

        for page_dict in merged_docs:
            source_key = page_dict.get("source_path") or page_dict.get("source_file", "unknown")
            start_index = file_counters.get(source_key, 0)
            chunks = self.chunk_text(page_dict["text"], page_dict, start_index=start_index)
            file_counters[source_key] = start_index + len(chunks)
            all_chunks.extend(chunks)

        logger.info("Created {} chunk(s) from {} page/section(s)", len(all_chunks), len(document_list))
        return all_chunks

    def chunk_text(
        self,
        text: str,
        metadata: dict[str, Any],
        start_index: int = 0,
    ) -> list[Document]:
        if not text.strip():
            return []

        prepared_text = self._merge_small_paragraphs(text)
        heading_context = self._extract_heading_context(metadata)
        ingested_at = datetime.now(timezone.utc).isoformat()
        source_file = metadata.get("source_file", "unknown")
        source_path = metadata.get("source_path") or source_file

        nodes = self._splitter.get_nodes_from_documents([Document(text=prepared_text)])

        chunks = []
        for offset, node in enumerate(nodes):
            chunk_text = node.get_content()
            if heading_context:
                chunk_text = f"{heading_context}\n\n{chunk_text}"

            chunk_metadata: dict[str, Any] = {
                "source_file": source_file,
                "source_path": source_path,
                "file_type": self._infer_file_type(metadata),
                "chunk_index": start_index + offset,
                "ingested_at": ingested_at,
            }

            if "page_number" in metadata:
                chunk_metadata["page_number"] = metadata["page_number"]
            if "heading_path" in metadata:
                chunk_metadata["heading"] = metadata["heading_path"]
            elif "heading" in metadata:
                chunk_metadata["heading"] = metadata["heading"]
            if "line_start" in metadata:
                chunk_metadata["line_start"] = metadata["line_start"]

            chunks.append(Document(text=chunk_text, metadata=chunk_metadata))

        return chunks

    @staticmethod
    def _entry_location_key(entry: dict[str, Any]) -> tuple[Any, ...]:
        source_key = entry.get("source_path") or entry.get("source_file", "unknown")
        return (
            source_key,
            entry.get("page_number"),
            entry.get("heading_path", entry.get("heading")),
            entry.get("line_start"),
        )

    @classmethod
    def _merge_small_entries(cls, document_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not document_list or MIN_CHUNK_CHARS <= 0:
            return document_list

        max_merged_chars = CHUNK_SIZE * 4
        merged: list[dict[str, Any]] = []

        for entry in document_list:
            text = entry.get("text", "").strip()
            if not text:
                continue
            if not merged:
                merged.append({**entry, "text": text})
                continue

            prev = merged[-1]
            same_location = cls._entry_location_key(prev) == cls._entry_location_key(entry)
            combined_len = len(prev["text"]) + 2 + len(text)
            if (
                same_location
                and combined_len <= max_merged_chars
                and (len(prev["text"]) < MIN_CHUNK_CHARS or len(text) < MIN_CHUNK_CHARS)
            ):
                prev["text"] = f"{prev['text']}\n\n{text}"
            else:
                merged.append({**entry, "text": text})

        return merged

    @staticmethod
    def _split_preserving_fences(text: str) -> list[str]:
        blocks: list[str] = []
        current: list[str] = []
        fence_char: str | None = None
        fence_len = 0

        for line in text.splitlines():
            if fence_char is not None:
                current.append(line)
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
                current.append(line)
                continue

            if not line.strip():
                if current:
                    blocks.append("\n".join(current).strip())
                    current.clear()
                continue

            current.append(line)

        if current:
            blocks.append("\n".join(current).strip())

        return [block for block in blocks if block]

    @classmethod
    def _merge_small_paragraphs(cls, text: str) -> str:
        if MIN_CHUNK_CHARS <= 0:
            return text

        paragraphs = cls._split_preserving_fences(text)
        if len(paragraphs) <= 1:
            return text.strip()

        merged: list[str] = []
        for para in paragraphs:
            if merged and len(merged[-1]) < MIN_CHUNK_CHARS:
                merged[-1] = f"{merged[-1]}\n\n{para}"
            elif merged and len(para) < MIN_CHUNK_CHARS:
                merged[-1] = f"{merged[-1]}\n\n{para}"
            else:
                merged.append(para)

        return "\n\n".join(merged)

    @staticmethod
    def _extract_heading_context(metadata: dict[str, Any]) -> str:
        if metadata.get("heading_path"):
            return f"[Section: {metadata['heading_path']}]"
        if metadata.get("heading"):
            return f"[Heading: {metadata['heading']}]"
        if "page_number" in metadata:
            return f"[Page {metadata['page_number']}]"
        if "line_start" in metadata:
            return f"[Lines starting at {metadata['line_start']}]"
        return ""

    @staticmethod
    def _infer_file_type(metadata: dict[str, Any]) -> str:
        source = (metadata.get("source_file") or metadata.get("source_path") or "").lower()
        if source.endswith(".pdf") or "page_number" in metadata:
            return "pdf"
        if source.endswith(".md") or "heading_path" in metadata:
            return "markdown"
        if source.endswith(".txt") or "line_start" in metadata:
            return "text"
        if source.endswith(".docx"):
            return "docx"
        return "unknown"

