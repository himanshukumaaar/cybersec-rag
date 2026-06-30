"""
Text chunker: splits loaded page/section dicts into overlapping token chunks
using LlamaIndex's SentenceSplitter.  Every chunk carries the full source
metadata so the vector store can surface exact references later.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE
from src.utils.logger import logger


class TextChunker:
    """Chunks document page/section dicts into LlamaIndex Document objects."""

    def __init__(self) -> None:
        self._splitter = SentenceSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def chunk_documents(self, document_list: list[dict[str, Any]]) -> list[Document]:
        """Chunk every page/section dict and return a flat list of Documents.

        Args:
            document_list: Output from any DocumentLoader method.

        Returns:
            Flat list of LlamaIndex Document objects with attached metadata.
        """
        all_chunks: list[Document] = []
        for page_dict in document_list:
            chunks = self.chunk_text(page_dict["text"], page_dict)
            all_chunks.extend(chunks)

        logger.info("Created {} chunk(s) from {} page/section(s)", len(all_chunks), len(document_list))
        return all_chunks

    def chunk_text(
        self,
        text: str,
        metadata: dict[str, Any],
    ) -> list[Document]:
        """Split a single text block into overlapping chunks with metadata.

        The heading context (heading_path / heading / page_number) is prepended
        to every chunk so each one is self-contained for retrieval.

        Args:
            text: Raw text to chunk.
            metadata: Page/section dict from the loader (source_file, etc.).

        Returns:
            List of LlamaIndex Document objects.
        """
        if not text.strip():
            return []

        heading_context = self._extract_heading_context(metadata)
        ingested_at = datetime.now(timezone.utc).isoformat()

        # Build a temporary Document and let SentenceSplitter do the work
        temp_doc = Document(text=text)
        nodes = self._splitter.get_nodes_from_documents([temp_doc])

        chunks: list[Document] = []
        for idx, node in enumerate(nodes):
            chunk_text = node.get_content()
            if heading_context:
                chunk_text = f"{heading_context}\n\n{chunk_text}"

            chunk_metadata = {
                "source_file": metadata.get("source_file", "unknown"),
                "file_type": self._infer_file_type(metadata),
                "chunk_index": idx,
                "ingested_at": ingested_at,
            }

            # Attach format-specific fields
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

    # ── Private helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _extract_heading_context(metadata: dict[str, Any]) -> str:
        """Return a short heading prefix to prepend to every chunk."""
        if "heading_path" in metadata and metadata["heading_path"]:
            return f"[Section: {metadata['heading_path']}]"
        if "heading" in metadata and metadata["heading"]:
            return f"[Heading: {metadata['heading']}]"
        if "page_number" in metadata:
            return f"[Page {metadata['page_number']}]"
        if "line_start" in metadata:
            return f"[Lines starting at {metadata['line_start']}]"
        return ""

    @staticmethod
    def _infer_file_type(metadata: dict[str, Any]) -> str:
        """Infer file type from metadata keys or source filename."""
        source = metadata.get("source_file", "")
        if source.endswith(".pdf") or "page_number" in metadata:
            return "pdf"
        if source.endswith(".md") or "heading_path" in metadata:
            return "markdown"
        if source.endswith(".txt") or "line_start" in metadata:
            return "text"
        if source.endswith(".docx"):
            return "docx"
        return "unknown"
