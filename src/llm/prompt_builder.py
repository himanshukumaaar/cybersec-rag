"""
Prompt builder: constructs system and query prompts for the LLM.
Keeps all prompt engineering in one place for easy iteration.
"""

from src.retrieval.vector_store import RetrievalResult


def build_system_prompt() -> str:
    """Return the cybersecurity assistant system prompt.

    The prompt instructs the LLM to answer strictly from provided context,
    never hallucinate, and always end with a Sources section.
    """
    return (
        "You are a cybersecurity knowledge assistant. "
        "You answer questions strictly based on the provided context from the user's "
        "personal notes, certifications, and research materials. "
        "If the answer is not present in the provided context, say exactly: "
        "'This topic is not covered in your uploaded notes.' "
        "Never add information from outside the provided context. "
        "Always end your response with a Sources section that lists every document "
        "and location you referenced."
    )


def build_query_prompt(question: str, retrieved_chunks: list[RetrievalResult]) -> str:
    """Format retrieved chunks and the user question into a single prompt.

    Each chunk is formatted as:
        [Source: filename | Page/Section: location]
        {chunk_text}

    Args:
        question: The user's raw question string.
        retrieved_chunks: List of RetrievalResult objects from the vector store.

    Returns:
        Formatted prompt string ready to send to the LLM.
    """
    formatted_parts: list[str] = []
    for chunk in retrieved_chunks:
        meta = chunk.metadata
        source = meta.get("source_file", "unknown")
        location = _format_location(meta)
        header = f"[Source: {source} | {location}]"
        formatted_parts.append(f"{header}\n{chunk.text}")

    context_block = "\n\n".join(formatted_parts)
    return f"Context from your notes:\n\n{context_block}\n\nQuestion: {question}"


def _format_location(meta: dict) -> str:
    """Build a human-readable location string from chunk metadata."""
    if "page_number" in meta:
        return f"Page {meta['page_number']}"
    if "heading" in meta and meta["heading"]:
        return f"Section: {meta['heading']}"
    if "line_start" in meta:
        return f"Line {meta['line_start']}"
    return f"Chunk {meta.get('chunk_index', '?')}"
