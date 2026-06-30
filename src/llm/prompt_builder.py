from src.retrieval.vector_store import RetrievalResult


def build_system_prompt() -> str:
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
    parts = []
    for chunk in retrieved_chunks:
        meta = chunk.metadata
        location = _format_location(meta)
        parts.append(f"[Source: {meta.get('source_file', 'unknown')} | {location}]\n{chunk.text}")

    context = "\n\n".join(parts)
    return f"Context from your notes:\n\n{context}\n\nQuestion: {question}"


def _format_location(meta: dict) -> str:
    if "page_number" in meta:
        return f"Page {meta['page_number']}"
    if meta.get("heading"):
        return f"Section: {meta['heading']}"
    if "line_start" in meta:
        return f"Line {meta['line_start']}"
    return f"Chunk {meta.get('chunk_index', '?')}"
