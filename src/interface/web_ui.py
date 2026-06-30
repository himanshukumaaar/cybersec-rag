from pathlib import Path

import gradio as gr

from config import GRADIO_PORT
from src.retrieval.query_engine import QueryEngine
from src.utils.logger import logger

_engine: QueryEngine | None = None


def _get_engine() -> QueryEngine:
    global _engine
    if _engine is None:
        _engine = QueryEngine()
    return _engine


def _ingest_file(file_obj) -> tuple[str, list[list[str]]]:
    if file_obj is None:
        return "No file provided.", _get_sources_table()

    from src.ingestion.chunker import TextChunker
    from src.ingestion.embedder import Embedder
    from src.ingestion.loader import DocumentLoader

    file_path = file_obj.name
    loader = DocumentLoader()
    chunker = TextChunker()
    embedder = Embedder()
    engine = _get_engine()

    try:
        pages = loader.load_document(file_path)
        chunks = chunker.chunk_documents(pages)
        embedded = embedder.embed_chunks(chunks)
        result = engine._vector_store.add_documents(embedded)
        msg = (
            f"✓ Ingested '{Path(file_path).name}' — "
            f"{result['added']} new chunks, {result['skipped']} skipped."
        )
        logger.info(msg)
    except Exception as exc:
        msg = f"✗ Error: {exc}"
        logger.error(msg)

    return msg, _get_sources_table()


def _get_sources_table() -> list[list[str]]:
    sources = _get_engine()._vector_store.list_sources()
    return [[s["filename"], str(s["chunk_count"]), s["ingested_at"]] for s in sources]


def _chat(message: str, history: list[list[str]], provider: str) -> str:
    engine = _get_engine()

    if engine._provider != provider.lower():
        try:
            engine.switch_provider(provider.lower())
        except ValueError as exc:
            return str(exc)

    if not message.strip():
        return "Please enter a question."

    try:
        result = engine.query(message)
        answer = result.answer
        if result.sources:
            sources_lines = [
                f"- **{s['filename']}** — {s['location']} (score: {s['score']:.2f})"
                for s in result.sources
            ]
            answer += "\n\n---\n**Sources:**\n" + "\n".join(sources_lines)
        return answer
    except Exception as exc:
        return f"Error: {exc}"


def run_web_ui(port: int = GRADIO_PORT) -> None:
    logger.info("Starting web UI on port {}", port)

    with gr.Blocks(
        title="CyberSec Knowledge RAG",
        theme=gr.themes.Soft(primary_hue="cyan", secondary_hue="blue"),
        css="footer { display: none !important; }",
    ) as demo:

        gr.Markdown(
            "# 🛡️ Cybersecurity Knowledge RAG\n"
            "Upload your notes, ask anything — answers come from your documents."
        )

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.ChatInterface(
                    fn=_chat,
                    additional_inputs=[
                        gr.Dropdown(
                            choices=["Claude", "OpenAI"],
                            value="Claude",
                            label="LLM Provider",
                        )
                    ],
                    description="Ask a question about your uploaded notes.",
                    submit_btn="Ask",
                    retry_btn=None,
                    undo_btn=None,
                )

            with gr.Column(scale=1):
                gr.Markdown("### 📁 Upload Documents")
                file_input = gr.File(
                    label="PDF, Markdown, TXT, DOCX",
                    file_types=[".pdf", ".md", ".txt", ".docx"],
                )
                ingest_status = gr.Textbox(label="Status", interactive=False, lines=2)
                gr.Markdown("### 📚 Ingested Sources")
                sources_df = gr.Dataframe(
                    headers=["Filename", "Chunks", "Ingested At"],
                    value=_get_sources_table,
                    interactive=False,
                    wrap=True,
                )
                refresh_btn = gr.Button("🔄 Refresh")

        file_input.upload(fn=_ingest_file, inputs=[file_input], outputs=[ingest_status, sources_df])
        refresh_btn.click(fn=_get_sources_table, outputs=[sources_df])

    demo.launch(server_port=port, share=False, show_error=True)
