import hmac
import ipaddress
import threading
from pathlib import Path

import gradio as gr

from config import (
    GRADIO_HOST,
    GRADIO_PORT,
    LLM_PROVIDER,
    WEB_UI_PASSWORD,
    WEB_UI_USERNAME,
)
from src.retrieval.query_engine import QueryEngine
from src.retrieval.vector_store import VectorStore
from src.utils.logger import logger

_vector_store: VectorStore | None = None
_engines: dict[str, QueryEngine] = {}
_state_lock = threading.Lock()


def _is_loopback_host(host: str) -> bool:
    cleaned = host.strip().lower()
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _validate_launch_auth(host: str, username: str, password: str) -> tuple[str, str] | None:
    has_user = bool(username.strip())
    has_pass = bool(password)
    if has_user != has_pass:
        raise ValueError("Both WEB_UI_USERNAME and WEB_UI_PASSWORD must be set together.")
    if not _is_loopback_host(host) and not (has_user and has_pass):
        raise RuntimeError(
            "Refusing to bind web UI to a non-loopback host without WEB_UI_USERNAME "
            "and WEB_UI_PASSWORD configured."
        )
    if has_user and has_pass:
        return (username.strip(), password)
    return None


def _get_vector_store() -> VectorStore:
    global _vector_store
    with _state_lock:
        if _vector_store is None:
            _vector_store = VectorStore()
        return _vector_store


def _get_engine(provider: str | None = None) -> QueryEngine:
    selected = (provider or LLM_PROVIDER).strip().lower()
    if selected not in ("claude", "openai"):
        raise ValueError(f"Unknown provider '{selected}'. Use 'claude' or 'openai'.")
    store = _get_vector_store()
    with _state_lock:
        if selected not in _engines:
            _engines[selected] = QueryEngine(provider=selected, vector_store=store)
        return _engines[selected]


def _ingest_file(file_obj) -> tuple[str, list[list[str]]]:
    if file_obj is None:
        return "No file provided.", _get_sources_table()

    from src.ingestion.chunker import TextChunker
    from src.ingestion.loader import DocumentLoader

    file_path = file_obj if isinstance(file_obj, str) else file_obj.name
    file_name = Path(file_path).name

    try:
        loader = DocumentLoader()
        chunker = TextChunker()
        engine = _get_engine(LLM_PROVIDER)
        pages = loader.load_document(file_path)
        if not pages:
            return f"No extractable text found in '{file_name}'.", _get_sources_table()
        chunks = chunker.chunk_documents(pages)
        embedded = engine.embed_chunks(chunks)
        result = engine.add_documents(embedded)
        msg = (
            f"Ingested '{file_name}' — "
            f"{result['added']} new, {result['skipped']} skipped, "
            f"{result.get('deleted', 0)} replaced."
        )
        logger.info(msg)
    except Exception:
        logger.exception("Failed to ingest uploaded file '{}'", file_name)
        msg = "Failed to process the uploaded file. Check the server logs for details."

    return msg, _get_sources_table()


def _get_sources_table() -> list[list[str]]:
    try:
        sources = _get_engine(LLM_PROVIDER).list_sources()
        return [
            [
                s.get("source_path", s["filename"]),
                s["filename"],
                str(s["chunk_count"]),
                s["ingested_at"],
            ]
            for s in sources
        ]
    except Exception:
        logger.exception("Failed to load sources table")
        return []


def _chat(message: str, history: list, provider: str) -> str:
    if not message or not message.strip():
        return "Please enter a question."

    selected = (provider or LLM_PROVIDER).strip().lower()
    try:
        engine = _get_engine(selected)
        result = engine.query(message)
        answer = result.answer
        if result.sources:
            sources_lines = [
                f"- **{s['filename']}** — {s['location']} (score: {s['score']:.2f})"
                for s in result.sources
            ]
            answer += "\n\n---\n**Sources:**\n" + "\n".join(sources_lines)
        return answer
    except ValueError as exc:
        logger.warning("Rejected invalid web UI query: {}", exc)
        return "Your request could not be processed. Please check your input and try again."
    except Exception:
        logger.exception("Web UI chat request failed for provider '{}'", selected)
        return "Unable to answer right now. Please try again later."


def build_demo() -> gr.Blocks:
    default_provider = LLM_PROVIDER if LLM_PROVIDER in ("claude", "openai") else "claude"

    with gr.Blocks(title="CyberSec Knowledge RAG") as demo:
        gr.Markdown(
            "# Cybersecurity Knowledge RAG\n"
            "Upload your notes, ask anything — answers come from your documents."
        )

        with gr.Row():
            with gr.Column(scale=3):
                gr.ChatInterface(
                    fn=_chat,
                    additional_inputs=[
                        gr.Dropdown(
                            choices=[("Claude", "claude"), ("OpenAI", "openai")],
                            value=default_provider,
                            label="LLM Provider",
                        )
                    ],
                    description="Ask a question about your uploaded notes.",
                    submit_btn="Ask",
                )

            with gr.Column(scale=1):
                gr.Markdown("### Upload Documents")
                file_input = gr.File(
                    label="PDF, Markdown, TXT, DOCX",
                    file_types=[".pdf", ".md", ".txt", ".docx"],
                )
                ingest_status = gr.Textbox(label="Status", interactive=False, lines=2)
                gr.Markdown("### Ingested Sources")
                sources_df = gr.Dataframe(
                    headers=["Source Path", "Filename", "Chunks", "Ingested At"],
                    value=_get_sources_table,
                    interactive=False,
                    wrap=True,
                )
                refresh_btn = gr.Button("Refresh")

        file_input.upload(fn=_ingest_file, inputs=[file_input], outputs=[ingest_status, sources_df])
        refresh_btn.click(fn=_get_sources_table, outputs=[sources_df])

    return demo


def _make_auth_fn(username: str, password: str):
    def _verify(input_user: str, input_pass: str) -> bool:
        user_ok = hmac.compare_digest(input_user.encode("utf-8"), username.encode("utf-8"))
        pass_ok = hmac.compare_digest(input_pass.encode("utf-8"), password.encode("utf-8"))
        return user_ok and pass_ok

    return _verify


def run_web_ui(
    host: str = GRADIO_HOST,
    port: int = GRADIO_PORT,
    username: str = WEB_UI_USERNAME,
    password: str = WEB_UI_PASSWORD,
) -> None:
    credentials = _validate_launch_auth(host, username, password)
    auth_fn = _make_auth_fn(*credentials) if credentials else None

    logger.info("Starting web UI on {}:{} (auth={})", host, port, bool(auth_fn))
    demo = build_demo()
    demo.launch(
        server_name=host,
        server_port=port,
        share=False,
        show_error=False,
        auth=auth_fn,
        theme=gr.themes.Soft(primary_hue="cyan", secondary_hue="blue"),
        css="footer { display: none !important; }",
    )

