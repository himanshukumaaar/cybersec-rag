"""
CLI interface: Rich-powered interactive chat loop for the cybersecurity RAG.
Start with `python main.py` (no arguments).
"""

import sys
import time

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

console = Console()

_BANNER = """
 ██████╗ ██╗   ██╗██████╗ ███████╗██████╗ ███████╗███████╗ ██████╗
██╔════╝ ╚██╗ ██╔╝██╔══██╗██╔════╝██╔══██╗██╔════╝██╔════╝██╔════╝
██║       ╚████╔╝ ██████╔╝█████╗  ██████╔╝███████╗█████╗  ██║
██║        ╚██╔╝  ██╔══██╗██╔══╝  ██╔══██╗╚════██║██╔══╝  ██║
╚██████╗    ██║   ██████╔╝███████╗██║  ██║███████║███████╗╚██████╗
 ╚═════╝    ╚═╝   ╚═════╝ ╚══════╝╚═╝  ╚═╝╚══════╝╚══════╝ ╚═════╝
                  Cybersecurity Knowledge RAG
"""

_HELP_TEXT = """
[bold cyan]Available commands:[/bold cyan]
  /sources   — list all ingested documents
  /stats     — show collection statistics
  /clear     — clear the terminal
  /provider  [claude|openai] — switch LLM provider
  /help      — show this help
  /quit      — exit

[dim]Or just type a question and press Enter.[/dim]
"""


def run_cli() -> None:
    """Start the interactive CLI chat session."""
    console.print(f"[bold green]{_BANNER}[/bold green]")

    # Initialise query engine — this connects to ChromaDB and builds the LLM client
    try:
        from src.retrieval.query_engine import QueryEngine
        engine = QueryEngine()
    except Exception as exc:
        console.print(f"[bold red]Failed to initialise:[/bold red] {exc}")
        sys.exit(1)

    stats = engine._vector_store.get_collection_stats()
    console.print(
        Panel(
            f"Collection: [cyan]{stats['collection_name']}[/cyan]  |  "
            f"Chunks: [green]{stats['total_chunks']}[/green]  |  "
            f"Sources: [green]{stats['unique_sources']}[/green]  |  "
            f"Provider: [yellow]{engine._provider.upper()}[/yellow]\n\n"
            f"Type /help for commands or start asking questions.",
            title="[bold]CyberSec RAG — Ready[/bold]",
            border_style="blue",
        )
    )

    while True:
        try:
            user_input = Prompt.ask("\n[bold cyan]You[/bold cyan]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        # ── Commands ────────────────────────────────────────────────────────
        if user_input.startswith("/"):
            _handle_command(user_input, engine)
            continue

        # ── Query ───────────────────────────────────────────────────────────
        start = time.perf_counter()
        answer_text = ""

        console.print("[bold green]Assistant[/bold green]")
        with Live(console=console, refresh_per_second=12) as live:
            for token in engine.stream_query(user_input):
                answer_text += token
                live.update(Markdown(answer_text))

        elapsed = time.perf_counter() - start
        console.print(f"\n[dim]Response time: {elapsed:.2f}s[/dim]")


def _handle_command(cmd: str, engine: "QueryEngine") -> None:  # type: ignore[name-defined]  # noqa: F821
    """Dispatch a /command entered by the user."""
    parts = cmd.split(maxsplit=1)
    verb = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if verb == "/quit":
        console.print("[dim]Goodbye.[/dim]")
        sys.exit(0)

    elif verb == "/clear":
        console.clear()

    elif verb == "/help":
        console.print(_HELP_TEXT)

    elif verb == "/sources":
        sources = engine._vector_store.list_sources()
        if not sources:
            console.print("[yellow]No documents ingested yet.[/yellow]")
            return
        table = Table(title="Ingested Sources", show_lines=True)
        table.add_column("Filename", style="cyan")
        table.add_column("Chunks", style="green", justify="right")
        table.add_column("Ingested At", style="dim")
        for s in sources:
            table.add_row(s["filename"], str(s["chunk_count"]), s["ingested_at"])
        console.print(table)

    elif verb == "/stats":
        stats = engine._vector_store.get_collection_stats()
        console.print(Panel(
            "\n".join([
                f"Collection:      [cyan]{stats['collection_name']}[/cyan]",
                f"DB path:         [dim]{stats['db_path']}[/dim]",
                f"Total chunks:    [green]{stats['total_chunks']}[/green]",
                f"Unique sources:  [green]{stats['unique_sources']}[/green]",
            ]),
            title="[bold]Collection Stats[/bold]",
            border_style="blue",
        ))

    elif verb == "/provider":
        if arg not in ("claude", "openai"):
            console.print("[yellow]Usage: /provider claude  or  /provider openai[/yellow]")
            return
        try:
            engine.switch_provider(arg)
            console.print(f"[green]Switched to provider: [bold]{arg.upper()}[/bold][/green]")
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")

    else:
        console.print(f"[yellow]Unknown command '{verb}'. Type /help for available commands.[/yellow]")
