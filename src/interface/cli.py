import sys
import time

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from src.utils.logger import logger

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
[bold cyan]Commands:[/bold cyan]
  /sources   — list all ingested documents
  /stats     — show collection statistics
  /clear     — clear the screen
  /provider  [claude|openai] — switch LLM
  /help      — this screen
  /quit      — exit
"""


def run_cli() -> None:
    console.print(f"[bold green]{_BANNER}[/bold green]")

    try:
        from src.retrieval.query_engine import QueryEngine
        engine = QueryEngine()
    except (ValueError, RuntimeError, OSError) as exc:
        logger.error("CLI failed to start: {}", type(exc).__name__)
        console.print(f"[bold red]Failed to start:[/bold red] {exc}")
        sys.exit(1)

    stats = engine.get_stats()
    console.print(
        Panel(
            f"Collection: [cyan]{stats['collection_name']}[/cyan]  |  "
            f"Chunks: [green]{stats['total_chunks']}[/green]  |  "
            f"Sources: [green]{stats['unique_sources']}[/green]  |  "
            f"Provider: [yellow]{engine.provider.upper()}[/yellow]\n\n"
            f"Type /help for commands.",
            title="[bold]CyberSec RAG[/bold]",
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

        if user_input.startswith("/"):
            _handle_command(user_input, engine)
            continue

        start = time.perf_counter()
        answer_text = ""

        console.print("[bold green]Assistant[/bold green]")
        try:
            with Live(console=console, refresh_per_second=12) as live:
                for token in engine.stream_query(user_input):
                    answer_text += token
                    live.update(Markdown(answer_text))
            if not answer_text.strip():
                console.print("[yellow]No response was returned. Please try again.[/yellow]")
        except KeyboardInterrupt:
            console.print("\n[yellow]Response interrupted.[/yellow]")
        except Exception:
            logger.exception("Error while streaming response in CLI")
            console.print(
                "\n[bold red]Error:[/bold red] Unable to complete the response. Check logs for details."
            )

        console.print(f"\n[dim]{time.perf_counter() - start:.2f}s[/dim]")


def _handle_command(cmd: str, engine) -> None:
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
        sources = engine.list_sources()
        if not sources:
            console.print("[yellow]No documents ingested yet.[/yellow]")
            return
        table = Table(title="Ingested Sources", show_lines=True)
        table.add_column("Source Path", style="cyan")
        table.add_column("Filename", style="white")
        table.add_column("Chunks", style="green", justify="right")
        table.add_column("Ingested At", style="dim")
        for s in sources:
            table.add_row(
                s.get("source_path", s["filename"]),
                s["filename"],
                str(s["chunk_count"]),
                s["ingested_at"],
            )
        console.print(table)

    elif verb == "/stats":
        stats = engine.get_stats()
        console.print(Panel(
            "\n".join([
                f"Collection:      [cyan]{stats['collection_name']}[/cyan]",
                f"DB path:         [dim]{stats['db_path']}[/dim]",
                f"Total chunks:    [green]{stats['total_chunks']}[/green]",
                f"Unique sources:  [green]{stats['unique_sources']}[/green]",
            ]),
            title="[bold]Stats[/bold]",
            border_style="blue",
        ))

    elif verb == "/provider":
        if arg not in ("claude", "openai"):
            console.print("[yellow]Usage: /provider claude  or  /provider openai[/yellow]")
            return
        try:
            engine.switch_provider(arg)
            console.print(f"[green]Switched to [bold]{arg.upper()}[/bold][/green]")
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")

    else:
        console.print(f"[yellow]Unknown command '{verb}'. Type /help for options.[/yellow]")

