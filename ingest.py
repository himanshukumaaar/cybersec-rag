import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def _run_ingestion(path: str, is_directory: bool = False) -> None:
    from src.ingestion.chunker import TextChunker
    from src.ingestion.embedder import Embedder
    from src.ingestion.loader import DocumentLoader
    from src.retrieval.vector_store import VectorStore
    from src.utils.file_utils import is_obsidian_vault

    loader = DocumentLoader()
    chunker = TextChunker()
    embedder = Embedder()
    store = VectorStore()

    if is_directory:
        if is_obsidian_vault(path):
            console.print(f"[cyan]Obsidian vault detected at '{path}'[/cyan]")
        console.print(f"[bold]Scanning directory:[/bold] {path}")
        pages = loader.load_directory(path)
    else:
        console.print(f"[bold]Loading:[/bold] {path}")
        pages = loader.load_document(path)

    if not pages:
        console.print("[yellow]No content extracted — nothing to ingest.[/yellow]")
        return

    console.print(f"[green]Loaded {len(pages)} page/section(s)[/green]")

    with console.status("Chunking…"):
        chunks = chunker.chunk_documents(pages)
    console.print(f"[green]Created {len(chunks)} chunk(s)[/green]")

    with console.status("Embedding…"):
        embedded = embedder.embed_chunks(chunks)
    console.print(f"[green]Embedded {len(embedded)} chunk(s)[/green]")

    with console.status("Storing in ChromaDB…"):
        result = store.add_documents(embedded)

    if result["added"] > 0:
        console.print(
            Panel(
                f"[bold green]✓ Done[/bold green]\n"
                f"Added: {result['added']} chunks\n"
                f"Skipped (already ingested): {result['skipped']} chunks",
                title="Success",
                border_style="green",
            )
        )
    else:
        console.print(
            Panel(
                f"[yellow]All {result['skipped']} chunk(s) already ingested — nothing new.[/yellow]",
                title="Nothing new",
                border_style="yellow",
            )
        )


def _list_sources() -> None:
    from src.retrieval.vector_store import VectorStore

    sources = VectorStore().list_sources()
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


def _show_stats() -> None:
    from src.retrieval.vector_store import VectorStore

    stats = VectorStore().get_collection_stats()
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


def _delete_source(source_file: str) -> None:
    from src.retrieval.vector_store import VectorStore

    deleted = VectorStore().delete_source(source_file)
    if deleted:
        console.print(f"[green]✓ Deleted {deleted} chunk(s) for '{source_file}'[/green]")
    else:
        console.print(f"[yellow]No chunks found for '{source_file}'.[/yellow]")


def main() -> None:
    parser = argparse.ArgumentParser(description="CyberSec RAG — Ingest documents")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", metavar="PATH", help="Ingest a single file")
    group.add_argument("--directory", metavar="DIR", help="Ingest all files in a directory")
    group.add_argument("--list", action="store_true", help="List ingested sources")
    group.add_argument("--stats", action="store_true", help="Show collection stats")
    group.add_argument("--delete", metavar="FILENAME", help="Remove a source")

    args = parser.parse_args()

    try:
        if args.file:
            _run_ingestion(args.file, is_directory=False)
        elif args.directory:
            _run_ingestion(args.directory, is_directory=True)
        elif args.list:
            _list_sources()
        elif args.stats:
            _show_stats()
        elif args.delete:
            _delete_source(args.delete)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[bold red]✗ Error:[/bold red] {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Aborted.[/yellow]")
        sys.exit(0)


if __name__ == "__main__":
    main()
