"""
Cybersecurity Knowledge RAG — main entry point.

  python main.py        → Interactive Rich CLI
  python main.py --web  → Gradio web UI on port 7860
"""

import argparse
import sys


def main() -> None:
    """Route to CLI or web UI based on command-line argument."""
    parser = argparse.ArgumentParser(
        description="Cybersecurity Knowledge RAG",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py           # start interactive CLI\n"
            "  python main.py --web     # start Gradio web UI\n"
        ),
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the Gradio web UI instead of the CLI",
    )
    args = parser.parse_args()

    if args.web:
        from src.interface.web_ui import run_web_ui
        run_web_ui()
    else:
        from src.interface.cli import run_cli
        run_cli()


if __name__ == "__main__":
    main()
