import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Cybersecurity Knowledge RAG")
    parser.add_argument("--web", action="store_true", help="Launch the Gradio web UI")
    args = parser.parse_args()

    if args.web:
        from src.interface.web_ui import run_web_ui
        run_web_ui()
    else:
        from src.interface.cli import run_cli
        run_cli()


if __name__ == "__main__":
    main()
