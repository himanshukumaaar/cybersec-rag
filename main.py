import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Cybersecurity Knowledge RAG")
    parser.add_argument("--web", action="store_true", help="Launch the Gradio web UI")
    args = parser.parse_args()

    try:
        if args.web:
            from src.interface.web_ui import run_web_ui
            run_web_ui()
        else:
            from src.interface.cli import run_cli
            run_cli()
    except (ValueError, RuntimeError, FileNotFoundError, PermissionError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nAborted.", file=sys.stderr)
        sys.exit(0)
    except Exception:
        print("Unexpected error occurred. Check the logs for details.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

