from datetime import datetime
from pathlib import Path
from typing import Any

from config import MAX_FILE_SIZE_MB, SUPPORTED_EXTENSIONS
from src.utils.logger import logger


def validate_file(path: str) -> bool:
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    size_mb = file_path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"File '{file_path.name}' is {size_mb:.1f} MB, which is over the {MAX_FILE_SIZE_MB} MB limit."
        )

    return True


def get_file_metadata(path: str) -> dict[str, Any]:
    file_path = Path(path)
    stat = file_path.stat()
    return {
        "filename": file_path.name,
        "extension": file_path.suffix.lower(),
        "size_mb": round(stat.st_size / (1024 * 1024), 3),
        "last_modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
    }


def list_documents(directory: str) -> list[str]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    found = [
        str(p.resolve())
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    logger.info("Found {} document(s) in '{}'", len(found), directory)
    return found


def is_obsidian_vault(directory: str) -> bool:
    return (Path(directory) / ".obsidian").is_dir()
