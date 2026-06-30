"""
File utilities: validation, metadata extraction, and directory scanning.
All filesystem interactions that are shared across modules live here.
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Any

from config import MAX_FILE_SIZE_MB, SUPPORTED_EXTENSIONS
from src.utils.logger import logger


def validate_file(path: str) -> bool:
    """Check that a file has a supported extension and is within the size limit.

    Args:
        path: Absolute or relative path to the file.

    Returns:
        True if the file is valid; raises ValueError otherwise.

    Raises:
        ValueError: If the extension is unsupported or the file is too large.
        FileNotFoundError: If the file does not exist.
    """
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    size_mb = file_path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"File '{file_path.name}' is {size_mb:.1f} MB, "
            f"exceeding the {MAX_FILE_SIZE_MB} MB limit."
        )

    return True


def get_file_metadata(path: str) -> dict[str, Any]:
    """Return basic metadata for a file.

    Args:
        path: Path to the file.

    Returns:
        Dict with keys: filename, extension, size_mb, last_modified.
    """
    file_path = Path(path)
    stat = file_path.stat()
    return {
        "filename": file_path.name,
        "extension": file_path.suffix.lower(),
        "size_mb": round(stat.st_size / (1024 * 1024), 3),
        "last_modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
    }


def list_documents(directory: str) -> list[str]:
    """Recursively find all supported documents in a directory.

    Args:
        directory: Root directory to scan.

    Returns:
        List of absolute path strings for every supported file found.
    """
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    found: list[str] = []
    for file_path in root.rglob("*"):
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            found.append(str(file_path.resolve()))

    logger.info("Found {} document(s) in '{}'", len(found), directory)
    return found


def is_obsidian_vault(directory: str) -> bool:
    """Check whether a directory is an Obsidian vault.

    Obsidian vaults contain a hidden `.obsidian` configuration folder at their root.

    Args:
        directory: Path to the directory to inspect.

    Returns:
        True if the directory looks like an Obsidian vault.
    """
    return (Path(directory) / ".obsidian").is_dir()
