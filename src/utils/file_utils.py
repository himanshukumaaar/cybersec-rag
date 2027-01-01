import os
import zipfile
from pathlib import Path

from config import MAX_FILE_SIZE_MB, SUPPORTED_EXTENSIONS
from src.utils.logger import logger

_TEXT_SAMPLE_BYTES = 8192
_IGNORED_DIR_NAMES = {".trash"}


def _is_valid_text_file(file_path: Path) -> bool:
    with open(file_path, "rb") as handle:
        sample = handle.read(_TEXT_SAMPLE_BYTES)
    if b"\x00" in sample:
        return False
    if sample.startswith((b"%PDF-", b"\x89PNG", b"\xff\xd8\xff", b"MZ", b"\x7fELF")):
        return False
    for trim in range(4):
        chunk = sample if trim == 0 else sample[:-trim]
        try:
            chunk.decode("utf-8")
            return True
        except UnicodeDecodeError:
            continue
    return False


def _is_valid_pdf_file(file_path: Path) -> bool:
    with open(file_path, "rb") as handle:
        header = handle.read(5)
    return header == b"%PDF-"


def _is_valid_docx_file(file_path: Path) -> bool:
    if not zipfile.is_zipfile(file_path):
        return False
    try:
        with zipfile.ZipFile(file_path, "r") as archive:
            names = set(archive.namelist())
            return "[Content_Types].xml" in names and "word/document.xml" in names
    except (zipfile.BadZipFile, OSError):
        return False


def validate_file(path: str) -> bool:
    file_path = Path(path)

    if file_path.is_symlink():
        raise ValueError(f"Symlinks are not allowed: '{file_path.name}'")

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if not file_path.is_file():
        raise ValueError(f"Not a regular file: {path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise ValueError(f"File '{file_path.name}' is empty.")

    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise ValueError(
            f"File '{file_path.name}' is {size_mb:.1f} MB, which is over the {MAX_FILE_SIZE_MB} MB limit."
        )

    if ext == ".pdf" and not _is_valid_pdf_file(file_path):
        raise ValueError(f"File '{file_path.name}' does not have a valid PDF signature.")
    if ext == ".docx" and not _is_valid_docx_file(file_path):
        raise ValueError(f"File '{file_path.name}' is not a valid DOCX archive.")
    if ext in {".txt", ".md"} and not _is_valid_text_file(file_path):
        raise ValueError(f"File '{file_path.name}' does not contain valid UTF-8 text.")

    return True


def _is_hidden_or_ignored(name: str) -> bool:
    return name.startswith(".") or name.lower() in _IGNORED_DIR_NAMES


def list_documents(directory: str) -> list[str]:
    root = Path(directory).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    if not root.is_dir():
        raise ValueError(f"Not a directory: {directory}")

    found: list[str] = []
    seen_resolved: set[Path] = set()

    for current_root, dir_names, file_names in os.walk(root, followlinks=False):
        dir_names[:] = sorted(
            d for d in dir_names
            if not _is_hidden_or_ignored(d) and not (Path(current_root) / d).is_symlink()
        )
        for name in sorted(file_names):
            if _is_hidden_or_ignored(name):
                continue
            candidate = Path(current_root) / name
            if candidate.is_symlink():
                logger.warning("Skipping symlink: '{}'", candidate.name)
                continue
            if candidate.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                resolved = candidate.resolve(strict=True)
            except OSError:
                logger.warning("Skipping unreadable entry '{}'", candidate.name)
                continue
            if not resolved.is_relative_to(root):
                logger.warning("Skipping path leaving directory: '{}'", candidate.name)
                continue
            if not resolved.is_file() or resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)
            found.append(str(resolved))

    logger.info("Found {} document(s) in '{}'", len(found), directory)
    return found


def is_obsidian_vault(directory: str) -> bool:
    return (Path(directory) / ".obsidian").is_dir()

