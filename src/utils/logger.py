import re
import sys
from pathlib import Path

from loguru import logger

from config import ANTHROPIC_API_KEY, LOGS_DIR, OPENAI_API_KEY

_SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9\-_]{10,}"),
    re.compile(r"sk-[A-Za-z0-9\-_]{16,}"),
    re.compile(r"(?i)(api[_-]?key|authorization|password|bearer)\s*[:=]\s*['\"]?[^\s'\",;]+"),
]


def _redact(text: str) -> str:
    redacted = text
    for secret in (ANTHROPIC_API_KEY, OPENAI_API_KEY):
        if secret:
            redacted = redacted.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def _patch_record(record: dict) -> None:
    record["message"] = _redact(record["message"])


def setup_logger(log_dir: str | None = None) -> None:
    log_path = Path(log_dir or LOGS_DIR)
    log_path.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.configure(patcher=_patch_record)

    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> | {message}",
        level="INFO",
        colorize=True,
        diagnose=False,
        backtrace=False,
    )

    logger.add(
        log_path / "app.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
        level="DEBUG",
        rotation="10 MB",
        retention=5,
        compression="zip",
        diagnose=False,
        backtrace=False,
    )


setup_logger()

__all__ = ["logger", "setup_logger"]

