"""
Logger configuration: loguru with console and rotating file output.
Import `logger` from this module everywhere in the application.
"""

import sys
from pathlib import Path

from loguru import logger


def setup_logger(log_dir: str = "logs") -> None:
    """Configure loguru for console and rotating file output.

    Args:
        log_dir: Directory where the rotating log file will be written.
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    # Remove default sink
    logger.remove()

    # Console sink — human-readable, colourised
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> | {message}",
        level="INFO",
        colorize=True,
    )

    # Rotating file sink — full detail
    logger.add(
        log_path / "app.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
        level="DEBUG",
        rotation="10 MB",
        retention=5,
        compression="zip",
    )

    logger.info("Logger initialised. Log file: {}", log_path / "app.log")


# Initialise on import so every module that does `from src.utils.logger import logger`
# gets a pre-configured instance.
setup_logger()

__all__ = ["logger", "setup_logger"]
