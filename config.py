import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _get_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got '{raw}'") from exc


def _get_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got '{raw}'") from exc


BASE_DIR: Path = Path(__file__).parent
CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", str(BASE_DIR / "chroma_db"))
DOCUMENTS_DIR: str = os.getenv("DOCUMENTS_DIR", str(BASE_DIR / "documents"))
LOGS_DIR: str = os.getenv("LOGS_DIR", str(BASE_DIR / "logs"))

CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "cybersec_knowledge").strip()

CHUNK_SIZE: int = _get_int_env("CHUNK_SIZE", 512)
CHUNK_OVERLAP: int = _get_int_env("CHUNK_OVERLAP", 50)
MIN_CHUNK_CHARS: int = _get_int_env("MIN_CHUNK_CHARS", 80)

TOP_K_RESULTS: int = _get_int_env("TOP_K_RESULTS", 5)
MIN_SIMILARITY_SCORE: float = _get_float_env("MIN_SIMILARITY_SCORE", 0.6)

EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "openai").strip().lower()
OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
HUGGINGFACE_EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"

LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "claude").strip().lower()
LLM_MODEL_CLAUDE: str = "claude-sonnet-4-6"
LLM_MODEL_OPENAI: str = "gpt-4o"

ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

LLM_TIMEOUT: float = _get_float_env(
    "LLM_TIMEOUT",
    _get_float_env("LLM_TIMEOUT_SECONDS", 60.0),
)
LLM_TIMEOUT_SECONDS: float = LLM_TIMEOUT
LLM_MAX_RETRIES: int = _get_int_env("LLM_MAX_RETRIES", 3)
MAX_QUESTION_LENGTH: int = _get_int_env("MAX_QUESTION_LENGTH", 2000)

MAX_FILE_SIZE_MB: int = _get_int_env("MAX_FILE_SIZE_MB", 50)
SUPPORTED_EXTENSIONS: list[str] = [".pdf", ".md", ".txt", ".docx"]

WEB_UI_HOST: str = os.getenv("WEB_UI_HOST", os.getenv("GRADIO_HOST", "127.0.0.1")).strip()
GRADIO_HOST: str = WEB_UI_HOST
GRADIO_PORT: int = _get_int_env("GRADIO_PORT", 7860)
WEB_UI_USERNAME: str = os.getenv("WEB_UI_USERNAME", "")
WEB_UI_PASSWORD: str = os.getenv("WEB_UI_PASSWORD", "")


def validate_config() -> None:
    if not CHROMA_COLLECTION_NAME:
        raise ValueError("CHROMA_COLLECTION_NAME must not be empty")
    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than 0")
    if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be >= 0 and < CHUNK_SIZE")
    if MIN_CHUNK_CHARS < 0:
        raise ValueError("MIN_CHUNK_CHARS must be >= 0")
    if TOP_K_RESULTS <= 0:
        raise ValueError("TOP_K_RESULTS must be greater than 0")
    if not (0.0 <= MIN_SIMILARITY_SCORE <= 1.0):
        raise ValueError("MIN_SIMILARITY_SCORE must be between 0.0 and 1.0")
    if EMBEDDING_MODEL not in {"openai", "huggingface"}:
        raise ValueError(
            f"Unsupported EMBEDDING_MODEL '{EMBEDDING_MODEL}'. Use 'openai' or 'huggingface'."
        )
    if LLM_PROVIDER not in {"claude", "openai"}:
        raise ValueError(f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. Use 'claude' or 'openai'.")
    if LLM_TIMEOUT <= 0:
        raise ValueError("LLM_TIMEOUT must be greater than 0")
    if LLM_MAX_RETRIES < 0:
        raise ValueError("LLM_MAX_RETRIES must be >= 0")
    if MAX_QUESTION_LENGTH <= 0:
        raise ValueError("MAX_QUESTION_LENGTH must be greater than 0")
    if MAX_FILE_SIZE_MB <= 0:
        raise ValueError("MAX_FILE_SIZE_MB must be greater than 0")
    if not WEB_UI_HOST:
        raise ValueError("WEB_UI_HOST must not be empty")
    if not (1 <= GRADIO_PORT <= 65535):
        raise ValueError("GRADIO_PORT must be between 1 and 65535")
    has_user = bool(WEB_UI_USERNAME.strip())
    has_pass = bool(WEB_UI_PASSWORD)
    if has_user != has_pass:
        raise ValueError("WEB_UI_USERNAME and WEB_UI_PASSWORD must both be set together.")


validate_config()

