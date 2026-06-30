"""
Application configuration: all runtime constants and environment variable loading.
Never hardcode values in other modules — import everything from here.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR: Path = Path(__file__).parent
CHROMA_DB_PATH: str = str(BASE_DIR / "chroma_db")
DOCUMENTS_DIR: str = str(BASE_DIR / "documents")
LOGS_DIR: str = str(BASE_DIR / "logs")

# ── ChromaDB ───────────────────────────────────────────────────────────────────
CHROMA_COLLECTION_NAME: str = "cybersec_knowledge"

# ── Chunking ───────────────────────────────────────────────────────────────────
CHUNK_SIZE: int = 512
CHUNK_OVERLAP: int = 50

# ── Retrieval ──────────────────────────────────────────────────────────────────
TOP_K_RESULTS: int = 5
MIN_SIMILARITY_SCORE: float = 0.3

# ── Embedding ──────────────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "openai")
OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
HUGGINGFACE_EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"

# ── LLM ───────────────────────────────────────────────────────────────────────
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "claude").lower()
LLM_MODEL_CLAUDE: str = "claude-sonnet-4-6"
LLM_MODEL_OPENAI: str = "gpt-4o"

# ── API Keys ───────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

# ── File handling ──────────────────────────────────────────────────────────────
MAX_FILE_SIZE_MB: int = 50
SUPPORTED_EXTENSIONS: list[str] = [".pdf", ".md", ".txt", ".docx"]

# ── Web UI ─────────────────────────────────────────────────────────────────────
GRADIO_PORT: int = 7860
