# CyberSec RAG

A personal cybersecurity knowledge assistant that lets you upload your own study notes, certification guides, and pentest reports, then query them with natural language. Answers come directly from your uploaded material, with source references appended automatically by the application on every response.

---

## Upgrade notice

The ChromaDB database **must be rebuilt** after upgrading to this version:

- Collections are now separated per embedding model (`<collection>_<model>`).
- Chunk IDs now use SHA-256 hashes over `source_path`, location, whole-file `chunk_index`, and content hash.
- Similarity scores now use `1 - cosine distance` instead of `1 - (distance / 2)`.
- Re-ingest your documents with `python ingest.py --directory <DIR>` after removing the old `chroma_db/` directory.

---

## What data leaves your machine

- **Query time (LLM):** Your question and the retrieved document chunks are sent to the configured LLM provider (Anthropic Claude or OpenAI GPT-4o).
- **Ingestion and query time (embeddings):**
  - With `EMBEDDING_MODEL=openai`: document chunks and query text are sent to OpenAI (`text-embedding-3-small`).
  - With `EMBEDDING_MODEL=huggingface`: embeddings are computed locally with `BAAI/bge-small-en-v1.5`; model weights are downloaded from Hugging Face Hub on first use.
- **Local storage:** ChromaDB vectors, uploaded documents, and redacted logs remain on your local disk.
- **No silent fallback:** If the configured embedding model cannot initialize, the app fails with a clear error instead of switching providers.

---

## Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| RAG Framework | LlamaIndex Core |
| Vector Database | ChromaDB (local persistent) |
| Embeddings | OpenAI `text-embedding-3-small` or HuggingFace `BAAI/bge-small-en-v1.5` |
| LLM | Claude `claude-sonnet-4-6` or GPT-4o |
| CLI | Rich |
| Web UI | Gradio |

---

## Prerequisites

- Python 3.12 (or Docker)
- An Anthropic API key (`claude-sonnet-4-6`) **or** an OpenAI API key (`gpt-4o`)
- At least one key is required to query; ingestion works without any key if you explicitly set `EMBEDDING_MODEL=huggingface`

---

## Setup (without Docker)

```bash
git clone https://github.com/himanshukumaaar/cybersec-rag.git
cd cybersec-rag

python3.12 -m venv .venv
source .venv/bin/activate

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp .env.example .env
```

For development and running tests:

```bash
pip install -r requirements-dev.txt
```

### Environment variables (`.env`)

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | empty | API key for Claude |
| `OPENAI_API_KEY` | empty | API key for OpenAI LLM and/or embeddings |
| `LLM_PROVIDER` | `claude` | Default LLM provider (`claude` or `openai`) |
| `EMBEDDING_MODEL` | `openai` | Embedding provider (`openai` or `huggingface`) |
| `WEB_UI_HOST` | `127.0.0.1` | Host interface for the web UI (`GRADIO_HOST` also accepted) |
| `GRADIO_PORT` | `7860` | Port for the web UI |
| `WEB_UI_USERNAME` | empty | Login username (required with password when binding publicly) |
| `WEB_UI_PASSWORD` | empty | Login password (required with username when binding publicly) |
| `LLM_TIMEOUT` | `60` | Timeout per LLM API request (`LLM_TIMEOUT_SECONDS` also accepted) |
| `LLM_MAX_RETRIES` | `3` | Retry count for transient LLM errors |
| `MAX_QUESTION_LENGTH` | `2000` | Maximum allowed question length in characters |
| `MIN_SIMILARITY_SCORE` | `0.6` | Minimum cosine similarity required to include a chunk |

The web UI refuses to bind to any non-loopback address unless both `WEB_UI_USERNAME` and `WEB_UI_PASSWORD` are set.

---

## Ingesting your notes

```bash
python ingest.py --file ~/Downloads/Security+_Study_Guide.pdf

python ingest.py --directory ~/Documents/ObsidianVault/

python ingest.py --directory ~/pentest-reports/
```

Re-ingesting an unchanged file skips existing chunks. Re-ingesting a modified file replaces its stale chunks while leaving other files untouched, including files with the same filename in different folders.

---

## Starting the CLI

```bash
python main.py
```

---

## Starting the web UI

```bash
python main.py --web
```

Open `http://127.0.0.1:7860` in your browser. If `WEB_UI_USERNAME` and `WEB_UI_PASSWORD` are set, Gradio prompts for login before granting access.

---

## Setup with Docker

```bash
cp .env.example .env
docker compose up --build
```

The container runs as a non-root user, binds Gradio on `0.0.0.0` inside the container (so `WEB_UI_USERNAME` and `WEB_UI_PASSWORD` are mandatory in `.env`), includes a health check, and publishes the port on `127.0.0.1:7860` only.

---

## Supported file types

| Type | Extension | What's indexed |
|---|---|---|
| PDF | `.pdf` | Page-by-page text; only lines repeated across pages are stripped |
| Markdown | `.md` | Heading levels 1 to 6; headings inside fenced code blocks are ignored |
| Plain text | `.txt` | Split into 100-line blocks |
| Word document | `.docx` | Paragraphs and tables extracted in document order |

Hidden files/folders, `.trash`, and symlinks pointing outside the selected directory are skipped. Files are validated for extension, size, and actual file signature/type.

---

## Ingestion command reference

| Command | Description |
|---|---|
| `python ingest.py --file PATH` | Ingest a single file |
| `python ingest.py --directory DIR` | Ingest all supported files in a folder |
| `python ingest.py --list` | Show all ingested sources with full source path and chunk counts |
| `python ingest.py --stats` | Show overall collection statistics |
| `python ingest.py --delete SOURCE_PATH` | Remove a source by full source path |

---

## CLI command reference

| Command | Description |
|---|---|
| `/sources` | List all ingested documents with source paths |
| `/stats` | Show collection statistics |
| `/provider claude` | Switch to Claude |
| `/provider openai` | Switch to OpenAI |
| `/clear` | Clear the terminal |
| `/help` | Show available commands |
| `/quit` | Exit |

---

## How sources and similarity work

Every answer appends a verified Sources section generated strictly by application code:

```text
Sources:
- Security+_Notes.pdf — Page 42 (score: 0.87)
- CEH_Guide.pdf — Section: Chapter 5 > Network Attacks (score: 0.74)
```

The score is cosine similarity (`1 - cosine distance`). Chunks below `MIN_SIMILARITY_SCORE` (default `0.6`, tuned with `eval/run_eval.py` on `BAAI/bge-small-en-v1.5`) are filtered out. Re-run the evaluation script if you switch to OpenAI embeddings.

---

## Running tests and evaluation

```bash
pip check
ruff check .
pytest
EMBEDDING_MODEL=huggingface python eval/run_eval.py
```

All 65 tests run offline without API keys or network access and cover ingestion (loaders, fenced code blocks, PDF header stripping, DOCX tables, chunk numbering and merging, file validation, symlink rejection, embedder dimension/finite checks, log redaction), retrieval (ranking, cosine scores, invalid distance rejection, filtering, multi-page IDs, safe rollback updates, same-filename isolation, normalized absolute paths, per-model collections), query engine (lazy LLM initialization, validation, retrieval/init/streaming/empty-stream error handling, prompt injection escaping, client retries/timeouts/non-retry auth errors/empty responses), config validation, and web UI auth/isolation.

`eval/run_eval.py` reports Precision@K, Recall@K, MRR, and a similarity threshold sweep against the built-in sample cybersecurity dataset (`eval/questions.jsonl`), separate from user documents.

---

## Security notes and limitations

- Dependency audit (`pip-audit`) currently reports advisories in `chromadb==1.5.9`, `pillow==13.0.0`, and `orjson==3.13.0` with no fixed upstream releases available yet; monitor upstream updates and upgrade when patched versions ship.
- Run `gitleaks` in CI (`.github/workflows/ci.yml`) and locally before pushing changes.
- Re-tune `MIN_SIMILARITY_SCORE` whenever switching embedding models; thresholds are not interchangeable across models.
- Existing ChromaDB databases created with older versions are not compatible and must be rebuilt.

---

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE). Update the copyright holder notice in `LICENSE` appendix if redistributing.

---

## Project structure

```text
cybersec-rag/
├── src/
│   ├── ingestion/
│   │   ├── loader.py
│   │   ├── chunker.py
│   │   └── embedder.py
│   ├── retrieval/
│   │   ├── vector_store.py
│   │   └── query_engine.py
│   ├── llm/
│   │   ├── response.py
│   │   ├── claude_client.py
│   │   ├── openai_client.py
│   │   └── prompt_builder.py
│   ├── interface/
│   │   ├── cli.py
│   │   └── web_ui.py
│   └── utils/
│       ├── logger.py
│       └── file_utils.py
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   └── test_query_engine.py
├── eval/
│   ├── questions.jsonl
│   └── run_eval.py
├── .github/workflows/ci.yml
├── LICENSE
├── main.py
├── ingest.py
├── config.py
├── requirements.txt
├── requirements-dev.txt
├── ruff.toml
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
└── .env.example
```
