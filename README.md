# CyberSec RAG

A personal cybersecurity knowledge assistant that lets you upload your own study notes, certification guides, and pentest reports, then query them with natural language. Answers come directly from your uploaded material, with exact source references on every response.

Imagine uploading your CEH notes and asking *"how does Kerberos work?"* — you get a clear explanation pulled straight from your own Chapter 3 with the exact page number cited at the bottom. No generic AI filler, no hallucinated facts that contradict your source material.

---

## What it does

- **Ingest** PDFs, Markdown (including Obsidian vaults), plain text, and DOCX files
- **Store** all document vectors locally in ChromaDB — no cloud, no external database
- **Query** in plain English — the system finds the most relevant chunks from your notes, sends them to Claude or GPT-4o, and returns an answer grounded in your material
- **Cite sources** — every answer ends with a Sources section showing the filename and page/section it pulled from
- **Remember across sessions** — ChromaDB persists between runs; you only ingest once

---

## Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| RAG Framework | LlamaIndex |
| Vector Database | ChromaDB (local persistent) |
| Embeddings | OpenAI `text-embedding-3-small` or HuggingFace `BAAI/bge-small-en-v1.5` |
| LLM | Claude `claude-sonnet-4-6` or GPT-4o |
| CLI | Rich |
| Web UI | Gradio |

---

## Prerequisites

- Python 3.11 or higher (or Docker)
- An Anthropic API key (`claude-sonnet-4-6`) **or** an OpenAI API key (`gpt-4o`)
- At least one key is required to query; ingestion works without any key if you use the HuggingFace fallback embedder

---

## Setup (without Docker)

```bash
git clone https://github.com/yourname/cybersec-rag.git
cd cybersec-rag

# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# Install dependencies
pip install -r requirements.txt

# Configure
cp .env.example .env
# Open .env and fill in your API key(s)
```

### `.env` file

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...          # optional
LLM_PROVIDER=claude            # or openai
EMBEDDING_MODEL=openai         # or huggingface (no OpenAI key needed)
```

---

## Ingesting your notes

```bash
# Single file
python ingest.py --file ~/Downloads/Security+_Study_Guide.pdf

# Entire Obsidian vault
python ingest.py --directory ~/Documents/ObsidianVault/

# Any folder of mixed files
python ingest.py --directory ~/pentest-reports/
```

The first ingest of a file creates chunks and stores them. Running the same command again skips already-ingested chunks, so it is safe to re-run after adding new files.

---

## Starting the CLI

```bash
python main.py
```

You'll see a startup banner with your collection stats and the active LLM. Just type a question and press Enter.

---

## Starting the web UI

```bash
python main.py --web
```

Open [http://localhost:7860](http://localhost:7860) in your browser. Upload files directly from the UI and chat in real time.

---

## Setup with Docker

```bash
cp .env.example .env
# Fill in your API key(s) in .env

docker-compose up --build
```

Open [http://localhost:7860](http://localhost:7860). Your `documents/` and `chroma_db/` directories are mounted as volumes, so all data persists across container restarts.

---

## Supported file types

| Type | Extension | What's indexed |
|---|---|---|
| PDF | `.pdf` | Text extracted page by page, with page number in every chunk |
| Markdown | `.md` | Sections split by heading, full heading path in every chunk |
| Plain text | `.txt` | Split into 100-line blocks |
| Word document | `.docx` | Paragraphs with heading context |

---

## Example questions

```
How does Kerberos authentication work?
What are the phases of a penetration test?
Explain the difference between IDS and IPS.
What port does LDAP use?
How does a SQL injection attack work?
What is the purpose of the MITRE ATT&CK framework?
How do I enumerate SMB shares during a pentest?
What is the difference between symmetric and asymmetric encryption?
```

---

## Ingestion command reference

| Command | Description |
|---|---|
| `python ingest.py --file PATH` | Ingest a single file |
| `python ingest.py --directory DIR` | Ingest all supported files in a folder |
| `python ingest.py --list` | Show all ingested sources with chunk counts |
| `python ingest.py --stats` | Show overall collection statistics |
| `python ingest.py --delete FILENAME` | Remove a source and all its chunks |

---

## CLI command reference

| Command | Description |
|---|---|
| `/sources` | List all ingested documents |
| `/stats` | Show collection statistics |
| `/provider claude` | Switch to Claude |
| `/provider openai` | Switch to OpenAI |
| `/clear` | Clear the terminal |
| `/help` | Show available commands |
| `/quit` | Exit |

---

## How sources work

Every answer includes a Sources section that looks like this:

```
Sources:
- Security+_Notes.pdf — Page 42 (score: 0.87)
- CEH_Guide.pdf — Section: Chapter 5 > Network Attacks (score: 0.74)
```

The score is the cosine similarity between your question and the retrieved chunk. Higher is more relevant. Chunks below 0.3 similarity are never used.

The system is configured to only answer from your uploaded context. If you ask about something that's not in any of your notes, it will tell you instead of making something up.

---

## Switching between Claude and OpenAI

Set the default in `.env`:

```
LLM_PROVIDER=claude   # or openai
```

Or switch mid-session in the CLI:

```
/provider openai
/provider claude
```

Both providers use the same prompt template and return the same response structure.

---

## Running tests

```bash
pytest tests/ -v --tb=short
```

All 19 tests cover ingestion (loaders, chunker, file utils), retrieval (vector store operations), and query engine logic (with mocked LLM calls).

---

## Project structure

```
cybersec-rag/
├── src/
│   ├── ingestion/
│   │   ├── loader.py       # PDF / MD / TXT / DOCX document loaders
│   │   ├── chunker.py      # LlamaIndex SentenceSplitter chunking
│   │   └── embedder.py     # OpenAI / HuggingFace embedding
│   ├── retrieval/
│   │   ├── vector_store.py # ChromaDB persistent store
│   │   └── query_engine.py # Orchestrates search + LLM call
│   ├── llm/
│   │   ├── claude_client.py
│   │   ├── openai_client.py
│   │   └── prompt_builder.py
│   ├── interface/
│   │   ├── cli.py          # Rich interactive chat loop
│   │   └── web_ui.py       # Gradio web interface
│   └── utils/
│       ├── logger.py       # loguru configuration
│       └── file_utils.py   # validation, metadata, directory scanning
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   └── test_query_engine.py
├── documents/              # drop your files here
├── chroma_db/              # auto-created, never committed
├── logs/                   # rotating log files
├── main.py                 # entry point
├── ingest.py               # standalone ingestion CLI
├── config.py               # all constants and env loading
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```
