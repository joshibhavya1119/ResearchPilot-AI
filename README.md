# ResearchPilot-AI

Grounded PDF research assistant with **Hybrid Retrieval (BM25 + Vector RRF)**, page-level citations, FastAPI + SQLAlchemy + PostgreSQL (Supabase), and a 512MB-safe Render deployment.

**Live Demo:** https://researchpilot-ai-h2es.onrender.com

## Screenshots

| Workspace & Sources | Hybrid Query & Citations |
| --- | --- |
| ![Workspace UI](assets/ui-home.png) | ![Hybrid Query](assets/hybrid-query.png) |

## Features
- Streaming PDF upload with size check, SHA-256 deduplication, `pypdf` extraction, and batched DB inserts.
- Hybrid retrieval (BM25 + Vector RRF), plus `bm25` and `vector` modes.
- Extractive grounded Q&A by default (zero LLM API key required), with optional LLM synthesis.
- Query audit logs via `/api/logs`.

## Tech Stack
- **Backend:** FastAPI, Uvicorn, SQLAlchemy, Pydantic
- **Database:** PostgreSQL (Supabase) with SQLite fallback locally
- **Frontend:** HTML/CSS/JS served by FastAPI
- **Deploy:** Docker (`python:3.11-slim`, `${PORT:-8000}`) on Render Free Tier

## 512MB Free Tier Fix Notes
- Removed `sentence-transformers` from `requirements.txt` and defaulted `embeddings.py` to `HashingVectorizer` (384-dim L2-normalized) so Render doesn't OOM-kill during upload (`502`).
- Streamed uploads to temp files with cleanup and batched ingestion + `gc.collect()`.

## Local Run
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --reload