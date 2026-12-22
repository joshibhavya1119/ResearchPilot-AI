# ResearchPilot AI

Production-ready v1 of **ResearchPilot AI**: a hybrid-retrieval RAG assistant for PDFs with grounded inline citations, PostgreSQL (Supabase) + automatic SQLite fallback, and a clean dark-themed frontend.

## Setup

```powershell
# 1. Activate virtual environment
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment (optional for local SQLite + extractive mode)
cp .env.example .env
```

## Run Backend

```powershell
.\venv\Scripts\uvicorn.exe backend.main:app --reload
```

API docs: http://127.0.0.1:8000/docs  
Health check: http://127.0.0.1:8000/health

## Run Frontend

Open `frontend/index.html` directly in your browser (or serve it with `python -m http.server 3000 -d frontend`).

## Run Tests

```powershell
.\venv\Scripts\pytest.exe -v
```
