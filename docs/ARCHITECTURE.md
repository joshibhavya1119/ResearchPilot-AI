# ResearchPilot AI — Architecture

```
+-------------------+        HTTP / JSON        +-------------------------------+
|  Frontend (HTML)  | ------------------------> |       FastAPI (main.py)       |
|  frontend/        | <------------------------ |   CORS + /health + /api/*     |
+-------------------+                           +---------------+---------------+
                                                                |
          +-----------------------------------------------------+-----------------------------------------------------+
          |                                                     |                                                     |
          v                                                     v                                                     v
+-------------------+                                 +-------------------+                                 +-------------------+
| Ingestion Service |                                 | Hybrid Retrieval  |                                 |    RAG Service    |
|  ingestion.py     |                                 |    hybrid.py      |                                 |      rag.py       |
| - SHA-256 dedup   |                                 | - BM25 (rank_bm25)|                                 | - OpenAI /        |
| - pypdf extract   |                                 | - Vector cosine   |                                 |   OpenRouter      |
| - Sliding chunks  |                                 | - RRF Fusion      |                                 | - Extractive      |
| - Embeddings      |                                 +---------+---------+                                 |   fallback        |
+---------+---------+                                           |                                           +---------+---------+
          |                                                     |                                                     |
          +-----------------------------------------------------+-----------------------------------------------------+
                                                                |
                                                                v
                                                +-------------------------------+
                                                |   SQLAlchemy ORM (models.py)  |
                                                |   PostgreSQL (Supabase .env)  |
                                                |   or SQLite fallback          |
                                                +-------------------------------+
```

## Data Flow
1. **Ingestion**: `POST /api/documents/upload` -> SHA-256 deduplication -> `pypdf` page extraction -> overlapping chunking -> 384-dim embeddings -> `Document` + `DocumentChunk` rows.
2. **Retrieval**: `POST /api/search` -> BM25 + Vector cosine similarity -> Reciprocal Rank Fusion (RRF, `k=60`) -> top-k chunks with metadata.
3. **Grounded Q&A**: `POST /api/ask` -> retrieval -> strict-grounding LLM prompt (or deterministic extractive fallback) -> inline `[filename, p. X]` citations -> `QueryLog`.
