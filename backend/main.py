from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session
from pathlib import Path

from backend import models  # noqa: F401 - ensures all models are registered
from backend.api.routes import router as api_router
from backend.database import Base, DB_BACKEND, engine, get_db
from backend.services.embeddings import get_embedding_backend

Base.metadata.create_all(bind=engine)

app = FastAPI(title="ResearchPilot AI", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)


@app.get("/health")
def health_check(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {
        "status": "ok",
        "service": "ResearchPilot AI",
        "database": DB_BACKEND,
        "embedding_backend": get_embedding_backend(),
    }
    from pathlib import Path
from fastapi.responses import FileResponse

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

@app.get("/")
def serve_frontend():
    return FileResponse(FRONTEND_DIR / "index.html")
