import time
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models import Document, QueryLog
from backend.retrieval.hybrid import retrieve_chunks
from backend.services.ingestion import ingest_pdf
from backend.services.rag import generate_answer

import gc
import os
import tempfile
from fastapi import BackgroundTasks

router = APIRouter(prefix="/api", tags=["ResearchPilot"])


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    mode: Literal["hybrid", "bm25", "vector"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: Optional[List[int]] = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    mode: Literal["hybrid", "bm25", "vector"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)
    document_ids: Optional[List[int]] = None

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB for Render free tier

@router.post("/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Query(default=800, ge=200, le=4000),
    chunk_overlap: int = Query(default=150, ge=0, le=1000),
    db: Session = Depends(get_db),
):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    total_bytes = 0
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp_path = tmp.name
            while True:
                chunk = await file.read(1024 * 1024)  # 1 MB chunks
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="PDF exceeds 10 MB limit.")
                tmp.write(chunk)

        with open(tmp_path, "rb") as f:
            file_bytes = f.read()

        doc = ingest_pdf(
            db=db,
            filename=file.filename or "untitled.pdf",
            file_bytes=file_bytes,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        del file_bytes
        gc.collect()
    finally:
        await file.close()
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    return {
        "id": doc.id,
        "filename": doc.filename,
        "file_hash": doc.file_hash,
        "page_count": doc.page_count,
        "chunk_count": doc.chunk_count,
        "created_at": doc.created_at.isoformat(),
    }


@router.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    return [
        {
            "id": d.id,
            "filename": d.filename,
            "file_hash": d.file_hash,
            "page_count": d.page_count,
            "chunk_count": d.chunk_count,
            "created_at": d.created_at.isoformat(),
        }
        for d in docs
    ]


@router.delete("/documents/{doc_id}")
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found.")
    db.delete(doc)
    db.commit()
    return {"status": "deleted", "id": doc_id}


@router.post("/search")
def search_documents(payload: SearchRequest, db: Session = Depends(get_db)):
    start = time.perf_counter()
    results = retrieve_chunks(
        db=db,
        query=payload.query,
        mode=payload.mode,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
    )
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "query": payload.query,
        "mode": payload.mode,
        "results": results,
        "latency_ms": latency_ms,
    }


@router.post("/ask")
def ask_question(payload: AskRequest, db: Session = Depends(get_db)):
    start = time.perf_counter()
    retrieved_chunks = retrieve_chunks(
        db=db,
        query=payload.question,
        mode=payload.mode,
        top_k=payload.top_k,
        document_ids=payload.document_ids,
    )
    answer, citations = generate_answer(payload.question, retrieved_chunks)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    log_entry = QueryLog(
        question=payload.question,
        answer=answer,
        cited_sources=citations,
        retrieval_mode=payload.mode,
        latency_ms=latency_ms,
    )
    db.add(log_entry)
    db.commit()

    return {
        "question": payload.question,
        "answer": answer,
        "citations": citations,
        "retrieved_chunks": retrieved_chunks,
        "retrieval_mode": payload.mode,
        "latency_ms": latency_ms,
    }


@router.get("/logs")
def get_query_logs(limit: int = Query(default=50, ge=1, le=200), db: Session = Depends(get_db)):
    logs = db.query(QueryLog).order_by(QueryLog.created_at.desc()).limit(limit).all()
    return [
        {
            "id": log.id,
            "question": log.question,
            "answer": log.answer,
            "cited_sources": log.cited_sources,
            "retrieval_mode": log.retrieval_mode,
            "latency_ms": log.latency_ms,
            "created_at": log.created_at.isoformat(),
        }
        for log in logs
    ]
