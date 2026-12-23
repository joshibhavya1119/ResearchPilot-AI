import gc
import hashlib
import io
import os
import re
from typing import List, Tuple

from fastapi import HTTPException
from pypdf import PdfReader
from sqlalchemy.orm import Session

from backend.models import Document, DocumentChunk
from backend.services.embeddings import embed_texts

MAX_INGEST_CHUNKS = int(os.getenv("MAX_INGEST_CHUNKS", "250"))
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "16"))


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> List[str]:
    """Split text into overlapping chunks, preferring paragraph/sentence boundaries."""
    cleaned = _clean_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    step_back = min(chunk_overlap, max(chunk_size - 1, 0))

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            window = cleaned[start:end]
            split_at = max(
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind(" "),
            )
            if split_at > chunk_size // 3:
                end = start + split_at + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= len(cleaned):
            break
        start = max(end - step_back, start + 1)

    return chunks


def extract_pdf_pages(file_bytes: bytes) -> Tuple[int, List[Tuple[int, str]]]:
    """Extract (page_number, text) pairs from a PDF. Raises HTTP 400 if unreadable or empty."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted PDF file: {exc}")

    page_count = len(reader.pages)
    if page_count == 0:
        raise HTTPException(status_code=400, detail="Uploaded PDF has 0 pages.")

    pages: List[Tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = _clean_text(raw_text)
        if cleaned:
            pages.append((idx, cleaned))

    if not pages:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in PDF (it may be scanned or image-only).",
        )

    return page_count, pages


def ingest_pdf(
    db: Session,
    filename: str,
    file_bytes: bytes,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> Document:
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    file_hash = compute_sha256(file_bytes)
    existing = db.query(Document).filter(Document.file_hash == file_hash).first()
    if existing is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Duplicate document: '{existing.filename}' already uploaded (id={existing.id}).",
        )

    page_count, pages = extract_pdf_pages(file_bytes)

    chunk_records: List[Tuple[int, int, str]] = []
    chunk_index = 0
    for page_num, page_text in pages:
        for piece in chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            chunk_records.append((chunk_index, page_num, piece))
            chunk_index += 1
            if len(chunk_records) > MAX_INGEST_CHUNKS:
                raise HTTPException(
                    status_code=413,
                    detail=f"PDF too large for free tier (exceeds {MAX_INGEST_CHUNKS} chunks). Try a shorter PDF.",
                )

    del pages
    gc.collect()

    if not chunk_records:
        raise HTTPException(status_code=400, detail="No text chunks could be generated from PDF.")

    doc = Document(
        filename=filename,
        file_hash=file_hash,
        page_count=page_count,
        chunk_count=len(chunk_records),
    )
    db.add(doc)
    db.flush()

    for start in range(0, len(chunk_records), EMBED_BATCH_SIZE):
        batch = chunk_records[start : start + EMBED_BATCH_SIZE]
        texts = [item[2] for item in batch]
        embeddings = embed_texts(texts)

        for (c_idx, p_num, content), emb in zip(batch, embeddings):
            db.add(
                DocumentChunk(
                    document_id=doc.id,
                    chunk_index=c_idx,
                    page_number=p_num,
                    content=content,
                    embedding=emb,
                )
            )
        db.flush()
        del texts, embeddings, batch
        gc.collect()

    del chunk_records
    gc.collect()

    db.commit()
    db.refresh(doc)
    return doc
