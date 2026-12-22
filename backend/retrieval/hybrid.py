import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session, joinedload

from backend.models import DocumentChunk
from backend.services.embeddings import embed_query


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def bm25_search(
    chunks: List[DocumentChunk],
    query: str,
    top_k: int,
) -> List[Tuple[DocumentChunk, float]]:
    if not chunks:
        return []
    tokenized_corpus = [_tokenize(c.content) for c in chunks]
    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(zip(chunks, scores), key=lambda x: float(x[1]), reverse=True)
    if len(chunks) == 1:
        return [(chunk, float(score)) for chunk, score in ranked[:top_k]]
    return [(chunk, float(score)) for chunk, score in ranked[:top_k] if score > 0]


def vector_search(
    chunks: List[DocumentChunk],
    query: str,
    top_k: int,
) -> List[Tuple[DocumentChunk, float]]:
    valid_chunks = [c for c in chunks if c.embedding]
    if not valid_chunks:
        return []

    q_vec = np.asarray(embed_query(query), dtype=float)
    q_norm = np.linalg.norm(q_vec)
    if q_norm == 0:
        return []

    scored: List[Tuple[DocumentChunk, float]] = []
    for chunk in valid_chunks:
        c_vec = np.asarray(chunk.embedding, dtype=float)
        c_norm = np.linalg.norm(c_vec)
        if c_norm == 0 or c_vec.shape != q_vec.shape:
            continue
        sim = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
        scored.append((chunk, sim))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def reciprocal_rank_fusion(
    ranked_lists: List[List[Tuple[DocumentChunk, float]]],
    k: int = 60,
    top_k: int = 5,
) -> List[Tuple[DocumentChunk, float]]:
    rrf_scores: Dict[int, float] = {}
    chunk_map: Dict[int, DocumentChunk] = {}

    for ranked in ranked_lists:
        for rank, (chunk, _) in enumerate(ranked, start=1):
            chunk_map[chunk.id] = chunk
            rrf_scores[chunk.id] = rrf_scores.get(chunk.id, 0.0) + 1.0 / (k + rank)

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [(chunk_map[cid], score) for cid, score in fused[:top_k]]


def retrieve_chunks(
    db: Session,
    query: str,
    mode: str = "hybrid",
    top_k: int = 5,
    document_ids: Optional[List[int]] = None,
) -> List[Dict]:
    q = db.query(DocumentChunk).options(joinedload(DocumentChunk.document))
    if document_ids:
        q = q.filter(DocumentChunk.document_id.in_(document_ids))
    chunks = q.all()

    if not chunks:
        return []

    normalized_mode = mode.lower().strip()
    if normalized_mode == "bm25":
        results = bm25_search(chunks, query, top_k=top_k)
    elif normalized_mode == "vector":
        results = vector_search(chunks, query, top_k=top_k)
    elif normalized_mode == "hybrid":
        candidate_k = max(top_k * 3, 15)
        bm25_res = bm25_search(chunks, query, top_k=candidate_k)
        vec_res = vector_search(chunks, query, top_k=candidate_k)
        results = reciprocal_rank_fusion([bm25_res, vec_res], k=60, top_k=top_k)
    else:
        raise ValueError(f"Unsupported retrieval mode: '{mode}'. Use 'hybrid', 'bm25', or 'vector'.")

    return [
        {
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "filename": chunk.document.filename if chunk.document else "unknown",
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "content": chunk.content,
            "score": round(float(score), 6),
        }
        for chunk, score in results
    ]
