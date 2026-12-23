import logging
import os
from typing import List

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

logger = logging.getLogger("researchpilot.embeddings")

_MODEL = None
_MODEL_FAILED = False
_FALLBACK_VECTORIZER = HashingVectorizer(
    n_features=384,
    alternate_sign=False,
    norm="l2",
)


def _use_local_st_model() -> bool:
    flag = os.getenv("ENABLE_LOCAL_EMBEDDINGS", "0").strip().lower()
    return flag in {"1", "true", "yes", "on"}


def _get_st_model():
    global _MODEL, _MODEL_FAILED
    if not _use_local_st_model():
        return None
    if _MODEL is not None:
        return _MODEL
    if _MODEL_FAILED:
        return None
    try:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("Loaded SentenceTransformer model 'all-MiniLM-L6-v2'.")
        return _MODEL
    except Exception as exc:
        _MODEL_FAILED = True
        logger.warning(
            "Could not load SentenceTransformer ('all-MiniLM-L6-v2'): %s. "
            "Falling back to lightweight HashingVectorizer (384-dim L2-normalized).",
            exc,
        )
        return None


def get_embedding_backend() -> str:
    return (
        "sentence-transformers/all-MiniLM-L6-v2"
        if _get_st_model() is not None
        else "sklearn-hashing-tfidf-fallback"
    )


def embed_texts(texts: List[str]) -> List[List[float]]:
    if not texts:
        return []
    model = _get_st_model()
    if model is not None:
        vectors = model.encode(texts, normalize_embeddings=True, batch_size=16)
        return [np.asarray(v, dtype=float).tolist() for v in vectors]

    matrix = _FALLBACK_VECTORIZER.transform(texts)
    return matrix.toarray().astype(float).tolist()


def embed_query(text: str) -> List[float]:
    return embed_texts([text])[0]
