import logging
import os
from typing import Dict, List, Tuple

import httpx

logger = logging.getLogger("researchpilot.rag")

SYSTEM_PROMPT = (
    "You are ResearchPilot AI, a strict research assistant. "
    "Answer the user's question ONLY using the provided context passages. "
    "Include inline citations in the exact format [filename, p. X] for every claim. "
    "If the provided context does not contain enough information to answer the question, "
    "explicitly refuse by saying: 'I cannot answer this based on the provided documents.'"
)


def _build_citations(retrieved_chunks: List[Dict]) -> List[Dict]:
    return [
        {
            "filename": c["filename"],
            "page_number": c["page_number"],
            "chunk_index": c["chunk_index"],
            "score": c["score"],
        }
        for c in retrieved_chunks
    ]


def _extractive_fallback(retrieved_chunks: List[Dict]) -> str:
    lines = ["Based on the retrieved passages (extractive mode — no LLM API key configured):"]
    for chunk in retrieved_chunks[:3]:
        snippet = chunk["content"].strip().replace("\n", " ")
        if len(snippet) > 320:
            snippet = snippet[:317].rsplit(" ", 1)[0] + "..."
        lines.append(f"- {snippet} [{chunk['filename']}, p. {chunk['page_number']}]")
    return "\n".join(lines)


def generate_answer(question: str, retrieved_chunks: List[Dict]) -> Tuple[str, List[Dict]]:
    if not retrieved_chunks:
        return (
            "I could not find any relevant information in the uploaded documents to answer this question.",
            [],
        )

    citations = _build_citations(retrieved_chunks)
    context_blocks = [
        f"[{c['filename']}, p. {c['page_number']}]\n{c['content']}"
        for c in retrieved_chunks
    ]
    user_prompt = (
        "Context passages:\n\n"
        + "\n\n---\n\n".join(context_blocks)
        + f"\n\nQuestion: {question}\nAnswer:"
    )

    openai_key = os.getenv("OPENAI_API_KEY")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    if openai_key:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {openai_key}", "Content-Type": "application/json"}
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    elif openrouter_key:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {"Authorization": f"Bearer {openrouter_key}", "Content-Type": "application/json"}
        model = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    else:
        return _extractive_fallback(retrieved_chunks), citations

    try:
        resp = httpx.post(
            url,
            headers=headers,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        data = resp.json()
        answer = data["choices"][0]["message"]["content"].strip()
        return answer, citations
    except Exception as exc:
        logger.warning("LLM API call failed (%s). Falling back to extractive answer.", exc)
        return _extractive_fallback(retrieved_chunks), citations
