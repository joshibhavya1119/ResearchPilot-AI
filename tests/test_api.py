import io
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def _make_minimal_pdf(text: str) -> bytes:
    """Create a minimal valid single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET"
    objects = [
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n{stream}\nendstream\nendobj\n",
        "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = []
    for obj in objects:
        offsets.append(buf.tell())
        buf.write(obj.encode("latin-1"))
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return buf.getvalue()


def test_health():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["service"] == "ResearchPilot AI"


def test_invalid_file_upload():
    res = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert res.status_code == 400


def test_upload_duplicate_search_ask_and_delete():
    pdf_bytes = _make_minimal_pdf("Hybrid retrieval combines BM25 keyword search with vector similarity using RRF.")

    # Upload
    res = client.post(
        "/api/documents/upload",
        files={"file": ("test_paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert res.status_code == 200, res.text
    doc = res.json()
    doc_id = doc["id"]
    assert doc["filename"] == "test_paper.pdf"
    assert doc["chunk_count"] >= 1

    # Duplicate upload -> 409
    dup_res = client.post(
        "/api/documents/upload",
        files={"file": ("test_paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_res.status_code == 409

    # Search in hybrid, bm25, and vector modes
    for mode in ("hybrid", "bm25", "vector"):
        search_res = client.post(
            "/api/search",
            json={"query": "BM25 vector similarity RRF", "mode": mode, "top_k": 3},
        )
        assert search_res.status_code == 200
        results = search_res.json()["results"]
        assert len(results) >= 1
        assert results[0]["filename"] == "test_paper.pdf"

    # Ask
    ask_res = client.post(
        "/api/ask",
        json={"question": "How does hybrid retrieval work?", "mode": "hybrid", "top_k": 3},
    )
    assert ask_res.status_code == 200
    ask_data = ask_res.json()
    assert "answer" in ask_data
    assert len(ask_data["citations"]) >= 1

    # Delete
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
