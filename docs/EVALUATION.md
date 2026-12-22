# Evaluation Guide (Hit@K, MRR, and Latency)

## Metrics
- **Hit@K**: Fraction of queries where at least one ground-truth `(filename, page_number)` appears in the top-`K` retrieved chunks.
- **MRR (Mean Reciprocal Rank)**: Average of `1 / rank` of the first relevant chunk across all evaluation queries.
- **Latency (ms)**: End-to-end retrieval + generation time reported by `/api/search` and `/api/ask`.

## Quick Evaluation Script
Run this against a running backend (`uvicorn backend.main:app --reload`):

```python
import httpx

API = "http://127.0.0.1:8000"
EVAL_SET = [
    {"query": "What is Reciprocal Rank Fusion?", "expected_page": 1},
]

for mode in ("bm25", "vector", "hybrid"):
    hits, rr_sum, latencies = 0, 0.0, []
    for item in EVAL_SET:
        res = httpx.post(f"{API}/api/search", json={"query": item["query"], "mode": mode, "top_k": 5}).json()
        latencies.append(res["latency_ms"])
        pages = [r["page_number"] for r in res["results"]]
        if item["expected_page"] in pages:
            hits += 1
            rr_sum += 1.0 / (pages.index(item["expected_page"]) + 1)
    n = len(EVAL_SET)
    print(f"mode={mode:6s} | Hit@5={hits/n:.2f} | MRR={rr_sum/n:.2f} | avg_latency={sum(latencies)/n:.1f}ms")
```
