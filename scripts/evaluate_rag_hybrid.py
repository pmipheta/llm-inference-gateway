"""Evaluate Gateway BM25 vs dense vs hybrid retrieval on synthetic docs."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_gateway.agents.hybrid_rag import HybridRetriever  # noqa: E402
from llm_gateway.agents.knowledge import KnowledgeBase  # noqa: E402


def main() -> int:
    docs_dir = ROOT / "eval" / "datasets" / "rag_docs"
    questions = [json.loads(line) for line in (ROOT / "eval" / "datasets" / "rag_questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    docs = [{"id": p.stem, "title": p.stem.replace("_", " ").title(), "url": p.as_uri(), "text": p.read_text(encoding="utf-8")} for p in sorted(docs_dir.glob("*.md"))]
    kb = KnowledgeBase(docs)
    retriever = HybridRetriever(kb)
    retriever.search("warmup question about revenue", 5, mode="hybrid")
    results = {}
    for mode in ("bm25", "dense", "hybrid"):
        details = []
        for item in questions:
            started = time.perf_counter()
            hits = retriever.search(item["question"], 5, mode=mode)
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            ids = [hit["doc_id"] for hit in hits]
            expected = item["expected_doc_id"]
            if expected:
                rank = ids.index(expected) + 1 if expected in ids else None
                details.append({"id": item["id"], "hit5": rank is not None, "rr": 1.0 / rank if rank else 0.0, "rank": rank, "latency_ms": elapsed})
            else:
                details.append({"id": item["id"], "latency_ms": elapsed})
        answerable = [d for d in details if "hit5" in d]
        results[mode] = {"n_answerable": len(answerable), "recall@5": round(sum(d["hit5"] for d in answerable) / len(answerable), 4),
                         "mrr": round(sum(d["rr"] for d in answerable) / len(answerable), 4),
                         "top1_accuracy": round(sum(1 for d in answerable if d["rank"] == 1) / len(answerable), 4),
                         "median_latency_ms": round(statistics.median(d["latency_ms"] for d in details), 2)}
    bm, hy = results["bm25"], results["hybrid"]
    delta_recall, delta_mrr = round(hy["recall@5"] - bm["recall@5"], 4), round(hy["mrr"] - bm["mrr"], 4)
    gates = {
        "recall_not_below_bm25": hy["recall@5"] >= bm["recall@5"],
        "recall_or_mrr_improves": (hy["recall@5"] >= bm["recall@5"] and (delta_recall >= 0.03 or delta_mrr >= 0.05)) or (delta_recall >= 0.05 and hy["mrr"] >= bm["mrr"]),
        "median_latency_le_500ms": hy["median_latency_ms"] <= 500,
    }
    report = {"corpus": "eval/datasets/rag_docs", "documents": len(docs), "questions": len(questions),
              "embedding_model": getattr(retriever.embedder, "model_name", "unknown"), "results": results,
              "delta_hybrid_minus_bm25": {"recall@5": delta_recall, "mrr": delta_mrr}, "gates": gates,
              "promotion_gate_passed": all(gates.values()), "default_retriever": "hybrid" if all(gates.values()) else "bm25"}
    import os
    out = Path(os.getenv("GATEWAY_RAG_REPORT", str(ROOT / "reports" / "rag_hybrid_retrieval.json")))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["promotion_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
