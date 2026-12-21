"""Live evaluation of Gateway RagService with JSON evidence quotes."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from llm_gateway.agents.client import GatewayModelClient
from llm_gateway.agents.knowledge import KnowledgeBase
from llm_gateway.agents.rag import RagService, audit_citations

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    docs_dir = ROOT / "eval" / "datasets" / "rag_docs"
    questions = [
        json.loads(line)
        for line in (ROOT / "eval" / "datasets" / "rag_questions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    docs = [
        {
            "id": p.stem,
            "title": p.stem.replace("_", " ").title(),
            "url": p.as_uri(),
            "text": p.read_text(encoding="utf-8"),
        }
        for p in sorted(docs_dir.glob("*.md"))
    ]
    kb = KnowledgeBase(docs)
    service = RagService(client=GatewayModelClient(), knowledge_base=kb, top_k=5, retrieval_mode="hybrid")
    rows = []
    for index, item in enumerate(questions, start=1):
        try:
            result = service.answer(item["question"])
            audit = audit_citations(result.answer, result.sources)
            invalid = len(audit["invalid_ids"])
            expected = item["expected_doc_id"]
            expected_cited = bool(
                expected and result.answered and any(source["id"] == expected for source in result.sources)
            )
            refusal = not result.answered
            row = {
                "id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "expected_doc_id": expected,
                "answered": result.answered,
                "expected_cited": expected_cited,
                "invalid_citation_count": invalid,
                "refusal": refusal,
                "answer": result.answer,
                "sources": result.sources,
                "attempts": result.attempts,
                "retrieval_mode": result.retrieval_mode,
                "latency_ms": result.latency_ms,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            row = {
                "id": item["id"],
                "question": item["question"],
                "answerable": item["answerable"],
                "expected_doc_id": item["expected_doc_id"],
                "answered": False,
                "expected_cited": False,
                "invalid_citation_count": 0,
                "refusal": False,
                "answer": None,
                "sources": [],
                "attempts": 0,
                "retrieval_mode": None,
                "latency_ms": 0.0,
                "error": str(exc),
            }
        rows.append(row)
        print(
            f"[gateway-rag] {index}/{len(questions)} {item['id']} answered={row['answered']} expected={row['expected_cited']} invalid={row['invalid_citation_count']} error={row['error']}",
            flush=True,
        )
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    support = sum(r["expected_cited"] for r in answerable) / len(answerable)
    invalid_total = sum(r["invalid_citation_count"] for r in rows)
    refusal_rate = sum(r["refusal"] or bool(r["error"]) for r in unanswerable) / len(unanswerable)
    latencies = [r["latency_ms"] for r in rows if r["latency_ms"]]
    gates = {
        "expected_citation_support>=0.95": support >= 0.95,
        "invalid_citations==0": invalid_total == 0,
        "unanswerable_refusal>=0.90": refusal_rate >= 0.90,
    }
    summary = {
        "n": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "answered": sum(r["answered"] for r in rows),
        "expected_citation_support": round(support, 4),
        "invalid_citation_count": invalid_total,
        "unanswerable_refusal_rate": round(refusal_rate, 4),
        "errors": sum(bool(r["error"]) for r in rows),
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0,
        "gates": gates,
        "passed": all(gates.values()),
        "model": "auto/strong",
        "retrieval_mode": "hybrid",
        "evidence_protocol": "answer+citations+verbatim quotes JSON",
    }
    report = {**summary, "details": rows}
    out = ROOT / "reports" / "rag_live_answer_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
