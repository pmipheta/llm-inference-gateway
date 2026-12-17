"""Evaluate local RAG demo questions: retrieval hit@3, keyword accuracy, citation presence."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from llm_gateway.agents.client import GatewayModelClient
from llm_gateway.agents.rag import RagService

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalized(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval/datasets/rag_demo_questions.jsonl")
    parser.add_argument("--output", default="reports/rag/demo_results.jsonl")
    parser.add_argument("--summary", default="reports/rag/demo_summary.json")
    args = parser.parse_args()
    questions = load(ROOT / args.dataset)
    client = GatewayModelClient()
    rag = RagService(client=client, top_k=3)
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("", encoding="utf-8")
    records = []
    for index, item in enumerate(questions, start=1):
        question = item["question"]
        sources = rag.knowledge_base.search_documents(question, 3)
        source_ids = [source["doc_id"] for source in sources]
        baseline_reply = client.complete([{"role": "user", "content": question + " Answer briefly."}], "strong", max_tokens=128)
        rag_answer = rag.answer(question)
        expected = normalized(item["expected_keyword"])
        baseline_correct = expected in normalized(baseline_reply.text)
        rag_correct = expected in normalized(rag_answer.answer)
        cited_expected = "[" + item["expected_doc_id"] + "]" in rag_answer.answer
        record = {
            "id": item["id"], "question": question, "expected_keyword": item["expected_keyword"],
            "expected_doc_id": item["expected_doc_id"], "retrieval_hit_at_3": item["expected_doc_id"] in source_ids,
            "top_source": source_ids[0] if source_ids else None, "sources": rag_answer.sources,
            "baseline_answer": baseline_reply.text, "baseline_correct_keyword": baseline_correct,
            "rag_answer": rag_answer.answer, "rag_correct_keyword": rag_correct,
            "expected_citation_present": cited_expected,
            "rag_prompt_tokens": rag_answer.prompt_tokens, "rag_completion_tokens": rag_answer.completion_tokens,
            "rag_latency_ms": round(rag_answer.latency_ms, 1),
        }
        records.append(record)
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[rag] {index}/{len(questions)} {item['id']} hit3={record['retrieval_hit_at_3']} baseline={baseline_correct} rag={rag_correct} cited={cited_expected}", flush=True)
    n = len(records)
    summary = {
        "n": n, "retrieval_hit_at_3": sum(r["retrieval_hit_at_3"] for r in records),
        "baseline_keyword_correct": sum(r["baseline_correct_keyword"] for r in records),
        "rag_keyword_correct": sum(r["rag_correct_keyword"] for r in records),
        "expected_citation_present": sum(r["expected_citation_present"] for r in records),
        "avg_rag_prompt_tokens": sum(r["rag_prompt_tokens"] for r in records) / n,
        "avg_rag_completion_tokens": sum(r["rag_completion_tokens"] for r in records) / n,
        "note": "Small curated demo set over the local corpus; not a general RAG benchmark and not used for tuning.",
    }
    (ROOT / args.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
