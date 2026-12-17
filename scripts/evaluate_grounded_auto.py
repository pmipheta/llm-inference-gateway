"""Evaluate Grounded Auto on the frozen realistic benchmark."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from llm_gateway.agents.grounded_auto import GroundedAutoService
from llm_gateway.evaluation.code_grader import grade_code_tests
from llm_gateway.evaluation.graders import grade_response

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval/datasets/real_bench_200.jsonl")
    parser.add_argument("--output", default="reports/grounded_auto/results/real_bench.jsonl")
    parser.add_argument("--summary", default="reports/grounded_auto/summaries/real_bench.json")
    args = parser.parse_args()
    items = load(ROOT / args.dataset)
    service = GroundedAutoService()
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("", encoding="utf-8")
    records = []
    for index, item in enumerate(items, start=1):
        result = service.answer(item["messages"][0]["content"], max_tokens=item["max_tokens"])
        if item["grader"] == "code_tests":
            grade = grade_code_tests(result.answer, item["messages"][0]["content"].split("with no explanation.\n\n", 1)[-1], item["test_code"], item["entry_point"]) if result.answer else None
        else:
            grade = grade_response(item, result.answer) if result.answer else None
        record = {"id": item["id"], "category": item["category"], "correct": bool(grade.correct) if grade else False,
                  "grade_detail": grade.detail if grade else "no_answer", "task_family": result.task_family,
                  "route": result.route, "verified": result.verified, "confidence": result.confidence,
                  "answer": result.answer, "citations": result.citations or [], "prompt_tokens": result.prompt_tokens,
                  "completion_tokens": result.completion_tokens, "latency_ms": round(result.latency_ms, 1)}
        records.append(record)
        with out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[grounded] {index}/{len(items)} {item['id']} route={result.route} correct={record['correct']} verified={result.verified}", flush=True)
    n = len(records)
    summary = {"n": n, "correct": sum(r["correct"] for r in records), "accuracy": sum(r["correct"] for r in records) / n,
               "route_counts": {route: sum(1 for r in records if r["route"] == route) for route in sorted({r["route"] for r in records})},
               "per_category": {c: {"n": sum(1 for r in records if r["category"] == c), "correct": sum(1 for r in records if r["category"] == c and r["correct"])} for c in sorted({r["category"] for r in records})},
               "avg_latency_ms": statistics.mean(r["latency_ms"] for r in records),
               "avg_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in records),
               "avg_completion_tokens": statistics.mean(r["completion_tokens"] for r in records)}
    path = ROOT / args.summary
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
