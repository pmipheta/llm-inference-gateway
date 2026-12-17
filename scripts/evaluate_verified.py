"""Evaluate verified math or code-tracing workflows on deterministic tasks."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from llm_gateway.agents.verified import VerifiedToolSolver
from llm_gateway.evaluation.graders import grade_exact, grade_number

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["math", "code_trace"], required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()
    items = load(ROOT / args.dataset)
    if args.task == "math":
        items = [item for item in items if item["category"] == "math"]
    else:
        items = [item for item in items if item["category"] == "code"]
    solver = VerifiedToolSolver()
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("", encoding="utf-8")
    records = []
    for index, item in enumerate(items, start=1):
        prompt = item["messages"][0]["content"]
        if args.task == "math":
            result = solver.solve_math(prompt)
            grade = grade_number(result.answer, float(item["expected"])) if result.answer else None
        else:
            result = solver.solve_code_trace(prompt)
            grade = grade_exact(result.answer, str(item["expected"])) if result.answer else None
        record = {"id": item["id"], "correct": bool(grade.correct) if grade else False, "expected": item["expected"],
                  "answer": result.answer, "verified": result.verified, "attempts": result.attempts,
                  "latency_ms": round(result.latency_ms, 1), "prompt_tokens": result.prompt_tokens,
                  "completion_tokens": result.completion_tokens, "code": result.code, "error": result.error,
                  "grade_detail": grade.detail if grade else "no_answer"}
        records.append(record)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[verified:{args.task}] {index}/{len(items)} {item['id']} correct={record['correct']} verified={result.verified} attempts={result.attempts}", flush=True)
    n = len(records)
    summary = {
        "task": args.task, "dataset": args.dataset, "n": n, "correct": sum(r["correct"] for r in records),
        "accuracy": sum(r["correct"] for r in records) / n, "verified_rate": sum(r["verified"] for r in records) / n,
        "avg_latency_ms": statistics.mean(r["latency_ms"] for r in records),
        "avg_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in records),
        "avg_completion_tokens": statistics.mean(r["completion_tokens"] for r in records),
    }
    (ROOT / args.summary).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
