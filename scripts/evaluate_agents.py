"""Evaluate the planner -> workers -> reviewer agent team on a frozen agent set.

Each final_answer is graded with the existing deterministic grader for that item.
Memory is disabled by default to avoid leakage between evaluation examples. Logs go to
a separate SQLite database from real user runs.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from llm_gateway.agents.client import GatewayModelClient
from llm_gateway.agents.orchestrator import AgentOrchestrator
from llm_gateway.agents.store import AgentStore
from llm_gateway.evaluation.graders import grade_response

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--db", default="artifacts/agent_eval.sqlite3")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gateway", default="http://127.0.0.1:8000")
    parser.add_argument("--memory", action="store_true", help="Enable memory retrieval/write during evaluation (off by default).")
    args = parser.parse_args()
    dataset_path = ROOT / args.dataset
    items = load_jsonl(dataset_path)
    if args.limit:
        items = items[: args.limit]
    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("", encoding="utf-8")
    orchestrator = AgentOrchestrator(client=GatewayModelClient(base_url=args.gateway), store=AgentStore(ROOT / args.db))
    records = []
    started = time.perf_counter()
    for index, item in enumerate(items, start=1):
        prompt = item["messages"][0]["content"]
        run = orchestrator.run(
            prompt, task_id=item["id"], task_type=item["category"], memory_enabled=args.memory,
            metadata={"agent_eval": True, "dataset": args.dataset, "split": item.get("split")},
        )
        grade = grade_response(item, run.final_answer) if run.final_answer else None
        record = {
            "id": item["id"], "split": item.get("split"), "category": item["category"], "difficulty": item.get("difficulty"),
            "grader": item.get("grader"), "run_id": run.run_id, "status": run.status, "approved": run.approved,
            "review_score": run.score, "correct": bool(grade.correct) if grade else False,
            "grade_detail": grade.detail if grade else "no_final_answer", "format_ok": bool(grade.format_ok) if grade else False,
            "attempts": run.attempts, "latency_ms": round(run.latency_ms, 1), "prompt_tokens": run.prompt_tokens,
            "completion_tokens": run.completion_tokens, "final_answer": run.final_answer, "error": run.error,
            "plan_tiers": [step.tier for step in run.plan.steps] if run.plan else [],
            "worker_statuses": [result.status for result in run.worker_results],
            "tiers_used": sorted({t["tier"] for t in run.trace if t.get("tier")}),
            "memory_used": run.memory_used,
        }
        records.append(record)
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[agent_eval] {index}/{len(items)} {item['id']} correct={record['correct']} approved={run.approved} score={run.score:.2f} attempts={run.attempts} latency={run.latency_ms:.0f}ms", flush=True)
    correct = sum(1 for r in records if r["correct"])
    summary = {
        "dataset": args.dataset, "n": len(records), "correct": correct, "accuracy": correct / len(records) if records else 0.0,
        "approved_rate": sum(1 for r in records if r["approved"]) / len(records) if records else 0.0,
        "avg_latency_ms": statistics.mean(r["latency_ms"] for r in records) if records else 0.0,
        "avg_prompt_tokens": statistics.mean(r["prompt_tokens"] for r in records) if records else 0.0,
        "avg_completion_tokens": statistics.mean(r["completion_tokens"] for r in records) if records else 0.0,
        "total_wall_s": time.perf_counter() - started, "memory_enabled": args.memory,
        "per_category": {c: {"n": sum(1 for r in records if r["category"] == c), "accuracy": sum(1 for r in records if r["category"] == c and r["correct"]) / max(1, sum(1 for r in records if r["category"] == c))} for c in sorted({r["category"] for r in records})},
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    summary_path = ROOT / args.summary
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
