"""Run the quality-first agent team from the terminal."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .client import GatewayModelClient
from .orchestrator import AgentOrchestrator
from .store import AgentStore


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="Run planner -> workers -> reviewer through the local gateway.")
    parser.add_argument("task", nargs="*", help="Task to solve. Omit to read one line from stdin.")
    parser.add_argument("--task-type", default="general")
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--db", default="artifacts/agent_runs.sqlite3")
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--json", action="store_true", help="Print the complete structured AgentRun.")
    parser.add_argument("--gateway", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    task = " ".join(args.task).strip()
    if not task:
        task = input("Task: ").strip()
    if not task:
        print("No task supplied.")
        return 1
    orchestrator = AgentOrchestrator(
        client=GatewayModelClient(base_url=args.gateway), store=AgentStore(Path(args.db))
    )
    run = orchestrator.run(
        task, task_id=args.task_id, task_type=args.task_type, memory_enabled=not args.no_memory
    )
    if args.json:
        print(run.model_dump_json(indent=2))
    else:
        print("\n=== FINAL ANSWER ===")
        print(run.final_answer)
        print("\n=== AGENT RUN ===")
        print(
            f"status={run.status} approved={run.approved} score={run.score:.2f} attempts={run.attempts} "
            f"latency={run.latency_ms:.0f}ms prompt_tokens={run.prompt_tokens} completion_tokens={run.completion_tokens}"
        )
        print(f"run_id={run.run_id}  database={args.db}")
        if run.plan:
            print("plan steps: " + "; ".join(f"{step.id}:{step.tier}:{step.objective[:80]}" for step in run.plan.steps))
        if run.review and run.review.feedback:
            print("reviewer feedback: " + run.review.feedback[:1000])
        if run.error:
            print("error: " + run.error)
    return 0 if run.status == "approved" else 1


if __name__ == "__main__":
    raise SystemExit(main())
