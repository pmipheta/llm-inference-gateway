"""Export SQLite agent outcomes for future offline router retraining.

Usage:
    python scripts/export_agent_feedback.py --db artifacts/agent_runs.sqlite3 --output artifacts/agent_feedback.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm_gateway.agents.feedback import export_feedback
from llm_gateway.agents.store import AgentStore


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="artifacts/agent_runs.sqlite3")
    parser.add_argument("--output", default="artifacts/agent_feedback.jsonl")
    args = parser.parse_args()
    report = export_feedback(AgentStore(Path(args.db)), Path(args.output))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
