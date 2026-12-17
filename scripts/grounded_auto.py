"""Grounded Auto CLI: task-family routing with verified tools and RAG fallback."""
from __future__ import annotations

import argparse
import json
import sys

from llm_gateway.agents.grounded_auto import GroundedAutoService


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    question = " ".join(args.question).strip() or input("Question: ").strip()
    result = GroundedAutoService().answer(question, max_tokens=args.max_tokens)
    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print("=== ANSWER ===")
        print(result.answer)
        print("=== ROUTE ===")
        print(f"task_family={result.task_family} route={result.route} verified={result.verified} confidence={result.confidence:.3f} latency={result.latency_ms:.0f}ms")
        if result.code:
            print("verified tool code:\n" + result.code)
        if result.citations:
            print("citations:")
            for source in result.citations:
                print(f"  [{source['id']}] {source['title']} {source['url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
