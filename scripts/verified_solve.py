r"""Ask with verified tool execution.

Examples:
    python scripts/verified_solve.py --mode math "A bakery packs 12 muffins per box. How many in 4 boxes?"
    python scripts/verified_solve.py --mode code "What does this Python print? ... \`\`\`python ...\`\`\`"
"""
from __future__ import annotations

import argparse
import json
import sys

from llm_gateway.agents.verified import VerifiedToolSolver


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("problem", nargs="*")
    parser.add_argument("--mode", choices=["auto", "math", "code"], default="auto")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    problem = " ".join(args.problem).strip() or input("Problem: ").strip()
    result = VerifiedToolSolver().solve(problem, args.mode)
    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print("=== VERIFIED ANSWER ===")
        print(result.answer if result.verified else "(not verified)")
        print("=== VERIFICATION ===")
        print(f"verified={result.verified} mode={result.mode} attempts={result.attempts} latency={result.latency_ms:.0f}ms")
        if result.code:
            print("tool code:\n" + result.code)
        if result.error:
            print("error: " + result.error)
    return 0 if result.verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
