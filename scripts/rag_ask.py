"""Answer a knowledge question using the local RAG knowledge base with citations."""
from __future__ import annotations

import argparse
import json
import sys

from llm_gateway.agents.rag import RagService


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="*")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    question = " ".join(args.question).strip() or input("Question: ").strip()
    result = RagService(top_k=args.top_k).answer(question)
    if args.json:
        print(json.dumps(result.as_dict(), indent=2))
    else:
        print("=== RAG ANSWER ===")
        print(result.answer)
        print("=== SOURCES ===")
        for source in result.sources:
            print(f"[{source['id']}] {source['title']} ({source['score']}) {source['url']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
