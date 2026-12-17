"""Build fixed stratified agent-evaluation subsets from the existing deterministic suite.

20 examples per split: 4 from each category, selected at indices 0, 5, 10, 15 within
each category. The full original test.jsonl remains unchanged; agent prompts are generic.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "datasets"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    manifest = {"selection": "per category, indices 0,5,10,15 of original split order", "sets": {}}
    for split in ["dev", "test"]:
        items = load(DATA / f"{split}.jsonl")
        by_category: dict[str, list[dict]] = {}
        for item in items:
            by_category.setdefault(item["category"], []).append(item)
        selected = []
        for category in sorted(by_category):
            selected.extend(by_category[category][i] for i in [0, 5, 10, 15])
        out = DATA / f"agent_{split}_20.jsonl"
        out.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in selected), encoding="utf-8", newline="\n")
        manifest["sets"][split] = {"count": len(selected), "categories": {c: sum(1 for x in selected if x["category"] == c) for c in sorted(by_category)}, "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
        print(split, len(selected), manifest["sets"][split]["categories"])
    (DATA / "agent_eval_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
