"""Combine the earlier 250 dev outcomes with the new 1,000 outcomes in dataset order."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval" / "datasets" / "router_train_1250.jsonl"
OLD = ROOT / "reports" / "router_v2" / "results"
NEW = ROOT / "reports" / "router_v3" / "results"


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    items = load(DATA)
    ids = [item["id"] for item in items]
    for tier in ["small", "medium", "strong"]:
        old = {record["id"]: record for record in load(OLD / f"train250_{tier}.jsonl")}
        new = {record["id"]: record for record in load(NEW / f"train1000_{tier}.jsonl")}
        merged = []
        for item_id in ids:
            record = old.get(item_id) or new.get(item_id)
            if record is None:
                raise SystemExit(f"missing outcome {tier} {item_id}")
            merged.append(record)
        if len(merged) != 1250:
            raise SystemExit("expected 1250 records")
        out = NEW / f"train1250_{tier}.jsonl"
        out.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in merged), encoding="utf-8", newline="\n")
        print(tier, len(merged), out)


if __name__ == "__main__":
    main()
