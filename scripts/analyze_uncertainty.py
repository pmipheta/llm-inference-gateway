"""Analyze token-confidence signals per task family on realistic dev data."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", default="reports/cascade/calibration_logprobs_realdev.jsonl")
    parser.add_argument("--outcomes-dir", default="reports/real_dev/results")
    parser.add_argument("--prefix", default="realdev500")
    parser.add_argument("--dataset", default="eval/datasets/real_dev_500.jsonl")
    parser.add_argument("--output", default="reports/cascade/uncertainty_analysis_realdev.json")
    args = parser.parse_args()
    items = load(ROOT / args.dataset)
    categories = {item["id"]: item["category"] for item in items}
    calibration = load(ROOT / args.calibration)
    outcomes = {}
    for tier in ["small", "medium"]:
        outcomes[tier] = {r["id"]: bool(r["correct"]) for r in load(ROOT / args.outcomes_dir / f"{args.prefix}_{tier}.jsonl")}
    table = {}
    for tier in ["small", "medium"]:
        by_category = defaultdict(list)
        for record in calibration:
            if record["tier"] != tier:
                continue
            by_category[categories[record["id"]]].append(record)
        for category, rows in sorted(by_category.items()):
            key = f"{category}:{tier}"
            entry = {"n": len(rows)}
            for metric in ["mean_logprob", "min_logprob"]:
                positive = [float(r[metric]) for r in rows if outcomes[tier][r["id"]]]
                negative = [float(r[metric]) for r in rows if not outcomes[tier][r["id"]]]
                entry[metric] = {
                    "auroc": auc(positive, negative),
                    "mean_correct": sum(positive) / len(positive) if positive else None,
                    "mean_wrong": sum(negative) / len(negative) if negative else None,
                }
            table[key] = entry
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"table": table}, indent=2) + "\n", encoding="utf-8")
    for key, entry in table.items():
        print(key, "n", entry["n"], "AUROC mean", round(entry["mean_logprob"]["auroc"], 3) if entry["mean_logprob"]["auroc"] is not None else None,
              "min", round(entry["min_logprob"]["auroc"], 3) if entry["min_logprob"]["auroc"] is not None else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
