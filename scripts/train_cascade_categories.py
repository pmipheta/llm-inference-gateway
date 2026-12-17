"""Calibrate per-category confidence cascades on realistic dev data (quality objective)."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIERS = ["small", "medium", "strong"]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", default="reports/cascade/calibration_logprobs_realdev.jsonl")
    parser.add_argument("--outcomes-dir", default="reports/real_dev/results")
    parser.add_argument("--prefix", default="realdev500")
    parser.add_argument("--dataset", default="eval/datasets/real_dev_500.jsonl")
    parser.add_argument("--output", default="reports/cascade/thresholds_realdev_per_category.json")
    args = parser.parse_args()
    items = load(ROOT / args.dataset)
    calibration = load(ROOT / args.calibration)
    by_id = {r["id"]: r for r in calibration}
    outcomes = {}
    for tier in TIERS:
        records = {r["id"]: r for r in load(ROOT / args.outcomes_dir / f"{args.prefix}_{tier}.jsonl")}
        outcomes[tier] = {
            "correct": {i: bool(records[i]["correct"]) for i in records},
            "latency": {i: float(records[i]["gateway"]["backend_latency_ms"]) for i in records},
        }
    categories = sorted({item["category"] for item in items})
    by_category = {}
    for category in categories:
        ids = [item["id"] for item in items if item["category"] == category]
        best = None
        for metric in ["mean_logprob", "min_logprob"]:
            small_values = [float(by_id[i][metric]) for i in ids]
            medium_values = [float(by_id[i][metric]) for i in ids]
            def grid(values):
                ordered = sorted(values)
                qs = [0.02 + 0.02 * k for k in range(49)]
                return sorted({ordered[min(len(ordered) - 1, int(q * len(ordered)))] for q in qs} | {max(ordered) + 1e-6})
            candidates = []
            for t_small in grid(small_values):
                for t_medium in grid(medium_values):
                    chosen = []
                    for i in ids:
                        if float(by_id[i][metric]) >= t_small:
                            chosen.append("small")
                        elif float(by_id[i][metric]) >= t_medium:
                            chosen.append("medium")
                        else:
                            chosen.append("strong")
                    accuracy = sum(outcomes[tier]["correct"][i] for i, tier in zip(ids, chosen, strict=True)) / len(ids)
                    latency = statistics.mean(outcomes[tier]["latency"][i] for i, tier in zip(ids, chosen, strict=True))
                    candidates.append({"t_small": t_small, "t_medium": t_medium, "dev_accuracy": accuracy, "dev_avg_backend_latency_ms": latency,
                                       "tier_counts": {tier: chosen.count(tier) for tier in TIERS}})
            metric_best = max(candidates, key=lambda c: (c["dev_accuracy"], -c["dev_avg_backend_latency_ms"]))
            metric_best["metric"] = metric
            if best is None or (metric_best["dev_accuracy"], -metric_best["dev_avg_backend_latency_ms"]) > (best["dev_accuracy"], -best["dev_avg_backend_latency_ms"]):
                best = metric_best
        by_category[category] = best
        print(category, best)
    result = {"dev_n": len(items), "objective": "quality per category", "by_category": by_category}
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
