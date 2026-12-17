"""Calibrate a confidence cascade on dev logprobs and dev correctness outcomes.

Policy: call small; accept if confidence >= t_small; else call medium; accept if
confidence >= t_medium; else fall back to strong. Thresholds are chosen only on dev.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIERS = ["small", "medium", "strong"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", default="reports/cascade/calibration_logprobs.jsonl")
    parser.add_argument("--outcomes-dir", default="reports/router_v2/results")
    parser.add_argument("--prefix", default="train250")
    parser.add_argument("--dataset", default="eval/datasets/router_train_250.jsonl")
    parser.add_argument("--metric", default="mean_logprob", choices=["mean_logprob", "min_logprob"])
    parser.add_argument("--objective", default="latency", choices=["latency", "quality"])
    parser.add_argument("--output", default="reports/cascade/thresholds.json")
    args = parser.parse_args()
    items = load_jsonl(ROOT / args.dataset)
    ids = [item["id"] for item in items]
    calibration = load_jsonl(ROOT / args.calibration)
    confidence = {"small": {}, "medium": {}}
    for record in calibration:
        confidence[record["tier"]][record["id"]] = float(record[args.metric])
    if any(i not in confidence["small"] or i not in confidence["medium"] for i in ids):
        raise SystemExit("calibration logprobs missing some dev ids")
    outcomes = {}
    for tier in TIERS:
        records = {r["id"]: r for r in load_jsonl(ROOT / args.outcomes_dir / f"{args.prefix}_{tier}.jsonl")}
        outcomes[tier] = {
            "correct": {i: bool(records[i]["correct"]) for i in ids},
            "latency": {i: float(records[i]["gateway"]["backend_latency_ms"]) for i in ids},
        }
    baselines = {}
    for tier in TIERS:
        baselines[f"always_{tier}"] = {
            "accuracy": sum(outcomes[tier]["correct"][i] for i in ids) / len(ids),
            "avg_backend_latency_ms": statistics.mean(outcomes[tier]["latency"][i] for i in ids),
        }
    strong_acc = baselines["always_strong"]["accuracy"]

    def quantile_thresholds(values):
        ordered = sorted(values)
        qs = [0.02 + 0.02 * k for k in range(49)]
        out = sorted({ordered[min(len(ordered) - 1, int(q * len(ordered)))] for q in qs})
        out.append(max(ordered) + 1e-6)  # reject everything at this threshold
        return out

    thresholds_small = quantile_thresholds([confidence["small"][i] for i in ids])
    thresholds_medium = quantile_thresholds([confidence["medium"][i] for i in ids])
    candidates = []
    for t_small in thresholds_small:
        small_accept = [confidence["small"][i] >= t_small for i in ids]
        for t_medium in thresholds_medium:
            medium_accept = [confidence["medium"][i] >= t_medium for i in ids]
            chosen = ["small" if small_accept[k] else ("medium" if medium_accept[k] else "strong") for k in range(len(ids))]
            correct = sum(outcomes[tier]["correct"][i] for i, tier in zip(ids, chosen, strict=True)) / len(ids)
            latency = statistics.mean(outcomes[tier]["latency"][i] for i, tier in zip(ids, chosen, strict=True))
            counts = {tier: chosen.count(tier) for tier in TIERS}
            candidates.append({"t_small": t_small, "t_medium": t_medium, "accuracy": correct, "avg_backend_latency_ms": latency, "tier_counts": counts})
    feasible = [c for c in candidates if c["accuracy"] >= strong_acc - 0.01]
    latency_best = min(feasible, key=lambda c: (c["avg_backend_latency_ms"], -c["accuracy"])) if feasible else None
    quality_best = max(candidates, key=lambda c: (c["accuracy"], -c["avg_backend_latency_ms"]))
    selected = quality_best if args.objective == "quality" else (latency_best or quality_best)
    result = {
        "metric": args.metric, "dev_n": len(ids), "objective": args.objective,
        "baselines": baselines, "strong_accuracy": strong_acc,
        "selected": selected, "latency_best_within_1pt": latency_best, "quality_best": quality_best,
        "candidate_count": len(candidates), "feasible_count": len(feasible),
        "grid_small": [min(thresholds_small), max(thresholds_small)], "grid_medium": [min(thresholds_medium), max(thresholds_medium)],
    }
    out = ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
