"""Train the lightweight learned router from development-split evaluation results.

The learned router predicts whether the small tier will answer correctly. Model selection
(C and decision threshold) uses only the dev split with stratified 5-fold out-of-fold
predictions. The held-out test split is never read by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation.dataset import load_jsonl
from .routing.features import FEATURE_NAMES, extract_router_features, router_text

C_GRID = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
THRESHOLD_GRID = [round(float(x), 4) for x in np.linspace(0.02, 0.98, 193)]


def _load_results(path: str | Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[record["id"]] = record
    return records


def _backend_ms(record: dict[str, Any]) -> float:
    gateway = record.get("gateway") or {}
    value = gateway.get("backend_latency_ms")
    return float(value) if value is not None else float(record.get("latency_ms", 0.0))


def _evaluate_threshold(probs: np.ndarray, threshold: float, small_ok: np.ndarray, strong_ok: np.ndarray, small_cost: np.ndarray, strong_cost: np.ndarray) -> dict[str, Any]:
    choose_small = probs >= threshold
    correct = np.where(choose_small, small_ok, strong_ok)
    costs = np.where(choose_small, small_cost, strong_cost)
    return {
        "threshold": float(threshold),
        "accuracy": float(correct.mean()),
        "correct": int(correct.sum()),
        "avg_cost_proxy_ms": float(costs.mean()),
        "total_cost_proxy_ms": float(costs.sum()),
        "n_small": int(choose_small.sum()),
        "n_strong": int((~choose_small).sum()),
        "routed_small": choose_small,
        "correct_mask": correct,
    }


def _best_threshold_for_probs(probs: np.ndarray, strong_accuracy: float, tolerance: float, small_ok, strong_ok, small_cost, strong_cost) -> dict[str, Any]:
    thresholds = sorted(set(THRESHOLD_GRID) | {float(min(0.999999, (float(probs.max()) + 1.0) / 2.0))})
    evaluations = [
        _evaluate_threshold(probs, threshold, small_ok, strong_ok, small_cost, strong_cost)
        for threshold in thresholds
    ]
    feasible = [evaluation for evaluation in evaluations if evaluation["accuracy"] >= strong_accuracy - tolerance - 1e-12]
    if not feasible:
        feasible = evaluations
    # Minimize measured backend time; ties prefer higher accuracy, then more small-tier traffic.
    return min(feasible, key=lambda item: (item["avg_cost_proxy_ms"], -item["accuracy"], -item["n_small"]))


def train_router(
    *,
    dev_small_path: str | Path,
    dev_strong_path: str | Path,
    dataset_path: str | Path,
    output_path: str | Path,
    report_path: str | Path | None = None,
    quality_tolerance: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    items = load_jsonl(dataset_path)
    small_results = _load_results(dev_small_path)
    strong_results = _load_results(dev_strong_path)
    item_ids = [item["id"] for item in items]
    missing = [item_id for item_id in item_ids if item_id not in small_results or item_id not in strong_results]
    if missing:
        raise ValueError(f"Missing dev baseline results for {len(missing)} items, e.g. {missing[:3]}")
    if any(item["split"] != "dev" for item in items):
        raise ValueError("Router training only accepts a dev-split dataset")
    texts = [router_text(item["messages"]) for item in items]
    X = np.asarray([extract_router_features(text) for text in texts], dtype=float)
    small_ok = np.asarray([bool(small_results[i].get("correct")) for i in item_ids], dtype=bool)
    strong_ok = np.asarray([bool(strong_results[i].get("correct")) for i in item_ids], dtype=bool)
    small_cost = np.asarray([_backend_ms(small_results[i]) for i in item_ids], dtype=float)
    strong_cost = np.asarray([_backend_ms(strong_results[i]) for i in item_ids], dtype=float)
    y = small_ok.astype(int)
    if len(set(y.tolist())) < 2:
        raise ValueError("Both pass and fail examples are required to train a router")
    strong_accuracy = float(strong_ok.mean())
    small_accuracy = float(small_ok.mean())
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    candidates: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    best_probs: np.ndarray | None = None
    for C in C_GRID:
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("logreg", LogisticRegression(C=C, max_iter=2000, solver="lbfgs")),
            ]
        )
        probabilities = cross_val_predict(pipeline, X, y, cv=folds, method="predict_proba")[:, 1]
        chosen = _best_threshold_for_probs(probabilities, strong_accuracy, quality_tolerance, small_ok, strong_ok, small_cost, strong_cost)
        candidates.append(
            {
                "C": C,
                "threshold": chosen["threshold"],
                "oof_accuracy": chosen["accuracy"],
                "oof_correct": chosen["correct"],
                "oof_avg_cost_proxy_ms": chosen["avg_cost_proxy_ms"],
                "oof_n_small": chosen["n_small"],
                "oof_n_strong": chosen["n_strong"],
            }
        )
        if best is None or (chosen["avg_cost_proxy_ms"], -chosen["accuracy"], -chosen["n_small"]) < (
            best["avg_cost_proxy_ms"], -best["accuracy"], -best["n_small"]
        ):
            best = chosen
            best = {**chosen, "C": C}
            best_probs = probabilities
    assert best is not None and best_probs is not None

    final_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(C=float(best["C"]), max_iter=2000, solver="lbfgs")),
        ]
    )
    final_pipeline.fit(X, y)
    scaler: StandardScaler = final_pipeline.named_steps["scaler"]
    classifier: LogisticRegression = final_pipeline.named_steps["logreg"]
    trained_at = datetime.now(UTC).isoformat(timespec="seconds")
    artifact = {
        "format_version": 1,
        "model_type": "StandardScaler + LogisticRegression",
        "feature_names": list(FEATURE_NAMES),
        "weights": [float(v) for v in classifier.coef_[0]],
        "bias": float(classifier.intercept_[0]),
        "feature_means": [float(v) for v in scaler.mean_],
        "feature_scales": [float(v) for v in scaler.scale_],
        "threshold": float(best["threshold"]),
        "decision_rule": "choose small tier when predicted P(small correct) >= threshold; otherwise strong",
        "target": "small_correct",
        "metadata": {
            "trained_on": "dev split only",
            "dataset_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
            "dev_small_results_sha256": hashlib.sha256(Path(dev_small_path).read_bytes()).hexdigest(),
            "dev_strong_results_sha256": hashlib.sha256(Path(dev_strong_path).read_bytes()).hexdigest(),
            "n_examples": len(items),
            "C": float(best["C"]),
            "cv": f"StratifiedKFold(n_splits=5, shuffle=True, random_state={seed})",
            "selection_objective": (
                "On out-of-fold dev predictions, minimize mean measured backend latency as a compute-cost proxy, "
                f"subject to accuracy >= always-strong accuracy - {quality_tolerance:.3f}."
            ),
            "quality_tolerance_absolute": quality_tolerance,
            "trained_at_utc": trained_at,
        },
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    routed_choices = best["routed_small"]
    routed_correct = best["correct_mask"]
    per_category: dict[str, dict[str, Any]] = {}
    for category in sorted({item["category"] for item in items}):
        mask = np.asarray([item["category"] == category for item in items])
        per_category[category] = {
            "n": int(mask.sum()),
            "small_accuracy": float(small_ok[mask].mean()),
            "strong_accuracy": float(strong_ok[mask].mean()),
            "learned_oof_accuracy": float(routed_correct[mask].mean()),
            "learned_oof_n_small": int(routed_choices[mask].sum()),
        }
    always_small_cost = float(small_cost.mean())
    always_strong_cost = float(strong_cost.mean())
    report = {
        "target": "small_correct",
        "dataset": str(dataset_path),
        "n_examples": len(items),
        "baselines": {
            "always_small_accuracy": small_accuracy,
            "always_strong_accuracy": strong_accuracy,
            "always_small_avg_backend_ms": always_small_cost,
            "always_strong_avg_backend_ms": always_strong_cost,
            "both_correct": int((small_ok & strong_ok).sum()),
            "small_only_correct": int((small_ok & ~strong_ok).sum()),
            "strong_only_correct": int((~small_ok & strong_ok).sum()),
            "both_wrong": int((~small_ok & ~strong_ok).sum()),
        },
        "selected": {
            "C": float(best["C"]),
            "threshold": float(best["threshold"]),
            "oof_accuracy": float(best["accuracy"]),
            "oof_correct": int(best["correct"]),
            "oof_avg_cost_proxy_ms": float(best["avg_cost_proxy_ms"]),
            "oof_n_small": int(best["n_small"]),
            "oof_n_strong": int(best["n_strong"]),
            "accuracy_retention_vs_strong": float(best["accuracy"] / strong_accuracy) if strong_accuracy else None,
            "cost_proxy_reduction_vs_strong": float(1.0 - best["avg_cost_proxy_ms"] / always_strong_cost) if always_strong_cost else None,
        },
        "per_category_oof": per_category,
        "coefficients_full_fit": dict(zip(FEATURE_NAMES, (float(v) for v in classifier.coef_[0]), strict=True)),
        "candidate_models": candidates,
        "selection_objective": artifact["metadata"]["selection_objective"],
        "quality_tolerance_absolute": quality_tolerance,
        "seed": seed,
        "note": "Metrics here are out-of-fold dev estimates used for model selection, not held-out test results.",
    }
    report_file = Path(report_path) if report_path else output.with_name(output.stem + "_dev_report.json")
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {"artifact": artifact, "report": report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the learned routing policy on dev baseline results.")
    parser.add_argument("--dev-small-results", required=True)
    parser.add_argument("--dev-strong-results", required=True)
    parser.add_argument("--dataset", default="eval/datasets/dev.jsonl")
    parser.add_argument("--output", default="configs/router_learned.json")
    parser.add_argument("--report", default=None)
    parser.add_argument("--quality-tolerance", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    result = train_router(
        dev_small_path=args.dev_small_results, dev_strong_path=args.dev_strong_results,
        dataset_path=args.dataset, output_path=args.output, report_path=args.report,
        quality_tolerance=args.quality_tolerance, seed=args.seed,
    )
    print(json.dumps(result["report"]["selected"], indent=2))
    print(json.dumps(result["report"]["baselines"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
