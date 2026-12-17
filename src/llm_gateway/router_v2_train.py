"""Train and cross-validate the three-tier learned router (v2).

Inputs: 250 dev-only examples and real correctness/latency outcomes from the three
Vulkan tiers. The held-out test set is never read here.

Model: multinomial logistic regression over TF-IDF word+character n-grams and
handcrafted routing cues. Target label is the cheapest tier that answered correctly;
if no tier answered correctly the label is strong (the hardest case).
Optional confidence-gated escalation sends uncertain small/medium predictions to strong.

Selection: 5-fold out-of-fold predictions on the 250 dev examples. Choose the
hyperparameter/threshold with the lowest measured average backend latency subject to
OOF accuracy within a small tolerance of always-strong. No test data is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .config import RuleSettings
from .routing.features import router_text
from .routing.learned_v2 import handcrafted_matrix
from .routing.policies import RulesRouter

ROOT = Path(__file__).resolve().parents[2]
TIERS = ("small", "medium", "strong")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def handcrafted_block():
    return Pipeline(
        [
            ("features", FunctionTransformer(handcrafted_matrix, validate=False)),
            ("scale", StandardScaler()),
        ]
    )


def word_block() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_features=4000, sublinear_tf=True, lowercase=True
    )


def char_block() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=6000,
        sublinear_tf=True,
        lowercase=True,
    )


def build_pipeline(family: str, c_value: float, seed: int = 42) -> Pipeline:
    classifier = LogisticRegression(
        C=c_value,
        max_iter=5000,
        solver="lbfgs",
        random_state=seed,
        class_weight=None,
    )
    if family == "handcrafted":
        return Pipeline([("hand", handcrafted_block()), ("clf", classifier)])
    if family == "text":
        return Pipeline(
            [("features", FeatureUnion([("word", word_block()), ("char", char_block())])), ("clf", classifier)]
        )
    if family == "full":
        features = FeatureUnion(
            [("hand", handcrafted_block()), ("word", word_block()), ("char", char_block())]
        )
        return Pipeline([("features", features), ("clf", classifier)])
    raise ValueError(f"unknown family {family}")


def load_outcomes(path: Path) -> dict[str, dict]:
    records = load_jsonl(path)
    return {record["id"]: record for record in records}


def score_predictions(
    texts: list[str],
    predictions: list[str],
    correctness: np.ndarray,
    latencies: np.ndarray,
    categories: list[str],
) -> dict[str, Any]:
    correct = np.array([correctness[i, TIERS.index(tier)] for i, tier in enumerate(predictions)], dtype=float)
    latency = np.array([latencies[i, TIERS.index(tier)] for i, tier in enumerate(predictions)], dtype=float)
    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted(set(categories)):
        idx = [i for i, value in enumerate(categories) if value == category]
        by_category[category] = {
            "n": len(idx),
            "accuracy": float(correct[idx].mean()),
            "avg_backend_latency_ms": float(latency[idx].mean()),
            "tier_counts": dict(sorted(Counter(predictions[i] for i in idx).items())),
        }
    return {
        "accuracy": float(correct.mean()),
        "avg_backend_latency_ms": float(latency.mean()),
        "tier_counts": dict(sorted(Counter(predictions).items())),
        "per_category": by_category,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval/datasets/router_train_250.jsonl")
    parser.add_argument("--results-dir", default="reports/router_v2/results")
    parser.add_argument("--prefix", default="train250")
    parser.add_argument("--output", default="configs/router_learned_v2.joblib")
    parser.add_argument("--report", default="artifacts/router_v2_dev_report.json")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerance", type=float, default=0.01)
    parser.add_argument("--selection-objective", choices=["latency", "quality"], default="latency")
    args = parser.parse_args()

    dataset_path = ROOT / args.dataset
    items = load_jsonl(dataset_path)
    texts = [router_text(item["messages"]) for item in items]
    categories = [item["category"] for item in items]
    if len({item["id"] for item in items}) != len(items):
        raise SystemExit("duplicate ids in dataset")
    if any(item.get("split") != "dev" for item in items):
        raise SystemExit("router trainer only accepts dev examples")
    if any(item["id"].startswith("test-") for item in items):
        raise SystemExit("refusing to train on held-out test items")

    outcome_paths = {tier: ROOT / args.results_dir / f"{args.prefix}_{tier}.jsonl" for tier in TIERS}
    outcome_records = {tier: load_outcomes(path) for tier, path in outcome_paths.items()}
    correctness = np.zeros((len(items), 3), dtype=bool)
    latencies = np.zeros((len(items), 3), dtype=float)
    for i, item in enumerate(items):
        for j, tier in enumerate(TIERS):
            record = outcome_records[tier].get(item["id"])
            if record is None:
                raise SystemExit(f"missing {tier} outcome for {item['id']}")
            if record.get("error") is not None:
                raise SystemExit(f"{tier} outcome has error for {item['id']}: {record.get('error')}")
            correctness[i, j] = bool(record.get("correct"))
            latencies[i, j] = float((record.get("gateway") or {}).get("backend_latency_ms") or record["latency_ms"])

    labels: list[str] = []
    for i in range(len(items)):
        if correctness[i, 0]:
            labels.append("small")
        elif correctness[i, 1]:
            labels.append("medium")
        else:
            labels.append("strong")

    class_counts = dict(sorted(Counter(labels).items()))
    if min(class_counts.values()) < 2:
        raise SystemExit(f"not enough examples in every class for cross-validation: {class_counts}")
    folds = min(args.folds, min(class_counts.values()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=args.seed)

    baselines: dict[str, Any] = {}
    for j, tier in enumerate(TIERS):
        baselines[f"always_{tier}"] = {
            "accuracy": float(correctness[:, j].mean()),
            "avg_backend_latency_ms": float(latencies[:, j].mean()),
        }
    raw_config = yaml.safe_load((ROOT / "configs" / "vulkan.yaml").read_text(encoding="utf-8"))
    raw_rules = raw_config["routing"]["policies"]["rules"]
    rule_router = RulesRouter(
        "rules", [RuleSettings(**rule) for rule in raw_rules["rules"]], raw_rules.get("default_tier", "small")
    )
    rule_predictions = [rule_router.route(text).tier for text in texts]
    baselines["rules"] = score_predictions(texts, rule_predictions, correctness, latencies, categories)

    families = ("handcrafted", "text", "full")
    c_grid = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
    thresholds: list[float | None] = [None, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    candidates: list[dict[str, Any]] = []
    predictions_by_key: dict[tuple[str, float, float | None], list[str]] = {}
    for family in families:
        for c_value in c_grid:
            started = time.perf_counter()
            pipe = build_pipeline(family, c_value, args.seed)
            probabilities = cross_val_predict(pipe, texts, labels, cv=cv, method="predict_proba")
            classes = sorted(set(labels))
            for threshold in thresholds:
                predicted: list[str] = []
                for row in probabilities:
                    best_index = int(np.argmax(row))
                    predicted_tier = classes[best_index]
                    if threshold is not None and predicted_tier != "strong" and float(row[best_index]) < threshold:
                        predicted_tier = "strong"
                    predicted.append(predicted_tier)
                scored = score_predictions(texts, predicted, correctness, latencies, categories)
                row = {
                    "family": family,
                    "C": c_value,
                    "threshold": threshold,
                    "oof_accuracy": scored["accuracy"],
                    "oof_avg_backend_latency_ms": scored["avg_backend_latency_ms"],
                    "tier_counts": scored["tier_counts"],
                }
                candidates.append(row)
                predictions_by_key[(family, c_value, threshold)] = predicted
            print(
                f"family={family:11s} C={c_value:<4} done in {time.perf_counter()-started:.1f}s "
                f"plain_acc={max(r['oof_accuracy'] for r in candidates if r['family']==family and r['C']==c_value and r['threshold'] is None):.4f}",
                flush=True,
            )

    always_strong = baselines["always_strong"]
    feasible = [
        row
        for row in candidates
        if row["oof_accuracy"] >= always_strong["accuracy"] - args.tolerance
    ]
    if args.selection_objective == "quality":
        selected = max(
            candidates,
            key=lambda row: (row["oof_accuracy"], -row["oof_avg_backend_latency_ms"], -(row["threshold"] or 0.0)),
        )
        selection_rule = "maximum OOF accuracy; ties use lower OOF backend latency"
    elif feasible:
        selected = min(
            feasible,
            key=lambda row: (row["oof_avg_backend_latency_ms"], -row["oof_accuracy"], row["threshold"] or 0.0),
        )
        selection_rule = "minimum OOF backend latency among candidates within tolerance of always-strong accuracy"
    else:
        selected = max(
            candidates,
            key=lambda row: (row["oof_accuracy"], -row["oof_avg_backend_latency_ms"]),
        )
        selection_rule = "no candidate met tolerance; maximum OOF accuracy"
    key = (selected["family"], selected["C"], selected["threshold"])
    selected_predictions = predictions_by_key[key]
    selected_scored = score_predictions(texts, selected_predictions, correctness, latencies, categories)

    # Show the best threshold-free candidate per feature family for interpretability.
    best_by_family: dict[str, dict] = {}
    for family in families:
        subset = [row for row in candidates if row["family"] == family and row["threshold"] is None]
        best_by_family[family] = max(subset, key=lambda row: (row["oof_accuracy"], -row["oof_avg_backend_latency_ms"]))

    # Final refit on all dev-only examples using the OOF-selected configuration.
    final_pipeline = build_pipeline(selected["family"], selected["C"], args.seed)
    final_pipeline.fit(texts, labels)
    output_path = ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "dataset": str(args.dataset),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "n_examples": len(items),
        "class_counts": class_counts,
        "selected_family": selected["family"],
        "selected_C": selected["C"],
        "selection_rule": selection_rule,
        "selection_objective": args.selection_objective,
        "oof_accuracy": selected["oof_accuracy"],
        "oof_avg_backend_latency_ms": selected["oof_avg_backend_latency_ms"],
        "tolerance": args.tolerance,
        "seed": args.seed,
    }
    artifact = {
        "format_version": 2,
        "model_type": "learned_v2_multinomial",
        "pipeline": final_pipeline,
        "classes": [str(c) for c in final_pipeline.classes_],
        "escalation_threshold": selected["threshold"],
        "metadata": metadata,
    }
    joblib.dump(artifact, output_path, compress=3)

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "dataset": str(args.dataset),
        "n_examples": len(items),
        "class_counts": class_counts,
        "labels": "small if small correct; else medium if medium correct; else strong (includes strong-only-correct and all-wrong)",
        "feature_families": {
            "handcrafted": "13 existing handcrafted cues + StandardScaler",
            "text": "TF-IDF word 1-2 grams (max 4000) + char_wb 3-5 grams (max 6000), min_df 2/3",
            "full": "handcrafted + word TF-IDF + character TF-IDF",
        },
        "cv_folds": folds,
        "seed": args.seed,
        "c_grid": list(c_grid),
        "threshold_grid": thresholds,
        "baselines": baselines,
        "best_threshold_free_by_family": best_by_family,
        "selection_rule": selection_rule,
        "selection_objective": args.selection_objective,
        "selected": {**selected, "per_category": selected_scored["per_category"]},
        "selected_candidate_count": len(feasible),
        "total_candidates": len(candidates),
        "artifact": {
            "path": str(args.output),
            "sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
            "pipeline_classes": artifact["classes"],
            "vocab_sizes": {
                name: len(transform.vocabulary_)
                for name, transform in final_pipeline.named_steps["features"].transformer_list
                if hasattr(transform, "vocabulary_")
            }
            if "features" in final_pipeline.named_steps and hasattr(final_pipeline.named_steps["features"], "transformer_list")
            else {},
        },
        "candidates": candidates,
    }
    report_path = ROOT / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["n_examples", "class_counts", "baselines", "best_threshold_free_by_family", "selected", "artifact"]}, indent=2))


if __name__ == "__main__":
    main()
