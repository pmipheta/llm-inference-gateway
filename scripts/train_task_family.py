"""Train a task-family classifier on realistic dev data for Grounded Auto routing."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_pipeline(c_value: float = 1.0) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=7000, sublinear_tf=True)),
    ])
    return Pipeline([("features", features), ("clf", LogisticRegression(C=c_value, max_iter=4000, random_state=42))])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval/datasets/real_dev_500.jsonl")
    parser.add_argument("--output", default="configs/task_family_v1.joblib")
    parser.add_argument("--report", default="artifacts/task_family_dev_report.json")
    args = parser.parse_args()
    items = load(ROOT / args.dataset)
    texts = [item["messages"][0]["content"] for item in items]
    labels = [item["category"] for item in items]
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    best = None
    for c_value in [0.25, 0.5, 1.0, 2.0, 4.0]:
        probs = cross_val_predict(build_pipeline(c_value), texts, labels, cv=cv, method="predict_proba")
        classes = sorted(set(labels))
        preds = [classes[row.argmax()] for row in probs]
        accuracy = sum(p == y for p, y in zip(preds, labels, strict=True)) / len(labels)
        print("C", c_value, "OOF accuracy", round(accuracy, 4), flush=True)
        if best is None or accuracy > best[0]:
            best = (accuracy, c_value)
    accuracy, c_value = best
    pipeline = build_pipeline(c_value)
    pipeline.fit(texts, labels)
    output = ROOT / args.output
    joblib.dump({"format_version": 1, "pipeline": pipeline, "classes": list(pipeline.classes_), "metadata": {"n": len(items), "c": c_value, "oof_accuracy": accuracy}}, output)
    report = {"n": len(items), "labels": dict(Counter(labels)), "selected_C": c_value, "oof_accuracy": accuracy, "classes": list(pipeline.classes_),
              "generated_at_utc": datetime.now(UTC).isoformat(), "artifact": str(args.output)}
    (ROOT / args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
