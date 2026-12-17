"""Evaluate a logprob confidence cascade on the frozen realistic benchmark.

Direct calls to the three llama.cpp backends are used because the current gateway
does not yet forward logprobs. Strong fallback responses are taken from the frozen
explicit-strong benchmark run for the same items.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from llm_gateway.evaluation.code_grader import grade_code_tests
from llm_gateway.evaluation.graders import grade_response

ROOT = Path(__file__).resolve().parents[1]
PORTS = {"small": 8001, "medium": 8002}
MODELS = {"small": "qwen-small", "medium": "qwen-medium"}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prompt_code_from_item(item: dict) -> str:
    content = item["messages"][0]["content"]
    marker = "with no explanation.\n\n"
    return content.split(marker, 1)[1] if marker in content else content


def confidence_from_response(data: dict, metric: str) -> float:
    choice = data["choices"][0]
    entries = ((choice.get("logprobs") or {}).get("content") or [])
    logprobs = [float(e["logprob"]) for e in entries if e.get("token") and e.get("bytes")]
    if not logprobs:
        return -100.0
    return statistics.mean(logprobs) if metric == "mean_logprob" else min(logprobs)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--thresholds", default="reports/cascade/thresholds.json")
    parser.add_argument("--dataset", default="eval/datasets/real_bench_200.jsonl")
    parser.add_argument("--strong-results", default="reports/real_bench/results/strong.jsonl")
    parser.add_argument("--output", default="reports/cascade/results/cascade_real.jsonl")
    parser.add_argument("--summary", default="reports/cascade/summaries/cascade_real.json")
    args = parser.parse_args()
    thresholds = json.loads((ROOT / args.thresholds).read_text(encoding="utf-8"))
    per_category = thresholds.get("by_category")
    selected = thresholds.get("selected")
    if not per_category and selected is None:
        raise SystemExit("thresholds file needs selected or by_category")
    items = load(ROOT / args.dataset)
    strong = {r["id"]: r for r in load(ROOT / args.strong_results)}
    client = httpx.Client(timeout=600.0)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("", encoding="utf-8")
    records = []
    for index, item in enumerate(items, start=1):
        config = per_category[item["category"]] if per_category else selected
        metric = config.get("metric") or thresholds.get("metric", "mean_logprob")
        t_small = float(config["t_small"])
        t_medium = float(config["t_medium"])
        tiers_called = []
        chosen = None
        for tier in ["small", "medium"]:
            url = f"http://127.0.0.1:{PORTS[tier]}/v1/chat/completions"
            started = time.perf_counter()
            response = client.post(
                url,
                json={"model": MODELS[tier], "messages": item["messages"], "temperature": 0.0,
                      "max_tokens": item["max_tokens"], "logprobs": True, "top_logprobs": 1},
            )
            elapsed = (time.perf_counter() - started) * 1000
            response.raise_for_status()
            data = response.json()
            confidence = confidence_from_response(data, metric)
            tiers_called.append(tier)
            threshold = t_small if tier == "small" else t_medium
            if confidence >= threshold:
                chosen = {"tier": tier, "content": data["choices"][0]["message"].get("content") or "", "confidence": confidence,
                          "latency_ms": elapsed, "usage": data.get("usage") or {}}
                break
        if chosen is None:
            baseline = strong[item["id"]]
            chosen = {"tier": "strong", "content": baseline["response_text"], "confidence": None,
                      "latency_ms": baseline["latency_ms"], "usage": baseline.get("usage") or {}}
        if item["grader"] == "code_tests":
            grade = grade_code_tests(chosen["content"], prompt_code_from_item(item), item["test_code"], item["entry_point"]) if chosen["content"] else None
        else:
            grade = grade_response(item, chosen["content"]) if chosen["content"] else None
        record = {
            "id": item["id"], "category": item["category"], "correct": bool(grade.correct) if grade else False,
            "grade_detail": grade.detail if grade else "no_answer", "chosen_tier": chosen["tier"],
            "tiers_called": tiers_called, "confidence": chosen["confidence"], "latency_ms": round(chosen["latency_ms"], 1),
            "usage": chosen["usage"], "response_text": chosen["content"],
        }
        records.append(record)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[cascade] {index}/{len(items)} {item['id']} tier={chosen['tier']} correct={record['correct']} latency={chosen['latency_ms']:.0f}ms", flush=True)
    correct = sum(1 for r in records if r["correct"])
    latencies = sorted(r["latency_ms"] for r in records)
    per_category = {}
    for category in sorted({r["category"] for r in records}):
        subset = [r for r in records if r["category"] == category]
        per_category[category] = {"n": len(subset), "correct": sum(1 for r in subset if r["correct"]), "accuracy": sum(1 for r in subset if r["correct"]) / len(subset)}
    summary = {
        "dataset": args.dataset, "thresholds": selected or {"per_category": True}, "per_category_thresholds": bool(per_category), "n": len(records), "correct": correct,
        "accuracy": correct / len(records), "per_category": per_category,
        "avg_latency_ms": statistics.mean(latencies), "p95_latency_ms": latencies[min(len(latencies)-1, math.ceil(.95*len(latencies))-1)],
        "tier_counts": {t: sum(1 for r in records if r["chosen_tier"] == t) for t in ["small", "medium", "strong"]},
        "avg_prompt_tokens": statistics.mean(r["usage"].get("prompt_tokens", 0) for r in records),
        "avg_completion_tokens": statistics.mean(r["usage"].get("completion_tokens", 0) for r in records),
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    path = ROOT / args.summary
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
