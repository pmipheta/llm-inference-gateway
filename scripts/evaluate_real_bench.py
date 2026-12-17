"""Evaluate gateway policies on the frozen realistic external benchmark."""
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


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def prompt_code_from_item(item: dict) -> str:
    content = item["messages"][0]["content"]
    marker = "with no explanation.\n\n"
    return content.split(marker, 1)[1] if marker in content else content


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval/datasets/real_bench_200.jsonl")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--per-category", type=int, default=0)
    parser.add_argument("--gateway", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    items = load(ROOT / args.dataset)
    if args.per_category:
        grouped: dict[str, list[dict]] = {}
        for item in items:
            grouped.setdefault(item["category"], []).append(item)
        items = [item for category in sorted(grouped) for item in grouped[category][: args.per_category]]
    if args.limit:
        items = items[: args.limit]
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    records = load(output) if output.exists() else []
    done = {record["id"] for record in records}
    if not records:
        output.write_text("", encoding="utf-8")
    client = httpx.Client(base_url=args.gateway, timeout=600.0)
    started = time.perf_counter()
    for index, item in enumerate(items, start=1):
        if item["id"] in done:
            continue
        prompt = item["messages"][0]["content"]
        t0 = time.perf_counter()
        error = None
        try:
            response = None
            for _attempt in range(8):
                t0 = time.perf_counter()
                response = client.post(
                    "/v1/chat/completions",
                    headers={"x-gateway-no-cache": "true", "x-client-id": "real-benchmark"},
                    json={"model": args.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "max_tokens": item["max_tokens"]},
                )
                if response.status_code == 429:
                    time.sleep(max(1.0, min(5.0, float(response.headers.get("retry-after", "1")))))
                    continue
                break
            elapsed = (time.perf_counter() - t0) * 1000
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"].get("content") or ""
            gateway = data.get("gateway") or {}
        except Exception as exc:
            elapsed = (time.perf_counter() - t0) * 1000
            data, content, gateway = {}, "", {}
            error = f"{type(exc).__name__}: {exc}"[:1000]
        if item["grader"] == "code_tests":
            grade = grade_code_tests(content, prompt_code_from_item(item), item["test_code"], item["entry_point"]) if content else None
        else:
            grade = grade_response(item, content) if content else None
        record = {
            "id": item["id"], "category": item["category"], "model": args.model, "correct": bool(grade.correct) if grade else False,
            "grade_detail": grade.detail if grade else "no_answer", "format_ok": bool(grade.format_ok) if grade else False,
            "latency_ms": round(elapsed, 1), "gateway": gateway, "usage": data.get("usage") or {},
            "served_model": data.get("model"), "response_text": content, "error": error,
        }
        records.append(record)
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[real:{args.label}] {index}/{len(items)} {item['id']} correct={record['correct']} served={record['served_model']} latency={elapsed:.0f}ms", flush=True)
    correct = sum(1 for r in records if r["correct"])
    backend = [float((r["gateway"] or {}).get("backend_latency_ms") or r["latency_ms"]) for r in records]
    per_category = {}
    for category in sorted({r["category"] for r in records}):
        subset = [r for r in records if r["category"] == category]
        per_category[category] = {"n": len(subset), "correct": sum(1 for r in subset if r["correct"]), "accuracy": sum(1 for r in subset if r["correct"]) / len(subset)}
    summary = {
        "dataset": args.dataset, "label": args.label, "model": args.model, "n": len(records), "correct": correct,
        "accuracy": correct / len(records) if records else 0.0, "per_category": per_category,
        "avg_latency_ms": statistics.mean(backend) if backend else 0.0, "p95_latency_ms": sorted(backend)[min(len(backend) - 1, math.ceil(0.95 * len(backend)) - 1)] if backend else 0.0,
        "avg_prompt_tokens": statistics.mean(r["usage"].get("prompt_tokens", 0) for r in records) if records else 0.0,
        "avg_completion_tokens": statistics.mean(r["usage"].get("completion_tokens", 0) for r in records) if records else 0.0,
        "served_models": {m: sum(1 for r in records if r["served_model"] == m) for m in sorted({r["served_model"] for r in records if r["served_model"]})},
        "errors": sum(1 for r in records if r["error"]), "total_wall_s": time.perf_counter() - started,
        "generated_at_utc": datetime.now(UTC).isoformat(),
    }
    path = ROOT / args.summary
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
