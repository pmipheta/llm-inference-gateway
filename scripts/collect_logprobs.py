"""Collect token log-probabilities for confidence-cascade calibration on dev data."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval/datasets/router_train_250.jsonl")
    parser.add_argument("--tiers", default="small,medium")
    parser.add_argument("--output", default="reports/cascade/calibration_logprobs.jsonl")
    args = parser.parse_args()
    items = load(ROOT / args.dataset)
    tiers = args.tiers.split(",")
    ports = {"small": 8001, "medium": 8002, "strong": 8003}
    models = {"small": "qwen-small", "medium": "qwen-medium", "strong": "qwen-strong"}
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = load(output) if output.exists() else []
    done = {(record["tier"], record["id"]) for record in existing}
    if not existing:
        output.write_text("", encoding="utf-8")
    client = httpx.Client(timeout=300.0)
    for tier in tiers:
        url = f"http://127.0.0.1:{ports[tier]}/v1/chat/completions"
        for index, item in enumerate(items, start=1):
            if (tier, item["id"]) in done:
                continue
            started = time.perf_counter()
            response = client.post(
                url,
                json={
                    "model": models[tier], "messages": item["messages"], "temperature": 0.0,
                    "max_tokens": item["max_tokens"], "logprobs": True, "top_logprobs": 1,
                },
            )
            elapsed = (time.perf_counter() - started) * 1000
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"].get("content") or ""
            token_entries = ((choice.get("logprobs") or {}).get("content") or [])
            token_logprobs = []
            for entry in token_entries:
                token = entry.get("token", "")
                if token == "" or not entry.get("bytes"):
                    continue
                token_logprobs.append(float(entry["logprob"]))
            mean_logprob = statistics.mean(token_logprobs) if token_logprobs else -100.0
            min_logprob = min(token_logprobs) if token_logprobs else -100.0
            record = {
                "id": item["id"], "tier": tier, "category": item["category"], "difficulty": item.get("difficulty"),
                "response_text": content, "latency_ms": round(elapsed, 1), "mean_logprob": mean_logprob,
                "min_logprob": min_logprob, "seq_logprob": sum(token_logprobs), "n_tokens": len(token_logprobs),
                "token_logprobs": token_logprobs, "usage": data.get("usage") or {},
            }
            with output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if index % 25 == 0 or index == len(items):
                print(f"[logprobs:{tier}] {index}/{len(items)} mean={mean_logprob:.3f} latency={elapsed:.0f}ms", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
