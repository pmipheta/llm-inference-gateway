"""Sustained open-loop mixed-workload benchmark with Poisson arrivals."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
WORKLOADS = {
    "short": {
        "max_tokens": 24,
        "prompts": [
            "In two concise sentences, define data normalization.",
            "In two concise sentences, explain what a CPU cache does.",
            "In two concise sentences, define a database index.",
            "In two concise sentences, explain what model quantization is.",
        ],
    },
    "medium": {
        "max_tokens": 64,
        "prompts": [
            "In about 55 words, explain why KV caching matters for transformer inference.",
            "In about 55 words, explain the difference between latency and throughput.",
            "In about 55 words, explain what a tokenizer does.",
            "In about 55 words, explain why batching increases GPU utilization.",
        ],
    },
    "long": {
        "max_tokens": 128,
        "prompts": [
            "In about 110 words, explain how a large language model inference gateway routes requests between models.",
            "In about 110 words, explain the tradeoff between quantization quality and memory use.",
            "In about 110 words, explain how a RAG system retrieves and cites evidence.",
            "In about 110 words, explain why tail latency matters more than average latency in interactive serving.",
        ],
    },
}
WEIGHTS = [("short", 0.40), ("medium", 0.35), ("long", 0.25)]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[index]


def run_request(
    args: argparse.Namespace,
    offered_offset: float,
    seq: int,
    workload: str,
    prompt_index: int,
    schedule_slot: float,
) -> dict[str, Any]:
    spec = WORKLOADS[workload]
    nonce = f"{seq}-{time.time_ns():x}"
    prompt = f"[request {nonce}] " + spec["prompts"][prompt_index % len(spec["prompts"])]
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "You are a concise technical writer. Answer directly."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": spec["max_tokens"],
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first = None
    completion_tokens = prompt_tokens = 0
    finish_reason = error = None
    status = 200
    try:
        timeout = httpx.Timeout(args.timeout_s, connect=10.0)
        with (
            httpx.Client(timeout=timeout) as client,
            client.stream("POST", args.base_url + "/v1/chat/completions", json=payload) as response,
        ):
            status = response.status_code
            if status != 200:
                response.read()
                error = f"HTTP {status}: {response.text[:220]}"
            else:
                for line in response.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    choices = event.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        if delta.get("content") and first is None:
                            first = time.perf_counter()
                        finish_reason = choices[0].get("finish_reason") or finish_reason
                    if event.get("usage"):
                        usage = event["usage"]
                        completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    ended = time.perf_counter()
    rejected = status == 429
    decode_tps = (
        round((completion_tokens - 1) / (ended - first), 2)
        if first and ended > first and completion_tokens > 1
        else None
    )
    return {
        "seq": seq,
        "workload": workload,
        "offered_at_s": round(offered_offset, 3),
        "schedule_slot": schedule_slot,
        "ok": error is None and completion_tokens > 0,
        "rejected_queue_full": rejected,
        "error": error,
        "ttft_ms": round((first - start) * 1000, 1) if first else None,
        "end_to_end_ms": round((ended - start) * 1000, 1),
        "completion_tokens": completion_tokens,
        "prompt_tokens": prompt_tokens,
        "finish_reason": finish_reason,
        "decode_tokens_per_s": decode_tps,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--duration-s", type=float, default=60.0)
    parser.add_argument("--rate", type=float, default=0.8, help="offered Poisson arrivals per second")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-s", type=float, default=120.0)
    parser.add_argument("--bucket-s", type=float, default=15.0)
    parser.add_argument("--output-json", default=str(ROOT / "reports" / "serving_mixed_load.json"))
    parser.add_argument("--output-md", default=str(ROOT / "reports" / "serving_mixed_load.md"))
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    health = httpx.get(args.base_url + "/health", timeout=4.0).json()
    if health.get("status") != "ok":
        raise SystemExit(f"Gateway unhealthy: {health}")
    rng = random.Random(args.seed)
    arrivals: list[tuple[float, int, str, int, float]] = []
    cursor = 0.0
    seq = 0
    while cursor < args.duration_s:
        cursor += rng.expovariate(args.rate)
        if cursor >= args.duration_s:
            break
        workload = rng.choices([w for w, _ in WEIGHTS], weights=[w for _, w in WEIGHTS], k=1)[0]
        arrivals.append((cursor, seq, workload, seq, math.floor(cursor / args.bucket_s) * args.bucket_s))
        seq += 1
    print(
        f"starting sustained mixed load: duration={args.duration_s}s rate={args.rate} offered={len(arrivals)} root_start={time.perf_counter()}",
        flush=True,
    )
    # warmup outside the measured schedule
    run_request(args, -1.0, 99999, "short", 0, -1.0)
    root_start = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=64) as pool:
        futures = []
        for offset, s, workload, pidx, slot in arrivals:
            delay = root_start + offset - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            futures.append(pool.submit(run_request, args, offset, s, workload, pidx, slot))
        for future in as_completed(futures):
            results.append(future.result())
    root_end = time.perf_counter()
    results.sort(key=lambda r: r["seq"])
    offered = len(results)
    ok = [r for r in results if r["ok"]]
    rejected = [r for r in results if r["rejected_queue_full"]]
    other_errors = [r for r in results if not r["ok"] and not r["rejected_queue_full"]]
    ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
    e2es = [r["end_to_end_ms"] for r in ok]
    decode = [r["decode_tokens_per_s"] for r in ok if r.get("decode_tokens_per_s")]
    total_out = sum(r["completion_tokens"] for r in ok)
    wall = root_end - root_start
    summary = {
        "offered": offered,
        "answered": len(ok),
        "rejected_queue_full": len(rejected),
        "other_errors": len(other_errors),
        "offered_rate_per_s": args.rate,
        "achieved_offered_rate_per_s": round(offered / wall, 3),
        "answered_rate_per_s": round(len(ok) / wall, 3),
        "rejection_rate": round(len(rejected) / max(1, offered), 4),
        "total_output_tokens": total_out,
        "aggregate_output_tokens_per_s": round(total_out / wall, 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "ttft_p99_ms": round(percentile(ttfts, 99), 1),
        "end_to_end_p50_ms": round(percentile(e2es, 50), 1),
        "end_to_end_p95_ms": round(percentile(e2es, 95), 1),
        "end_to_end_p99_ms": round(percentile(e2es, 99), 1),
        "decode_tokens_per_s_p50": round(percentile(decode, 50), 2),
        "wall_s": round(wall, 2),
    }
    by_workload = {}
    for name in WORKLOADS:
        rows = [r for r in ok if r["workload"] == name]
        by_workload[name] = {
            "answered": len(rows),
            "ttft_p50_ms": round(
                percentile([r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None], 50), 1
            ),
            "ttft_p95_ms": round(
                percentile([r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None], 95), 1
            ),
            "end_to_end_p95_ms": round(percentile([r["end_to_end_ms"] for r in rows], 95), 1),
            "decode_tokens_per_s_p50": round(
                percentile([r["decode_tokens_per_s"] for r in rows if r.get("decode_tokens_per_s")], 50), 2
            ),
        }
    buckets = {}
    for r in results:
        key = int(r["schedule_slot"])
        bucket = buckets.setdefault(key, {"bucket_s": key, "offered": 0, "answered": 0, "rejected": 0})
        bucket["offered"] += 1
        bucket["answered"] += int(r["ok"])
        bucket["rejected"] += int(r["rejected_queue_full"])
    report = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "gateway_health": health,
            "seed": args.seed,
            "duration_s": args.duration_s,
            "arrival_process": "homogeneous Poisson",
            "arrival_rate": args.rate,
            "workload_mix": {"short": 0.40, "medium": 0.35, "long": 0.25},
            "max_tokens": {"short": 24, "medium": 64, "long": 128},
            "cache": "cold/cache-busted per request",
            "root_wall_s": round(wall, 2),
        },
        "summary": summary,
        "by_workload": by_workload,
        "buckets": [buckets[k] for k in sorted(buckets)],
        "records": results,
        "notes": [
            "Open-loop Poisson arrivals start on schedule regardless of completing requests.",
            "429 responses are intentional admission-control rejections and are excluded from latency percentiles.",
        ],
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = [
        "# Sustained mixed-workload benchmark",
        "",
        f"- Duration: {args.duration_s} s, Poisson offered rate {args.rate}/s, seed {args.seed}",
        "- Workloads: short(max24) 40% / medium(max64) 35% / long(max128) 25%; cold cache",
        f"- Offered: {offered}, answered: {len(ok)}, rejected429: {len(rejected)}, other errors: {len(other_errors)}",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key, value in summary.items():
        md.append(f"| {key} | {value} |")
    md += [
        "",
        "## By workload",
        "",
        "| Workload | Answered | TTFT p50 ms | TTFT p95 ms | End-to-end p95 ms | Decode tok/s p50 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in by_workload.items():
        md.append(
            f"| {name} | {row['answered']} | {row['ttft_p50_ms']} | {row['ttft_p95_ms']} | {row['end_to_end_p95_ms']} | {row['decode_tokens_per_s_p50']} |"
        )
    md += [
        "",
        "## Time buckets",
        "",
        "| Bucket start s | Offered | Answered | Rejected429 |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for b in report["buckets"]:
        md.append(f"| {b['bucket_s']} | {b['offered']} | {b['answered']} | {b['rejected']} |")
    Path(args.output_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("buckets", report["buckets"], flush=True)
    print("by_workload", json.dumps(by_workload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
