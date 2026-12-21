"""Benchmark streaming chat serving through the local Gateway.

Measures cold, unique prompts (cache-busted with a nonce) at multiple concurrency levels.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = [
    "Explain in about 100 words how a local LLM inference gateway routes requests between models.",
    "Describe in about 100 words why a KV cache matters for autoregressive transformer inference.",
    "In about 100 words, explain the difference between time to first token and tokens per second.",
    "Give a roughly 100-word explanation of why concurrency tests are important for an inference server.",
    "In about 100 words, explain what quantization does to a large language model's weights.",
]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(pct / 100.0 * len(ordered)) - 1))
    return ordered[index]


def summarize(records: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    ok = [r for r in records if r["ok"]]
    latencies = [r["end_to_end_ms"] for r in ok]
    ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
    decode = [r["decode_tokens_per_s"] for r in ok if r.get("decode_tokens_per_s")]
    total_out = sum(r.get("completion_tokens", 0) for r in ok)
    total_prompt = sum(r.get("prompt_tokens", 0) for r in ok)
    return {
        "requests": len(records), "success": len(ok), "errors": len(records) - len(ok),
        "rejected_queue_full": sum(1 for r in records if "HTTP 429" in str(r.get("error"))),
        "usage_estimated_requests": sum(1 for r in ok if r.get("usage_estimated")),
        "wall_s": round(wall_s, 3), "ttft_p50_ms": round(percentile(ttfts, 50), 1), "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "end_to_end_p50_ms": round(percentile(latencies, 50), 1), "end_to_end_p95_ms": round(percentile(latencies, 95), 1),
        "end_to_end_mean_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "decode_tokens_per_s_p50": round(percentile(decode, 50), 2),
        "total_output_tokens": total_out, "total_prompt_tokens": total_prompt,
        "aggregate_output_tokens_per_s": round(total_out / wall_s, 2) if wall_s else 0.0,
        "requests_per_s": round(len(ok) / wall_s, 3) if wall_s else 0.0,
    }


def stream_request(args: argparse.Namespace, level: int, index: int) -> dict[str, Any]:
    nonce = f"{level}-{index}-{time.time_ns():x}"
    prompt = f"[request {nonce}] {PROMPTS[index % len(PROMPTS)]}"
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "You are a concise technical writer. Answer directly with a short paragraph."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": args.max_tokens, "temperature": 0.0, "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    first_token_at: float | None = None
    completion_tokens = prompt_tokens = 0
    usage_estimated: bool | None = None
    pieces = 0
    finish_reason = None
    error = None
    try:
        timeout = httpx.Timeout(args.timeout_s, connect=10.0)
        with httpx.Client(timeout=timeout) as client, client.stream("POST", args.base_url + "/v1/chat/completions", json=payload) as response:
            if response.status_code != 200:
                response.read()
                error = f"HTTP {response.status_code}: {response.text[:300]}"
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
                        if delta.get("content"):
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            pieces += 1
                        finish_reason = choices[0].get("finish_reason") or finish_reason
                    usage = event.get("usage") or {}
                    if usage:
                        completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                    gateway_meta = event.get("gateway") or {}
                    if "usage_estimated" in gateway_meta:
                        usage_estimated = bool(gateway_meta["usage_estimated"])
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    ended = time.perf_counter()
    ttft_ms = round((first_token_at - started) * 1000, 1) if first_token_at else None
    decode_tps = None
    if first_token_at and ended > first_token_at and completion_tokens > 1:
        decode_tps = round((completion_tokens - 1) / (ended - first_token_at), 2)
    return {"concurrency": level, "index": index, "ok": error is None and completion_tokens > 0, "error": error,
            "ttft_ms": ttft_ms, "end_to_end_ms": round((ended - started) * 1000, 1),
            "completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens, "stream_content_chunks": pieces,
            "decode_tokens_per_s": decode_tps, "finish_reason": finish_reason, "usage_estimated": usage_estimated}


def read_optional_json(url: str) -> dict[str, Any]:
    try:
        response = httpx.get(url, timeout=4.0)
        response.raise_for_status()
        return response.json()
    except Exception:  # noqa: BLE001
        return {}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--samples", type=int, default=4, help="minimum requests per level; max(level, samples) are sent")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--backend-props-url", default="http://127.0.0.1:8003/props")
    parser.add_argument("--output-json", default=str(ROOT / "reports" / "serving_benchmark.json"))
    parser.add_argument("--output-md", default=str(ROOT / "reports" / "serving_benchmark.md"))
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    health = read_optional_json(args.base_url + "/health")
    if health.get("status") != "ok":
        raise SystemExit(f"Gateway is not healthy at {args.base_url}: {health}")
    models = read_optional_json(args.base_url + "/v1/models")
    props = read_optional_json(args.backend_props_url)
    if not props:
        props = read_optional_json(args.base_url + "/props")
    gpu = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu = {"name": torch.cuda.get_device_name(0), "total_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)}
    except Exception:  # noqa: BLE001
        pass
    try:
        import psutil
        memory_gb = round(psutil.virtual_memory().total / 1024**3, 1)
    except Exception:  # noqa: BLE001
        memory_gb = None
    metadata = {"timestamp_utc": datetime.now(UTC).isoformat(), "gateway_commit": git_commit(), "host": platform.node(),
                "platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count(),
                "system_memory_gb": memory_gb, "gpu": gpu, "gateway_health": health, "models": models.get("data", []),
                "backend_props": {k: props.get(k) for k in ("model_alias", "model_ftype", "n_ctx", "total_slots", "endpoint_metrics") if k in props},
                "request": {"model": args.model, "max_tokens": args.max_tokens, "temperature": 0.0, "stream": True,
                            "stream_options": {"include_usage": True}, "cache": "cold/cache-busted per request"}}
    print("metadata", json.dumps(metadata, ensure_ascii=False), flush=True)
    for w in range(args.warmups):
        warm = stream_request(args, 0, 1000 + w)
        print("warmup", w + 1, warm["ok"], warm["end_to_end_ms"], "ms", warm["completion_tokens"], "tokens", flush=True)
    levels: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    for level in args.concurrency:
        count = max(level, args.samples)
        wall_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=level) as pool:
            records = list(pool.map(lambda i, lv=level: stream_request(args, lv, i), range(count)))
        wall_s = time.perf_counter() - wall_start
        summary = {"concurrency": level, **summarize(records, wall_s)}
        if level == 1 and summary["aggregate_output_tokens_per_s"]:
            baseline = summary["aggregate_output_tokens_per_s"]
        summary["throughput_vs_c1"] = round(summary["aggregate_output_tokens_per_s"] / baseline, 3) if "baseline" in locals() else 1.0
        levels.append(summary)
        all_records.extend(records)
        print(json.dumps(summary), flush=True)
    report = {"metadata": metadata, "levels": levels, "records": all_records,
              "notes": ["Cold-cache streaming requests; each prompt has a unique nonce.", "Latency is measured client-side at the Gateway API.",
                        "decode_tokens_per_s = (completion_tokens - 1) / (end_of_stream - first_content_token)."]}
    out = Path(args.output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = ["# Gateway Serving Benchmark", "", f"- Timestamp: {metadata['timestamp_utc']}", f"- Gateway commit: {metadata['gateway_commit']}",
             f"- GPU: {gpu}", f"- Backend: {metadata['backend_props']}", f"- Model: {args.model}, max_tokens={args.max_tokens}, cold cache, streaming with usage", "",
             "| Concurrency | Success | Rejected 429 | TTFT p50 | TTFT p95 | End-to-end p50 | End-to-end p95 | Decode tok/s p50 | Aggregate tok/s | Req/s |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in levels:
        lines.append(f"| {row['concurrency']} | {row['success']}/{row['requests']} | {row.get('rejected_queue_full', 0)} | {row['ttft_p50_ms']:.1f} ms | {row['ttft_p95_ms']:.1f} ms | {row['end_to_end_p50_ms']:.1f} ms | {row['end_to_end_p95_ms']:.1f} ms | {row['decode_tokens_per_s_p50']:.2f} | {row['aggregate_output_tokens_per_s']:.2f} | {row['requests_per_s']:.3f} |")
    lines += ["", "All latencies include Gateway overhead. Prompts are unique per request, so the response cache is bypassed on purpose."]
    Path(args.output_md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out, args.output_md)
    return 0 if all(row["errors"] == row.get("rejected_queue_full", 0) for row in levels) else 1


if __name__ == "__main__":
    raise SystemExit(main())
