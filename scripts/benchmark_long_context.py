"""Sequential long-context validation for the Gateway streaming API."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
FILLER = "The quick brown fox jumps over the lazy dog. "


def one(args, target_tokens: int, rep: int, measured: bool) -> dict:
    filler = FILLER * max(1, math.ceil(target_tokens / 10))
    nonce = f"{target_tokens}-{rep}-{time.time_ns():x}"
    prompt = f"[long-context {nonce}] " + filler + " Reply with one short sentence confirming the number 7."
    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": "Answer directly and concisely."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 32,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = time.perf_counter()
    first = None
    completion_tokens = prompt_tokens = 0
    error = None
    try:
        with (
            httpx.Client(timeout=httpx.Timeout(args.timeout_s, connect=10.0)) as client,
            client.stream("POST", args.base_url + "/v1/chat/completions", json=payload) as response,
        ):
            if response.status_code != 200:
                response.read()
                error = f"HTTP {response.status_code}: {response.text[:250]}"
            else:
                for line in response.iter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    event = json.loads(data)
                    choices = event.get("choices") or []
                    if choices and (choices[0].get("delta") or {}).get("content") and first is None:
                        first = time.perf_counter()
                    usage = event.get("usage") or {}
                    if usage:
                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                        completion_tokens = int(usage.get("completion_tokens", completion_tokens))
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    ended = time.perf_counter()
    ttft_ms = round((first - started) * 1000, 1) if first else None
    return {
        "target_prompt_words": target_tokens,
        "rep": rep,
        "measured": measured,
        "ok": error is None and completion_tokens > 0,
        "error": error,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": ttft_ms,
        "end_to_end_ms": round((ended - started) * 1000, 1),
        "prompt_tokens_per_s": round(prompt_tokens / (first - started), 1)
        if first and first > started
        else None,
        "decode_tokens_per_s": round((completion_tokens - 1) / (ended - first), 2)
        if first and ended > first and completion_tokens > 1
        else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--targets", type=int, nargs="+", default=[512, 2048, 4096, 5600])
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--output-json", default=str(ROOT / "reports" / "long_context_benchmark.json"))
    parser.add_argument("--output-md", default=str(ROOT / "reports" / "long_context_benchmark.md"))
    args = parser.parse_args()
    args.base_url = args.base_url.rstrip("/")
    health = httpx.get(args.base_url + "/health", timeout=4.0).json()
    if health.get("status") != "ok":
        raise SystemExit(f"Gateway unhealthy: {health}")
    print("health", json.dumps(health)[:250], flush=True)
    warm = one(args, 256, 999, False)
    print(
        "warmup", warm["ok"], warm["end_to_end_ms"], "ms", warm["prompt_tokens"], "prompt tokens", flush=True
    )
    records = []
    for target in args.targets:
        for rep in range(args.reps):
            row = one(args, target, rep, True)
            records.append(row)
            print(
                f"[long] target={target} rep={rep} ok={row['ok']} prompt_tokens={row['prompt_tokens']} ttft_ms={row['ttft_ms']} e2e_ms={row['end_to_end_ms']} error={row['error']}",
                flush=True,
            )
    summary = []
    for target in args.targets:
        rows = [r for r in records if r["target_prompt_words"] == target and r["ok"]]
        if not rows:
            summary.append({"target_prompt_words": target, "ok": False, "requests": 0})
            continue
        summary.append(
            {
                "target_prompt_words": target,
                "requests": len(rows),
                "actual_prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for r in rows), 1),
                "ttft_ms_mean": round(statistics.mean(r["ttft_ms"] for r in rows), 1),
                "ttft_ms_p95": round(sorted(r["ttft_ms"] for r in rows)[-1], 1),
                "end_to_end_ms_mean": round(statistics.mean(r["end_to_end_ms"] for r in rows), 1),
                "prompt_tokens_per_s_mean": round(
                    statistics.mean(r["prompt_tokens_per_s"] for r in rows if r["prompt_tokens_per_s"]), 1
                ),
                "decode_tokens_per_s_mean": round(
                    statistics.mean(r["decode_tokens_per_s"] for r in rows if r["decode_tokens_per_s"]), 2
                ),
            }
        )
    report = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "gateway_health": health,
            "targets_prompt_word_count": args.targets,
            "reps": args.reps,
            "max_tokens": 32,
            "filler": FILLER,
            "method": "sequential unique cold-cache prompts, exact backend usage",
        },
        "summary": summary,
        "records": records,
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md = [
        "# Long-context validation",
        "",
        "- Sequential cold-cache streaming requests, max_tokens=32, exact backend usage.",
        "- Production profile: 4 slots, total context 24576, 6144 max context per slot.",
        "",
        "| Target words | Actual prompt tokens | TTFT mean | TTFT max | End-to-end mean | Prompt tok/s | Decode tok/s |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summary:
        if s.get("requests"):
            md.append(
                f"| {s['target_prompt_words']} | {s['actual_prompt_tokens_mean']} | {s['ttft_ms_mean']} ms | {s['ttft_ms_p95']} ms | {s['end_to_end_ms_mean']} ms | {s['prompt_tokens_per_s_mean']} | {s['decode_tokens_per_s_mean']} |"
            )
        else:
            md.append(f"| {s['target_prompt_words']} | failed | | | | | |")
    Path(args.output_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if all(r["ok"] for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
