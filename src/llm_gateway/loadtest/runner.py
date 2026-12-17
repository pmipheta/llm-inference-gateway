"""Asyncio closed-loop load tests with latency, throughput, and cost summaries."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(slots=True)
class LoadSample:
    level_concurrency: int
    worker: int
    request_index: int
    workload_id: str
    status_code: int | None
    success: bool
    latency_ms: float
    gateway_latency_ms: float | None = None
    backend_latency_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    served_model: str | None = None
    error: str | None = None
    started_offset_s: float = 0.0


def load_workload(path: str | Path) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                entry = json.loads(line)
                if not entry.get("id") or not entry.get("prompt"):
                    raise ValueError("Each workload line needs id and prompt")
                items.append({"id": str(entry["id"]), "prompt": str(entry["prompt"])})
    if not items:
        raise ValueError("Workload is empty")
    return items


def summarize_level(samples: list[LoadSample], *, wall_s: float, concurrency: int, duration_s: float) -> dict[str, Any]:
    successful = [sample for sample in samples if sample.success]
    latencies = [sample.latency_ms for sample in successful]
    all_latencies = [sample.latency_ms for sample in samples]
    output_tokens = sum(sample.completion_tokens for sample in successful)
    prompt_tokens = sum(sample.prompt_tokens for sample in successful)
    costs = [
        (sample.backend_latency_ms or 0.0) / 1000.0 * 0.0000555556
        for sample in successful
        if sample.backend_latency_ms is not None
    ]
    # Cost uses the same explicit $0.20/GPU-hour assumption as the AMD configs; report labels it as an estimate.
    # For non-AMD targets, cost is derived only as a rough gateway-time proxy and should not be used for hosted APIs.
    latency_summary: dict[str, float | None] = {"mean": None, "p50": None, "p95": None, "p99": None, "max": None, "min": None}
    if latencies:
        array = np.asarray(latencies, dtype=float)
        latency_summary = {
            "mean": float(array.mean()),
            "min": float(array.min()),
            "p50": float(np.percentile(array, 50)),
            "p95": float(np.percentile(array, 95)),
            "p99": float(np.percentile(array, 99)),
            "max": float(array.max()),
        }
    error_messages = Counter(sample.error or f"http_{sample.status_code}" for sample in samples if not sample.success)
    return {
        "concurrency": concurrency,
        "target_duration_s": duration_s,
        "wall_s": round(wall_s, 4),
        "requests_started": len(samples),
        "successful_requests": len(successful),
        "errors": len(samples) - len(successful),
        "error_rate": (len(samples) - len(successful)) / len(samples) if samples else None,
        "throughput_rps": len(successful) / wall_s if wall_s > 0 else None,
        "latency_ms": latency_summary,
        "all_attempt_latency_ms": {"mean": (sum(all_latencies) / len(all_latencies)) if all_latencies else None},
        "output_tokens_per_second": output_tokens / wall_s if wall_s > 0 else None,
        "total_output_tokens": output_tokens,
        "total_prompt_tokens": prompt_tokens,
        "avg_output_tokens_per_success": (output_tokens / len(successful)) if successful else None,
        "estimated_gpu_cost_per_1k_requests_usd": (sum(costs) / len(costs) * 1000.0) if costs else None,
        "served_models": dict(Counter(sample.served_model for sample in successful if sample.served_model)),
        "errors_by_type": dict(error_messages),
    }


async def _run_level(
    client: httpx.AsyncClient,
    *,
    url: str,
    model: str,
    workload: list[dict[str, str]],
    concurrency: int,
    duration_s: float,
    max_tokens: int,
    api_key: str | None,
    run_label: str,
    timeout_s: float,
) -> tuple[list[LoadSample], float]:
    counter = {"next": 0}
    samples: list[LoadSample] = []

    def take_prompt() -> tuple[int, dict[str, str]]:
        index = counter["next"]
        counter["next"] += 1
        return index, workload[index % len(workload)]

    async def worker(worker_id: int) -> None:
        while True:
            now = time.perf_counter()
            if now >= deadline:
                return
            request_index, prompt = take_prompt()
            started = time.perf_counter()
            headers = {
                "x-gateway-no-cache": "true",
                "x-request-id": f"load-{run_label}-{concurrency}-{worker_id}-{request_index}"[:64],
            }
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt["prompt"]}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": False,
            }
            status_code: int | None = None
            success = False
            error: str | None = None
            gateway_latency = backend_latency = None
            prompt_tokens = completion_tokens = 0
            served_model = None
            try:
                response = await client.post(url, json=payload, headers=headers)
                status_code = response.status_code
                if status_code == 200:
                    data = response.json()
                    success = isinstance(data.get("choices"), list) and len(data["choices"]) > 0
                    served_model = data.get("model")
                    usage = data.get("usage") or {}
                    prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
                    completion_tokens = int(usage.get("completion_tokens", 0) or 0)
                    meta = data.get("gateway") or {}
                    gateway_latency = meta.get("latency_ms")
                    backend_latency = meta.get("backend_latency_ms")
                    if not success:
                        error = "invalid_response"
                else:
                    try:
                        body = response.json()
                        error = f"http_{status_code}:{body.get('error', {}).get('code', 'unknown')}"
                    except Exception:
                        error = f"http_{status_code}"
            except httpx.TimeoutException:
                error = "timeout"
            except httpx.HTTPError as exc:
                error = f"transport:{type(exc).__name__}"
            finished = time.perf_counter()
            samples.append(
                LoadSample(
                    level_concurrency=concurrency,
                    worker=worker_id,
                    request_index=request_index,
                    workload_id=prompt["id"],
                    status_code=status_code,
                    success=success,
                    latency_ms=round((finished - started) * 1000.0, 3),
                    gateway_latency_ms=float(gateway_latency) if gateway_latency is not None else None,
                    backend_latency_ms=float(backend_latency) if backend_latency is not None else None,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    served_model=served_model,
                    error=error,
                    started_offset_s=round(started - level_started, 4),
                )
            )

    level_started = time.perf_counter()
    deadline = level_started + duration_s
    tasks = [asyncio.create_task(worker(index)) for index in range(concurrency)]
    await asyncio.gather(*tasks)
    wall_s = time.perf_counter() - level_started
    return samples, wall_s


async def run_load_test(
    *,
    gateway_url: str,
    model: str,
    workload_path: str | Path,
    concurrency_levels: list[int],
    duration_s: float = 15.0,
    max_tokens: int = 96,
    timeout_s: float = 180.0,
    api_key: str | None = None,
    warmup_requests: int = 2,
    output_path: str | Path | None = None,
    run_label: str | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    if not concurrency_levels or any(level < 1 for level in concurrency_levels):
        raise ValueError("concurrency levels must be positive integers")
    if duration_s <= 0 or max_tokens < 1:
        raise ValueError("duration_s and max_tokens must be positive")
    workload = load_workload(workload_path)
    base = gateway_url.rstrip("/")
    url = base + "/v1/chat/completions"
    run_label = run_label or uuid.uuid4().hex[:8]
    limits = httpx.Limits(max_connections=max(concurrency_levels) + 8, max_keepalive_connections=max(concurrency_levels) + 4)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    results: list[tuple[list[LoadSample], float, int]] = []
    started_at = utc_now()
    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=10.0), limits=limits, headers=headers) as client:
        health: dict[str, Any] = {}
        try:
            health = (await client.get(base + "/health")).json()
        except Exception as exc:
            health = {"error": type(exc).__name__}
        # Warm up weights/caches, but exclude warmup samples from measurements.
        warmup_prompt = workload[0]
        for index in range(max(0, warmup_requests)):
            try:
                await client.post(
                    url,
                    json={"model": model, "messages": [{"role": "user", "content": warmup_prompt["prompt"]}], "temperature": 0.0, "max_tokens": min(16, max_tokens), "stream": False},
                    headers={"x-gateway-no-cache": "true", "x-request-id": f"warm-{run_label}-{index}"},
                )
            except httpx.HTTPError:
                pass
        for concurrency in concurrency_levels:
            if progress:
                print(f"[load:{model}] concurrency={concurrency} duration={duration_s}s", flush=True)
            samples, wall_s = await _run_level(
                client, url=url, model=model, workload=workload, concurrency=concurrency,
                duration_s=duration_s, max_tokens=max_tokens, api_key=api_key, run_label=run_label,
                timeout_s=timeout_s,
            )
            results.append((samples, wall_s, concurrency))
            if progress:
                summary = summarize_level(samples, wall_s=wall_s, concurrency=concurrency, duration_s=duration_s)
                print(
                    f"  requests={summary['requests_started']} ok={summary['successful_requests']} "
                    f"rps={summary['throughput_rps']:.3f} p50={summary['latency_ms']['p50']:.1f}ms "
                    f"p95={summary['latency_ms']['p95']:.1f}ms out_tok_s={summary['output_tokens_per_second']:.2f}",
                    flush=True,
                )
    levels = [summarize_level(samples, wall_s=wall_s, concurrency=concurrency, duration_s=duration_s) for samples, wall_s, concurrency in results]
    result = {
        "run_label": run_label,
        "model": model,
        "gateway_url": base,
        "workload_path": str(workload_path),
        "workload_size": len(workload),
        "max_tokens": max_tokens,
        "concurrency_levels": concurrency_levels,
        "duration_s_per_level": duration_s,
        "warmup_requests": warmup_requests,
        "started_at": started_at,
        "completed_at": utc_now(),
        "total_wall_s": round(time.perf_counter() - started, 3),
        "gateway_health": health,
        "latency_definition": "Client-side wall time per HTTP request; each worker sends its next request only after the previous response completes (closed-loop).",
        "cost_definition": "Estimated at 0.0000555556 USD per backend wall second (assumed $0.20/GPU-hour). Not a bill. For local self-hosted ROCm runs only.",
        "levels": levels,
        "samples": [asdict(sample) for samples, _, _ in results for sample in samples],
    }
    if output_path:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Closed-loop load test for the LLM inference gateway.")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="small")
    parser.add_argument("--workload", default="eval/loadtest_prompts.jsonl")
    parser.add_argument("--concurrency", default="1,2,4,8", help="Comma-separated concurrency levels.")
    parser.add_argument("--duration", type=float, default=15.0, help="Seconds per level.")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--timeout-s", type=float, default=180.0)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--warmup-requests", type=int, default=2)
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", default=None)
    args = parser.parse_args(argv)
    levels = [int(part.strip()) for part in args.concurrency.split(",") if part.strip()]
    result = asyncio.run(
        run_load_test(
            gateway_url=args.gateway_url, model=args.model, workload_path=args.workload,
            concurrency_levels=levels, duration_s=args.duration, max_tokens=args.max_tokens,
            timeout_s=args.timeout_s, api_key=args.api_key, warmup_requests=args.warmup_requests,
            output_path=args.output, run_label=args.label,
        )
    )
    print(json.dumps({"levels": result["levels"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
