"""Sequential black-box evaluation runner for the gateway.

Usage:
  python -m llm_gateway.evaluation.harness --gateway-url http://127.0.0.1:8000 \
      --dataset eval/datasets/dev.jsonl --model small --label dev_small \
      --output reports/amd_rocm/results/dev_small.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from .dataset import load_jsonl
from .graders import grade_response
from .metrics import summarize_records


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _error_text(response: httpx.Response) -> str:
    try:
        body = response.json()
        error = body.get("error", {})
        return f"http_{response.status_code}:{error.get('code', 'unknown')}"
    except Exception:
        return f"http_{response.status_code}"


def evaluate_item(
    item: dict[str, Any],
    *,
    base_url: str,
    model: str,
    run_label: str,
    api_key: str | None = None,
    timeout_s: float = 240.0,
    max_attempts: int = 3,
    retry_backoff_s: float = 1.0,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Send one item through the gateway and grade the returned text."""
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0))
    headers = {
        "x-gateway-no-cache": "true",
        "x-request-id": f"eval-{run_label}-{item['id']}",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": item["messages"],
        "temperature": 0.0,
        "max_tokens": int(item["max_tokens"]),
        "stream": False,
    }
    url = base_url.rstrip("/") + "/v1/chat/completions"
    error: str | None = None
    attempts = 0
    response: httpx.Response | None = None
    latency_s = 0.0
    try:
        for attempt in range(max_attempts):
            attempts += 1
            started = time.perf_counter()
            try:
                response = client.post(url, json=payload, headers=headers)
                latency_s = time.perf_counter() - started
            except httpx.HTTPError as exc:
                latency_s = time.perf_counter() - started
                error = f"transport:{type(exc).__name__}"
                response = None
                if attempt + 1 < max_attempts:
                    time.sleep(retry_backoff_s * (2**attempt))
                    continue
                break
            if response.status_code == 200:
                error = None
                break
            error = _error_text(response)
            if response.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_attempts:
                time.sleep(retry_backoff_s * (2**attempt))
                continue
            break
    finally:
        if owns_client:
            client.close()

    base_record: dict[str, Any] = {
        "id": item["id"],
        "split": item["split"],
        "category": item["category"],
        "difficulty": item["difficulty"],
        "template": item.get("template", ""),
        "grader": item["grader"],
        "expected": item["expected"],
        "requested_model": model,
        "attempts": attempts,
        "latency_ms": round(latency_s * 1000.0, 3),
        "http_status": response.status_code if response is not None else None,
        "timestamp": utc_now(),
    }
    if error is not None or response is None:
        return {
            **base_record,
            "served_model": None,
            "response_text": "",
            "usage": {},
            "gateway": {},
            "finish_reason": None,
            "correct": False,
            "score": 0.0,
            "grade_detail": "request_failed",
            "grade_parsed": None,
            "format_ok": False,
            "error": error or "request_failed",
        }
    try:
        data = response.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str):
            raise TypeError("assistant content is not a string")
    except Exception as exc:
        return {
            **base_record,
            "served_model": None,
            "response_text": "",
            "usage": {},
            "gateway": {},
            "finish_reason": None,
            "correct": False,
            "score": 0.0,
            "grade_detail": "invalid_gateway_response",
            "grade_parsed": None,
            "format_ok": False,
            "error": f"invalid_response:{type(exc).__name__}",
        }
    grade = grade_response(item, content)
    return {
        **base_record,
        "served_model": data.get("model"),
        "response_text": content,
        "usage": data.get("usage", {}),
        "gateway": data.get("gateway", {}),
        "finish_reason": choice.get("finish_reason"),
        "correct": grade.correct,
        "score": 1.0 if grade.correct else 0.0,
        "grade_detail": grade.detail,
        "grade_parsed": grade.parsed,
        "format_ok": grade.format_ok,
        "error": None,
    }


def _read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # A crash can leave the final line incomplete; completed lines are still reusable.
                continue
    return records


def run_evaluation(
    *,
    gateway_url: str,
    dataset_path: str | Path,
    model: str,
    label: str,
    output_path: str | Path,
    summary_path: str | Path | None = None,
    api_key: str | None = None,
    limit: int | None = None,
    timeout_s: float = 240.0,
    max_attempts: int = 3,
    retry_backoff_s: float = 1.0,
    resume: bool = False,
    progress_every: int = 10,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    items = load_jsonl(dataset_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        items = items[:limit]
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_file = Path(summary_path) if summary_path else output.with_name(output.stem + ".summary.json")
    summary_file.parent.mkdir(parents=True, exist_ok=True)

    completed_ids: set[str] = set()
    mode = "w"
    if resume and output.exists():
        completed_ids = {record["id"] for record in _read_jsonl_records(output)}
        mode = "a"

    started_at = utc_now()
    started = time.perf_counter()
    owns_client = client is None
    if client is None:
        client = httpx.Client(timeout=httpx.Timeout(timeout_s, connect=10.0))
    try:
        with open(output, mode, encoding="utf-8", newline="\n") as handle:
            done_now = 0
            for index, item in enumerate(items, start=1):
                if item["id"] in completed_ids:
                    continue
                record = evaluate_item(
                    item, base_url=gateway_url, model=model, run_label=label, api_key=api_key,
                    timeout_s=timeout_s, max_attempts=max_attempts, retry_backoff_s=retry_backoff_s,
                    client=client,
                )
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                done_now += 1
                if done_now % progress_every == 0 or index == len(items):
                    print(
                        f"[{label}] {index}/{len(items)} last={item['id']} "
                        f"correct={record['correct']} latency_ms={record['latency_ms']} error={record['error']}",
                        file=sys.stderr, flush=True,
                    )
    finally:
        if owns_client:
            client.close()

    records = _read_jsonl_records(output)
    wanted_ids = {item["id"] for item in items}
    records = [record for record in records if record["id"] in wanted_ids]
    summary = summarize_records(records)
    summary.update(
        {
            "label": label,
            "requested_model": model,
            "dataset": str(dataset_path),
            "dataset_sha256": hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
            "gateway_url": gateway_url,
            "started_at": started_at,
            "completed_at": utc_now(),
            "wall_seconds_including_retries": round(time.perf_counter() - started, 3),
        }
    )
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the LLM gateway evaluation harness against a live gateway.")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True, help="small, medium, strong, auto, route:rules, route:always_medium, ...")
    parser.add_argument("--label", required=True, help="Short label used in output file names and logs.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout-s", type=float, default=240.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--retry-backoff-s", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    summary = run_evaluation(
        gateway_url=args.gateway_url, dataset_path=args.dataset, model=args.model, label=args.label,
        output_path=args.output, summary_path=args.summary, api_key=args.api_key, limit=args.limit,
        timeout_s=args.timeout_s, max_attempts=args.max_attempts, retry_backoff_s=args.retry_backoff_s,
        resume=args.resume,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
