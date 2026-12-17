"""Quality, latency, token, and cost summaries with bootstrap confidence intervals."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def bootstrap_accuracy_ci(correct: list[bool], *, samples: int = 2000, seed: int = 12345) -> list[float] | None:
    n = len(correct)
    if n == 0:
        return None
    array = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(samples, n))
    means = array[indices].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize_records(records: list[dict[str, Any]], *, bootstrap_samples: int = 2000, seed: int = 12345) -> dict[str, Any]:
    """Summarize evaluation records. Errors are counted as incorrect answers.

    Latency percentiles use end-to-end client measurements. Token/cost totals use the
    gateway's reported usage and cost metadata. Cost is an estimate from configured prices.
    """
    n = len(records)
    if n == 0:
        raise ValueError("Cannot summarize an empty result set")
    correct_flags = [bool(record.get("correct", False)) for record in records]
    correct_count = sum(correct_flags)
    errors = [record for record in records if record.get("error")]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_difficulty: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)
        by_difficulty[record["difficulty"]].append(record)

    def group_summary(group: list[dict[str, Any]]) -> dict[str, Any]:
        count = len(group)
        hits = sum(bool(record.get("correct")) for record in group)
        return {"n": count, "correct": hits, "accuracy": hits / count if count else None}

    latencies = [float(record["latency_ms"]) for record in records if record.get("latency_ms") is not None]
    backend_latencies = [
        float(record["gateway"]["backend_latency_ms"])
        for record in records
        if isinstance(record.get("gateway"), dict) and record["gateway"].get("backend_latency_ms") is not None
    ]
    prompt_tokens = sum(int((record.get("usage") or {}).get("prompt_tokens", 0)) for record in records)
    completion_tokens = sum(int((record.get("usage") or {}).get("completion_tokens", 0)) for record in records)
    cost_values = [
        float(record["gateway"].get("estimated_cost_usd", 0.0))
        for record in records
        if isinstance(record.get("gateway"), dict)
    ]
    # Requests that failed before producing gateway metadata still count in the per-1K denominator.
    total_cost = float(sum(cost_values))
    cost_basis = Counter(
        record["gateway"].get("cost_basis", "unpriced")
        for record in records
        if isinstance(record.get("gateway"), dict)
    )
    return {
        "n_items": n,
        "correct": correct_count,
        "accuracy": correct_count / n,
        "accuracy_ci95": bootstrap_accuracy_ci(correct_flags, samples=bootstrap_samples, seed=seed),
        "errors": len(errors),
        "error_rate": len(errors) / n,
        "per_category": {name: group_summary(group) for name, group in sorted(by_category.items())},
        "per_difficulty": {name: group_summary(group) for name, group in sorted(by_difficulty.items())},
        "latency_ms": {
            "mean": (sum(latencies) / len(latencies)) if latencies else None,
            "median": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
            "min": min(latencies) if latencies else None,
            "max": max(latencies) if latencies else None,
        },
        "backend_latency_ms": {
            "mean": (sum(backend_latencies) / len(backend_latencies)) if backend_latencies else None,
            "median": _percentile(backend_latencies, 50),
            "p95": _percentile(backend_latencies, 95),
        },
        "tokens": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "avg_prompt_tokens": prompt_tokens / n,
            "avg_completion_tokens": completion_tokens / n,
        },
        "estimated_cost": {
            "total_usd": total_cost,
            "per_1k_requests_usd": total_cost / n * 1000.0,
            "basis_counts": dict(cost_basis),
        },
        "measured_gpu_seconds_per_request": (sum(backend_latencies) / 1000.0 / len(backend_latencies)) if backend_latencies else None,
        "measured_gpu_seconds_per_1k_requests": (sum(backend_latencies) / 1000.0 / len(backend_latencies) * 1000.0) if backend_latencies else None,
        "served_models": dict(Counter(str(record.get("served_model")) for record in records)),
        "route_tiers": dict(Counter(str((record.get("gateway") or {}).get("tier", "unknown")) for record in records)),
        "cache_statuses": dict(Counter(str((record.get("gateway") or {}).get("cache", "unknown")) for record in records)),
    }
