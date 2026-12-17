"""Tests for load-test summaries and report generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_gateway.evaluation.report import generate_report
from llm_gateway.loadtest.runner import LoadSample, load_workload, summarize_level

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "artifacts" / "_unit_tmp"


def test_workload_file_is_balanced_and_nonempty():
    prompts = load_workload(ROOT / "eval" / "loadtest_prompts.jsonl")
    assert len(prompts) == 8
    assert len({item["id"] for item in prompts}) == 8
    assert all(item["prompt"].strip() for item in prompts)


def test_load_level_summary_metrics_cost_and_errors():
    samples = [
        LoadSample(2, 0, 0, "a", 200, True, 100.0, 95.0, 90.0, 10, 5, "qwen-small", None, 0.0),
        LoadSample(2, 0, 1, "b", 200, True, 200.0, 190.0, 180.0, 12, 7, "qwen-small", None, 0.2),
        LoadSample(2, 1, 2, "c", 200, True, 300.0, 290.0, 280.0, 14, 9, "qwen-small", None, 0.4),
        LoadSample(2, 1, 3, "d", 200, True, 400.0, 390.0, 380.0, 16, 11, "qwen-strong", None, 0.6),
        LoadSample(2, 1, 4, "e", 503, False, 50.0, None, None, 0, 0, None, "http_503:all_backends_failed", 0.8),
    ]
    summary = summarize_level(samples, wall_s=2.0, concurrency=2, duration_s=2.0)
    assert summary["requests_started"] == 5
    assert summary["successful_requests"] == 4
    assert summary["errors"] == 1
    assert summary["error_rate"] == pytest.approx(0.2)
    assert summary["throughput_rps"] == pytest.approx(2.0)
    assert summary["latency_ms"]["mean"] == pytest.approx(250.0)
    assert summary["latency_ms"]["p50"] == pytest.approx(250.0)
    assert summary["latency_ms"]["p95"] == pytest.approx(385.0)
    assert summary["latency_ms"]["max"] == 400.0
    assert summary["total_output_tokens"] == 32
    assert summary["total_prompt_tokens"] == 52
    assert summary["avg_output_tokens_per_success"] == pytest.approx(8.0)
    assert summary["output_tokens_per_second"] == pytest.approx(16.0)
    expected_mean_cost = sum([0.09, 0.18, 0.28, 0.38]) / 4 * 0.0000555556
    assert summary["estimated_gpu_cost_per_1k_requests_usd"] == pytest.approx(expected_mean_cost * 1000)
    assert summary["served_models"] == {"qwen-small": 3, "qwen-strong": 1}
    assert summary["errors_by_type"] == {"http_503:all_backends_failed": 1}


def test_load_level_summary_handles_no_successes():
    samples = [LoadSample(1, 0, 0, "a", None, False, 100.0, error="timeout")]
    summary = summarize_level(samples, wall_s=1.0, concurrency=1, duration_s=1.0)
    assert summary["successful_requests"] == 0
    assert summary["latency_ms"]["p95"] is None
    assert summary["throughput_rps"] == 0.0
    assert summary["avg_output_tokens_per_success"] is None
    assert summary["estimated_gpu_cost_per_1k_requests_usd"] is None


def _fake_summary(accuracy: float, per_category: dict[str, float], cost: float, backend_ms: float, served: dict[str, int]) -> dict:
    n = 100
    correct = int(round(accuracy * n))
    return {
        "n_items": n, "correct": correct, "accuracy": accuracy, "accuracy_ci95": [max(0.0, accuracy - 0.08), min(1.0, accuracy + 0.08)],
        "errors": 0, "error_rate": 0.0,
        "per_category": {name: {"n": 20, "correct": int(round(value * 20)), "accuracy": value} for name, value in per_category.items()},
        "per_difficulty": {"easy": {"n": 54, "correct": 40, "accuracy": 40 / 54}, "hard": {"n": 46, "correct": 20, "accuracy": 20 / 46}},
        "latency_ms": {"mean": backend_ms + 5, "median": backend_ms + 5, "p95": backend_ms + 10, "min": backend_ms, "max": backend_ms + 20},
        "backend_latency_ms": {"mean": backend_ms, "median": backend_ms, "p95": backend_ms + 5},
        "tokens": {"prompt_tokens": 8000, "completion_tokens": 2000, "total_tokens": 10000, "avg_prompt_tokens": 80.0, "avg_completion_tokens": 20.0},
        "estimated_cost": {"total_usd": cost * n / 1000, "per_1k_requests_usd": cost, "basis_counts": {"compute_time": n}},
        "measured_gpu_seconds_per_request": backend_ms / 1000, "measured_gpu_seconds_per_1k_requests": backend_ms,
        "served_models": served, "route_tiers": {tier: count for tier, count in served.items() if tier in {"small", "strong"}}, "cache_statuses": {"bypass": n},
    }


def test_report_generator_renders_cpu_fallback_banner_tables_and_inline_charts():
    run = WORK / "report_run"
    summaries = run / "summaries"
    summaries.mkdir(parents=True, exist_ok=True)
    categories = {"extraction": 0.9, "classification": 0.8, "grounded_qa": 0.7, "math": 0.6, "code": 0.5}
    datasets = {
        "dev_small": _fake_summary(0.5, categories, 0.05, 900.0, {"qwen-small": 100}),
        "dev_strong": _fake_summary(0.8, categories, 0.15, 3000.0, {"qwen-strong": 100}),
        "test_small": _fake_summary(0.5, categories, 0.05, 900.0, {"qwen-small": 100}),
        "test_strong": _fake_summary(0.8, categories, 0.15, 3000.0, {"qwen-strong": 100}),
        "test_rules": _fake_summary(0.78, categories, 0.08, 1500.0, {"qwen-small": 30, "qwen-strong": 70}),
    }
    for name, payload in datasets.items():
        (summaries / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
    metadata = {"execution_mode": "cpu_fallback", "simulated": False, "generated_at_utc": "2026-01-01T00:00:00+00:00", "hardware": {"gpu_name": "Test GPU", "gpu_memory_total_gib": 16.0, "torch_version": "test", "hip_version": "test"}, "engine": {"load_seconds": 10.0}}
    (run / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    paths = generate_report(run_dir=run, config_path=ROOT / "configs" / "amd.rocm.yaml", router_report_path=None, artifact_path=None)
    markdown = Path(paths["markdown"]).read_text(encoding="utf-8")
    html_text = Path(paths["html"]).read_text(encoding="utf-8")
    assert "CPU FALLBACK RUN" in markdown
    assert "not Radeon GPU performance" in markdown
    assert "Rule-based router (default)" in markdown
    assert "78.0%" in markdown
    assert "data:image/svg+xml;base64," in html_text
    assert "<table>" in html_text
    assert Path(paths["accuracy_vs_cost"]).exists()
    assert Path(paths["accuracy_by_category"]).exists()
    assert "79.0%" not in markdown  # no invented metrics


def test_loadtest_cli_awaits_async_runner(monkeypatch):
    import asyncio

    from llm_gateway.loadtest import runner

    called = {}

    async def fake_run_load_test(**kwargs):
        called.update(kwargs)
        return {"levels": [], "model": kwargs["model"]}

    monkeypatch.setattr(runner, "run_load_test", fake_run_load_test)
    exit_code = runner.main([
        "--model", "small", "--output", "unused.json", "--concurrency", "1,4", "--duration", "3",
    ])
    assert exit_code == 0
    assert called["model"] == "small"
    assert called["concurrency_levels"] == [1, 4]
    assert called["duration_s"] == 3.0
    assert asyncio.iscoroutinefunction(fake_run_load_test)
