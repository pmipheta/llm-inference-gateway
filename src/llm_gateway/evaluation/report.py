"""Generate a Markdown report, self-contained HTML report, and SVG charts from measured runs.

Usage:
  python -m llm_gateway.evaluation.report --run-dir reports/amd_rocm
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

POLICY_ORDER = ["small", "medium", "strong", "rules", "learned"]
POLICY_NAMES = {
    "small": "Always small",
    "medium": "Always medium",
    "strong": "Always strong",
    "rules": "Rule-based router",
    "learned": "Learned router",
}
POLICY_COLORS = {"small": "#2563eb", "medium": "#7c3aed", "strong": "#dc2626", "rules": "#059669", "learned": "#d97706"}
FENCE = chr(96) * 3


def _load_json(path: str | Path | None, default: Any = None) -> Any:
    if path is None:
        return default
    file = Path(path)
    if not file.exists():
        return default
    return json.loads(file.read_text(encoding="utf-8"))


def _pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value < 0.01:
        return f"${value:.5f}"
    return f"${value:.4f}"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.1f} ms"


def _signed_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    if abs(value) < 5e-5:
        return "0.0%"
    return f"{value * 100:+.1f}%"


CATEGORY_LABELS = {
    "extraction": "Extraction",
    "classification": "Classification",
    "grounded_qa": "Grounded QA",
    "math": "Math",
    "code": "Code tracing",
}


def _category_label(category: str) -> str:
    return CATEGORY_LABELS.get(category, category.replace("_", " ").title())


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def _short_policy(name: str) -> str:
    return POLICY_NAMES.get(name, name.replace("_", " ").title())


def _ci_text(summary: dict[str, Any]) -> str:
    ci = summary.get("accuracy_ci95")
    if not ci:
        return _pct(summary.get("accuracy"))
    return f"{_pct(summary.get('accuracy'))} [{_pct(ci[0])}, {_pct(ci[1])}]"


def _served_text(summary: dict[str, Any]) -> str:
    return ", ".join(f"{model}: {count}" for model, count in (summary.get("served_models") or {}).items()) or "n/a"


def _derive(summary: dict[str, Any], strong: dict[str, Any] | None) -> dict[str, Any]:
    accuracy = summary.get("accuracy")
    cost = summary.get("estimated_cost", {}).get("per_1k_requests_usd")
    backend_ms = summary.get("backend_latency_ms", {}).get("mean")
    strong_acc = strong.get("accuracy") if strong else None
    strong_cost = strong.get("estimated_cost", {}).get("per_1k_requests_usd") if strong else None
    strong_ms = strong.get("backend_latency_ms", {}).get("mean") if strong else None
    return {
        "retention": (accuracy / strong_acc) if (accuracy is not None and strong_acc) else None,
        "cost_reduction": (1.0 - cost / strong_cost) if (cost is not None and strong_cost) else None,
        "latency_reduction": (1.0 - backend_ms / strong_ms) if (backend_ms is not None and strong_ms) else None,
    }


def _cost_change_phrase(reduction: float | None) -> str:
    if reduction is None:
        return "changed estimated compute cost by an unknown amount"
    if reduction >= 0:
        return f"reduced estimated GPU compute cost by {_pct(reduction)}"
    return f"increased estimated GPU compute cost by {_pct(abs(reduction))}"


def _bar_chart(summary_rows: list[tuple[str, dict[str, Any]]], out_path: Path) -> None:
    labels = [_short_policy(name) for name, _ in summary_rows]
    values = [(summary.get("accuracy") or 0.0) * 100 for _, summary in summary_rows]
    colors = [POLICY_COLORS.get(name, "#64748b") for name, _ in summary_rows]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    bars = ax.bar(labels, values, color=colors, width=0.62)
    for bar, value in zip(bars, values, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, f"{value:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Task accuracy (%)")
    ax.set_title("Held-out quality by policy (100 prompts)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def _scatter_chart(summary_rows: list[tuple[str, dict[str, Any]]], out_path: Path, *, cost_label: str) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for name, summary in summary_rows:
        accuracy = (summary.get("accuracy") or 0.0) * 100
        cost = summary.get("estimated_cost", {}).get("per_1k_requests_usd") or 0.0
        ci = summary.get("accuracy_ci95")
        yerr = None
        if ci:
            yerr = [[max(0.0, accuracy - ci[0] * 100)], [max(0.0, ci[1] * 100 - accuracy)]]
        ax.errorbar(cost, accuracy, yerr=yerr, fmt="o", capsize=4, markersize=9, color=POLICY_COLORS.get(name, "#64748b"), label=_short_policy(name))
        ax.annotate(f" {_short_policy(name)}", (cost, accuracy), textcoords="offset points", xytext=(7, 5), fontsize=9)
    ax.set_xlabel(cost_label)
    ax.set_ylabel("Held-out task accuracy (%)")
    ax.set_title("Quality vs estimated compute cost on held-out test split")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    all_costs = [(s.get("estimated_cost", {}).get("per_1k_requests_usd") or 0.0) for _, s in summary_rows]
    if all_costs and max(all_costs) > min(all_costs):
        span = max(all_costs) - min(all_costs)
        ax.set_xlim(min(all_costs) - span * 0.18, max(all_costs) + span * 0.22)
    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def _category_chart(summary_rows: list[tuple[str, dict[str, Any]]], categories: list[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    width = 0.8 / max(1, len(summary_rows))
    x = np.arange(len(categories))
    for index, (name, summary) in enumerate(summary_rows):
        values = [(summary.get("per_category", {}).get(category, {}).get("accuracy") or 0.0) * 100 for category in categories]
        offsets = x - 0.4 + width / 2 + index * width
        ax.bar(offsets, values, width=width, color=POLICY_COLORS.get(name, "#64748b"), label=_short_policy(name))
    ax.set_xticks(x, [_category_label(category) for category in categories])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Held-out accuracy by category (20 prompts per category)")
    ax.legend(frameon=False, ncol=min(4, len(summary_rows)), fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def _load_chart(load_results: list[dict[str, Any]], out_path: Path, *, metric: str) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    colors = {"small": "#2563eb", "medium": "#7c3aed", "strong": "#dc2626", "rules": "#059669", "learned": "#d97706"}
    for result in load_results:
        label = str(result.get("run_label") or result.get("model"))
        levels = result.get("levels") or []
        x = [level["concurrency"] for level in levels]
        color = colors.get(label, "#64748b")
        if metric == "latency":
            p50 = [level["latency_ms"]["p50"] for level in levels]
            p95 = [level["latency_ms"]["p95"] for level in levels]
            ax.plot(x, p50, marker="o", color=color, label=f"{label} p50")
            ax.plot(x, p95, marker="s", linestyle="--", color=color, alpha=0.75, label=f"{label} p95")
        else:
            throughput = [level["throughput_rps"] for level in levels]
            ax.plot(x, throughput, marker="o", color=color, label=label)
    ax.set_xlabel("Concurrent closed-loop clients")
    ax.set_xticks(sorted({int(level["concurrency"]) for result in load_results for level in result.get("levels", [])}))
    if metric == "latency":
        ax.set_ylabel("Client-side latency (ms)")
        ax.set_title("Latency under increasing concurrency (non-streaming)")
        values = [level["latency_ms"]["p95"] for result in load_results for level in result.get("levels", []) if level["latency_ms"]["p95"]]
        if values and max(values) / max(1e-9, min(values)) > 30:
            ax.set_yscale("log")
    else:
        ax.set_ylabel("Successful requests per second")
        ax.set_title("Throughput under increasing concurrency (non-streaming)")
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def _rules_from_config(config_path: Path | None) -> dict[str, Any]:
    if not config_path or not config_path.exists():
        return {}
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    routing = config.get("routing", {})
    return {"default_policy": routing.get("default_policy"), "policies": routing.get("policies", {}), "tiers": config.get("tiers", {})}


def _resume_bullets(default_name: str, default_summary: dict[str, Any], strong_summary: dict[str, Any] | None, test_count: int, load_results: list[dict[str, Any]], *, execution_mode: str = "real_local") -> list[str]:
    derived = _derive(default_summary, strong_summary)
    held_out_bullet = f"On the held-out suite, the {_short_policy(default_name).lower()} policy scored {_pct(default_summary.get('accuracy'))} accuracy (95% CI {_pct((default_summary.get('accuracy_ci95') or [None, None])[0])}–{_pct((default_summary.get('accuracy_ci95') or [None, None])[1])}), achieving {_pct(derived['retention'])} of the always-strong policy's accuracy and {_cost_change_phrase(derived['cost_reduction'])} per request (assumed $0.20/GPU-hour) on an AMD Radeon RX 9060 XT 16 GB."
    if execution_mode == "cpu_fallback":
        held_out_bullet = f"On the held-out suite, the {_short_policy(default_name).lower()} policy scored {_pct(default_summary.get('accuracy'))} accuracy (95% CI {_pct((default_summary.get('accuracy_ci95') or [None, None])[0])}–{_pct((default_summary.get('accuracy_ci95') or [None, None])[1])}), achieving {_pct(derived['retention'])} of the always-strong policy's accuracy while reducing measured backend wall time per request by {_pct(derived['latency_reduction'])} in a single-stream CPU fallback run of the same two Qwen2.5 models; the AMD ROCm path was verified separately on the Radeon GPU."
        load_results = []
    bullets = [
        "Built an asynchronous, OpenAI-compatible LLM inference gateway in Python/FastAPI with tiered routing, tenant-scoped exact response caching, token-bucket rate limiting, bounded concurrency, retries, timeout-based fallback, SSE streaming, and Prometheus-style metrics.",
        f"Created a versioned {test_count * 2}-prompt verifiable evaluation suite across extraction, classification, grounded QA, math, and code tracing; trained a lightweight logistic router on the dev split only and evaluated all policies on {test_count} untouched held-out prompts with deterministic grading and bootstrap confidence intervals.",
        held_out_bullet,
    ]
    if load_results:
        parts = []
        for result in load_results:
            levels = result.get("levels") or []
            if not levels:
                continue
            top = levels[-1]
            label = str(result.get("run_label") or result.get("model"))
            parts.append(f"{label}: {_num(top.get('throughput_rps'), 2)} req/s and p95 {_num(top.get('latency_ms', {}).get('p95'), 1)} ms at concurrency {top.get('concurrency')}")
        if parts:
            max_concurrency = max(level["concurrency"] for result in load_results for level in result.get("levels", []))
            bullets.append(
                f"Load-tested the native ROCm Transformers engine through the gateway with closed-loop clients at up to {max_concurrency} concurrent clients: "
                + "; ".join(parts) + ". The Transformers runtime serializes generation per model, so higher concurrency trades latency for nearly flat throughput."
            )
    return bullets


def generate_report(
    *,
    run_dir: str | Path,
    config_path: str | Path | None = "configs/amd.rocm.yaml",
    router_report_path: str | Path | None = "artifacts/router_dev_report.json",
    artifact_path: str | Path | None = "configs/router_learned.json",
) -> dict[str, str]:
    run = Path(run_dir)
    summaries_dir = run / "summaries"
    charts_dir = run / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    metadata = _load_json(run / "metadata.json", {}) or {}
    config_info = _rules_from_config(Path(config_path) if config_path else None)
    default_name = str(config_info.get("default_policy") or metadata.get("default_policy") or "rules")

    def load_summary(kind: str, name: str) -> dict[str, Any] | None:
        return _load_json(summaries_dir / f"{kind}_{name}.json")

    dev_rows = [(name, summary) for name in POLICY_ORDER if (summary := load_summary("dev", name)) is not None]
    test_rows = [(name, summary) for name in POLICY_ORDER if (summary := load_summary("test", name)) is not None]
    if not test_rows:
        raise FileNotFoundError(f"No test summaries found in {summaries_dir}. Run the evaluation harness first.")
    strong_summary = load_summary("test", "strong")
    default_entry = next(((name, summary) for name, summary in test_rows if name == default_name), test_rows[-1])
    default_name_found, default_summary = default_entry
    test_count = int(default_summary.get("n_items", 100))
    categories = sorted(default_summary.get("per_category", {}).keys())
    router_report = _load_json(Path(router_report_path) if router_report_path else None, {}) or {}
    artifact = _load_json(Path(artifact_path) if artifact_path else None, {}) or {}

    load_results: list[dict[str, Any]] = []
    load_dir = run / "load"
    if load_dir.exists():
        for path in sorted(load_dir.glob("*.json")):
            result = _load_json(path)
            if result and result.get("levels"):
                load_results.append(result)

    simulated = bool(metadata.get("simulated"))
    execution_mode = metadata.get("execution_mode") or ("simulated" if simulated else "real_local_rocm")
    is_cpu_fallback = execution_mode == "cpu_fallback"
    cost_label = (
        "Illustrative wall-time cost proxy per 1,000 requests (USD)"
        if is_cpu_fallback
        else "Estimated compute cost per 1,000 requests (USD, assumed $0.20/GPU-hour)"
    )
    chart_paths: dict[str, Path] = {}
    if len(test_rows) > 1:
        chart_paths["accuracy_overall"] = charts_dir / "accuracy_overall.svg"
        _bar_chart(test_rows, chart_paths["accuracy_overall"])
    chart_paths["accuracy_vs_cost"] = charts_dir / "accuracy_vs_cost.svg"
    _scatter_chart(test_rows, chart_paths["accuracy_vs_cost"], cost_label=cost_label)
    chart_paths["accuracy_by_category"] = charts_dir / "accuracy_by_category.svg"
    _category_chart(test_rows, categories, chart_paths["accuracy_by_category"])
    if load_results:
        chart_paths["load_latency"] = charts_dir / "load_latency.svg"
        _load_chart(load_results, chart_paths["load_latency"], metric="latency")
        chart_paths["load_throughput"] = charts_dir / "load_throughput.svg"
        _load_chart(load_results, chart_paths["load_throughput"], metric="throughput")

    gpu = metadata.get("hardware", {}).get("gpu_name", "AMD Radeon RX 9060 XT")
    gpu_mem = metadata.get("hardware", {}).get("gpu_memory_total_gib")
    torch_version = metadata.get("hardware", {}).get("torch_version", "n/a")
    hip_version = metadata.get("hardware", {}).get("hip_version", "n/a")
    engine_load = metadata.get("engine", {}).get("load_seconds")
    lines: list[str] = []
    if is_cpu_fallback:
        lines.append("# LLM Inference Gateway — Real-Model Evaluation Report (CPU Fallback Run)")
    elif simulated:
        lines.append("# LLM Inference Gateway — Simulated Software Demonstration")
    else:
        lines.append("# LLM Inference Gateway on AMD ROCm — Evaluation Report")
    lines.append("")
    if simulated:
        lines.append("> **SIMULATED DATA WARNING:** This report was generated from mock backends. Numbers below measure software behaviour only and are not real LLM quality or GPU performance.")
        lines.append("")
    if is_cpu_fallback:
        lines.append("> **HARDWARE NOTE — CPU FALLBACK RUN:** The gateway and ROCm engine were built and verified on the AMD Radeon RX 9060 XT (real GPU loading, generation, streaming, and an initial dev run). The Radeon device later entered a Windows driver error state during a long-running engine process and could not be restarted without administrator or reboot access. The complete policy comparison below was therefore measured on a CPU fallback with the same two real Qwen models and the same gateway code. **These latency, throughput, and cost-proxy numbers are CPU numbers, not Radeon GPU performance.** See docs/AMD_VERIFICATION.md and artifacts/amd_gpu_verification for the preserved GPU evidence. Rerun the commands in the README after a reboot to regenerate a GPU report.")
        lines.append("")
    later_update = metadata.get("later_update")
    if later_update:
        lines.append("> **LATER UPDATE — GPU ISSUE RESOLVED:** " + str(later_update))
        lines.append("")
    lines.append(f"**Execution mode:** {execution_mode} · **Generated:** {metadata.get('generated_at_utc', 'n/a')}")
    lines.append("")
    lines.append("## Executive summary")
    lines.append("")
    derived_default = _derive(default_summary, strong_summary)
    if is_cpu_fallback:
        summary_lead = (
            f"This project implements a cost-aware gateway in front of two locally served Qwen2.5 Instruct models. "
            f"The AMD ROCm GPU path was verified live on an **{gpu}**; the complete comparison below ran on CPU after that device became unavailable. "
            f"A **{_short_policy(default_name_found).lower()}** is the configured default policy. "
            f"On an untouched {test_count}-prompt held-out suite it scored **{_pct(default_summary.get('accuracy'))}** accuracy "
            f"(95% bootstrap CI {_pct((default_summary.get('accuracy_ci95') or [None, None])[0])}–{_pct((default_summary.get('accuracy_ci95') or [None, None])[1])}), "
            f"achieving **{_pct(derived_default['retention'])}** of always-strong accuracy while reducing measured backend wall time per request by **{_pct(derived_default['latency_reduction'])}** in this single-stream CPU run."
        )
    else:
        summary_lead = (
            f"This project implements a cost-aware gateway in front of two locally served Qwen2.5 Instruct models on an **{gpu}** "
            f"using native ROCm PyTorch on Windows. A **{_short_policy(default_name_found).lower()}** is the configured default policy. "
            f"On an untouched {test_count}-prompt held-out suite it scored **{_pct(default_summary.get('accuracy'))}** accuracy "
            f"(95% bootstrap CI {_pct((default_summary.get('accuracy_ci95') or [None, None])[0])}–{_pct((default_summary.get('accuracy_ci95') or [None, None])[1])}) "
            f"and {_cost_change_phrase(derived_default['cost_reduction'])} per 1,000 requests relative to always using the strong model, "
            f"achieving **{_pct(derived_default['retention'])}** of that baseline's accuracy."
        )
    lines.append(summary_lead)
    lines.append("")
    lines.append("The headline quality numbers come from real generations by Qwen/Qwen2.5-0.5B-Instruct and Qwen/Qwen2.5-3B-Instruct. They measure a small, self-contained verifiable task suite — not a general LLM leaderboard.")
    lines.append("")
    lines.append("## 1. Setup")
    lines.append("")
    if is_cpu_fallback:
        setup_rows = [
            ["Project target GPU", f"{gpu}" + (f" ({gpu_mem} GiB VRAM)" if gpu_mem else "") + " — verified live earlier; unavailable for this full run due to driver error state"],
            ["Execution device for reported numbers", "CPU, PyTorch bfloat16, Windows (CPU fallback; not GPU performance)"],
            ["Small tier", "Qwen2.5-0.5B-Instruct, bfloat16, served by the same FastAPI/Transformers engine with device: cpu"],
            ["Strong tier", "Qwen2.5-3B-Instruct, bfloat16, served by the same FastAPI/Transformers engine with device: cpu"],
            ["Software stack", f"PyTorch {torch_version}, Transformers 5.8.0, FastAPI/uvicorn, httpx on Windows"],
            ["Inference engine", "Custom FastAPI + Hugging Face Transformers runtime, with TextIteratorStreamer for SSE streaming"],
            ["Gateway", "Async FastAPI + httpx, OpenAI-compatible /v1/chat/completions"],
        ]
        lines.append(_table(["Component", "Choice"], setup_rows))
        lines.append("")
        lines.append("The AMD ROCm configuration (configs/amd.engine.yaml and configs/amd.rocm.yaml) uses the same engine code with device: cuda, where PyTorch exposes the Radeon GPU through its HIP backend. The CPU fallback differs only in the engine YAML (configs/cpu.fallback.engine.yaml).")
    else:
        setup_rows = [
            ["GPU", f"{gpu}" + (f" ({gpu_mem} GiB visible VRAM)" if gpu_mem else "")],
            ["Accelerator stack", f"PyTorch {torch_version}, HIP {hip_version} on Windows"],
            ["Small tier", "Qwen2.5-0.5B-Instruct, bfloat16, served locally on the GPU"],
            ["Strong tier", "Qwen2.5-3B-Instruct, bfloat16, served locally on the GPU"],
            ["Inference engine", "Custom FastAPI + Hugging Face Transformers runtime, with the Transformers TextIteratorStreamer for SSE streaming"],
            ["Gateway", "Async FastAPI + httpx, OpenAI-compatible /v1/chat/completions"],
        ]
        if engine_load:
            setup_rows.append(["Engine cold load", f"{engine_load:.1f} s for both models combined"])
        lines.append(_table(["Component", "Choice"], setup_rows))
        lines.append("")
    lines.append("**Why not vLLM on this machine?** The host is native Windows where ROCm PyTorch works with the Radeon GPU. vLLM is Linux-first and is not a drop-in Windows-native option here, so the gateway uses an engine-agnostic HTTP adapter and a small local Transformers engine for real measurements. The same adapter can target vLLM on Linux/ROCm, llama.cpp server, LM Studio, Ollama's OpenAI-compatible API, or hosted APIs.")
    lines.append("")
    lines.append("## 2. Evaluation methodology")
    lines.append("")
    lines.append("- **Dataset:** 200 total prompts — 100 dev and 100 held-out test — with 20 per category in each split: extraction, classification, grounded QA, math, and code tracing. The dataset is self-contained, generated by a checked-in deterministic script, and frozen as JSONL with SHA-256 hashes in eval/datasets/manifest.json.")
    lines.append("- **Generation:** temperature 0.0, non-streaming, one request at a time, exact cache bypassed with the X-Gateway-No-Cache request header. Both tiers see identical prompts and output budgets. Models are greedy, so decoding variance is not sampled; prompt-sampling uncertainty is shown with 95% bootstrap confidence intervals from 2,000 resamples.")
    lines.append("- **Graders:** deterministic, with no LLM judge. Numeric answers use tolerance; numeric short answers accept a correct value inside a short sentence; extracted JSON tolerates harmless surface variation such as a currency-formatted numeric string or a leading article in a product name while tracking strict schema compliance separately; labels accept a clearly determined label; code outputs require an exact match after removing fences, quotes, or a trailing period.")
    lines.append("- **Leakage control:** router model selection and threshold tuning use only dev-split baseline outcomes. The held-out test split is evaluated after the router artifact and rule policy are frozen. All 200 prompts are unique across splits.")
    lines.append("- **Scope:** this suite has verifiable short answers. It does not measure open-ended helpfulness, long-form faithfulness, or safety. No LLM-judge faithfulness score is claimed.")
    lines.append("")
    lines.append("## 3. Development-split model baselines")
    lines.append("")
    if dev_rows:
        dev_table = []
        for name, summary in dev_rows:
            dev_table.append([_short_policy(name) + (f" (label {name})" if name in {"rules", "learned"} else ""), _ci_text(summary), f"{summary.get('correct')}/{summary.get('n_items')}", _ms(summary.get("backend_latency_ms", {}).get("mean")), _usd(summary.get("estimated_cost", {}).get("per_1k_requests_usd")), _served_text(summary)])
        lines.append(_table(["Policy", "Dev accuracy (95% CI)", "Correct", "Avg backend latency", "Est. cost / 1K requests", "Served models"], dev_table))
        lines.append("")
    else:
        lines.append("Dev summaries were not found in the run directory.")
        lines.append("")
    per_cat_dev_rows = []
    for name in ["small", "strong"]:
        summary = load_summary("dev", name)
        if summary:
            per_cat_dev_rows.append([_short_policy(name)] + [_pct(summary.get("per_category", {}).get(category, {}).get("accuracy")) for category in categories])
    if per_cat_dev_rows:
        lines.append(_table(["Dev policy"] + [_category_label(category) for category in categories], per_cat_dev_rows))
        lines.append("")
    lines.append("Dev routed-policy rows, when present, are actual gateway runs on the dev split. They are shown for integration verification and are not used as held-out evidence.")
    lines.append("")
    if router_report:
        base = router_report.get("baselines", {})
        lines.append("**Pass/fail agreement on dev (100 prompts):** both models correct " + str(base.get("both_correct", "n/a")) + ", only small correct " + str(base.get("small_only_correct", "n/a")) + ", only strong correct " + str(base.get("strong_only_correct", "n/a")) + ", both incorrect " + str(base.get("both_wrong", "n/a")) + ". This shows where routing can save compute and where the small tier is insufficient.")
        lines.append("")
    if config_info:
        rules_policy = (config_info.get("policies", {}) or {}).get("rules") or {}
        if rules_policy.get("type") == "rules":
            lines.append("### Rule policy")
            lines.append("")
            rules = rules_policy.get("rules") or []
            if rules:
                for index, rule in enumerate(rules, start=1):
                    pattern_text = " or ".join(f"**{pattern}**" for pattern in rule.get("patterns", []))
                    lines.append(f"{index}. **{rule.get('name', 'rule')}** selects **{rule.get('tier')}** when the last user message matches {pattern_text}. {rule.get('description', '')}".strip())
            else:
                lines.append("No special-case rules are configured; the rule policy uses its default tier for every request.")
            lines.append("")
            lines.append(f"Default tier when no rule matches: **{rules_policy.get('default_tier', 'n/a')}**. Rules are a deliberately transparent, cheap baseline; the learned router is compared against them.")
            lines.append("")
    if artifact and router_report:
        selected = router_report.get("selected", {})
        lines.append("### Learned router")
        lines.append("")
        lines.append(
            f"The learned policy is a standardized logistic regression on {len(artifact.get('feature_names', []))} handcrafted prompt features. "
            f"It predicts whether the small model will answer correctly and routes to small when that predicted probability is at least the tuned threshold. "
            f"Selected regularization C={selected.get('C')} and threshold **{_num(selected.get('threshold'), 3)}** using dev only. "
            f"Out-of-fold dev accuracy was **{_pct(selected.get('oof_accuracy'))}** with {selected.get('oof_n_small', 'n/a')} prompts sent to small, versus "
            f"{_pct(router_report.get('baselines', {}).get('always_strong_accuracy'))} for always-strong and {_pct(router_report.get('baselines', {}).get('always_small_accuracy'))} for always-small."
        )
        lines.append("")
        lines.append(f"Selection rule: {router_report.get('selection_objective', 'n/a')} These dev numbers are out-of-fold estimates used for model selection, not held-out results.")
        lines.append("")
        coeffs = router_report.get("coefficients_full_fit") or {}
        if coeffs:
            sorted_coeffs = sorted(coeffs.items(), key=lambda item: abs(float(item[1])), reverse=True)
            lines.append(_table(["Feature", "Standardized coefficient (full dev fit)"], [[name, f"{float(value):+.3f}"] for name, value in sorted_coeffs]))
            lines.append("")
    lines.append("## 4. Held-out test results (primary outcomes)")
    lines.append("")
    table_rows = []
    for name, summary in test_rows:
        derived = _derive(summary, strong_summary)
        ci = summary.get("accuracy_ci95")
        acc_cell = _pct(summary.get("accuracy")) + (f" [{_pct(ci[0])}, {_pct(ci[1])}]" if ci else "")
        per_diff = summary.get("per_difficulty", {})
        easy_hard = f"{_pct(per_diff.get('easy', {}).get('accuracy'))} / {_pct(per_diff.get('hard', {}).get('accuracy'))}"
        table_rows.append([
            _short_policy(name) + (" (default)" if name == default_name_found else ""),
            acc_cell,
            f"{summary.get('correct')}/{summary.get('n_items')}",
            easy_hard,
            _pct(derived["retention"]),
            _ms(summary.get("backend_latency_ms", {}).get("mean")),
            _usd(summary.get("estimated_cost", {}).get("per_1k_requests_usd")),
            _signed_pct(-derived["cost_reduction"]) if derived["cost_reduction"] is not None else "n/a",
            str(summary.get("errors", 0)),
        ])
    lines.append(_table(["Policy", "Accuracy (95% CI)", "Correct", "Easy / Hard", "Quality vs strong", "Avg backend latency", "Est. cost / 1K req", "Est. cost change vs strong", "Errors"], table_rows))
    lines.append("")
    lines.append("In the cost-change column, a negative value means cheaper than always-strong. Served-model composition: " + "; ".join(f"**{_short_policy(name)}** — {_served_text(summary)}" for name, summary in test_rows) + ".")
    lines.append("")
    cat_rows = []
    for name, summary in test_rows:
        cat_rows.append([_short_policy(name)] + [_pct(summary.get("per_category", {}).get(category, {}).get("accuracy")) for category in categories])
    lines.append(_table(["Policy"] + [_category_label(category) for category in categories], cat_rows))
    lines.append("")
    if "accuracy_overall" in chart_paths:
        lines.append(f"![Held-out accuracy by policy](charts/{chart_paths['accuracy_overall'].name})")
        lines.append("")
    lines.append(f"![Estimated compute cost versus held-out accuracy](charts/{chart_paths['accuracy_vs_cost'].name})")
    lines.append("")
    lines.append(f"![Held-out accuracy by category](charts/{chart_paths['accuracy_by_category'].name})")
    lines.append("")
    lines.append("## 5. Interpretation")
    lines.append("")
    lines.append(f"- The strong tier is not an oracle: always-strong accuracy was {_pct(strong_summary.get('accuracy') if strong_summary else None)}, so even a perfect router cannot exceed the quality achievable by its backends on this suite.")
    if is_cpu_fallback:
        lines.append(f"- The routed default reduced average backend wall time per request by **{_pct(derived_default['latency_reduction'])}** relative to always-strong in this single-stream CPU fallback run. Because the illustrative cost proxy is linear in wall time, its percentage change is identical here; it is not a Radeon GPU cost measurement. Exact definitions are in section 7.")
    else:
        lines.append(f"- The routed default changed estimated compute cost per request by **{_signed_pct(-derived_default['cost_reduction']) if derived_default['cost_reduction'] is not None else 'n/a'}** relative to always-strong (negative means cheaper), and reduced average backend wall time by **{_pct(derived_default['latency_reduction'])}** when positive. Exact definitions and assumptions are in section 7.")
    lines.append("- The quality/cost scatter is the decision tool: for a production workload, choose the point that satisfies the quality constraint rather than assuming the cheapest or highest-accuracy policy is always best.")
    test_by_name = dict(test_rows)
    if "rules" in test_by_name and "learned" in test_by_name:
        rules_s, learned_s = test_by_name["rules"], test_by_name["learned"]
        comparison = (
            f"- Held-out comparison: the rule router scored {_pct(rules_s.get('accuracy'))} vs {_pct(learned_s.get('accuracy'))} for the learned router. "
        )
        if learned_s.get("accuracy", 0) < rules_s.get("accuracy", 0):
            comparison += (
                "Although the learned router looked slightly better on cost and close on out-of-fold dev accuracy, it generalized worse on the untouched test prompts: "
                "it sent more requests to the small tier, including some classification requests it answered less accurately. This is a useful negative result about overfitting a tiny prompt-feature router on 100 dev examples. "
                "The transparent rules were selected as the default based on dev accuracy and cost, not on test results."
            )
        else:
            comparison += "The learned router did not underperform the rules here; both were evaluated on the same prompts and the dev-based default choice is stated above."
        lines.append(comparison)
    lines.append("- Rules are interpretable and need no training; the learned router is a lightweight and reproducible experiment. Held-out performance, not OOF dev estimates, determines what should be deployed.")
    lines.append("")
    lines.append("## 6. Load testing")
    lines.append("")
    if load_results:
        lines.append("Load tests used a separate closed-loop async client against the live gateway with exact cache disabled, a fixed 8-prompt general-assistant workload, temperature 0, max_tokens=" + str(load_results[0].get("max_tokens")) + ", and excluded warmup requests. Each worker sends its next request only after the previous response completes. Tests ran locally on the same machine as the engine, so network latency is negligible.")
        lines.append("")
        if is_cpu_fallback:
            lines.append("**CPU fallback load caveat:** the load results in this directory were measured on CPU, not on the Radeon GPU. They demonstrate the queueing/shape of the simple serialized engine (throughput stays nearly flat as concurrency increases while latency grows) but must never be quoted as RX 9060 XT throughput or latency.")
            lines.append("")
        lines.append("**Closed-loop throughput is not a capacity promise for open-loop traffic.** The HF Transformers engine in this project serializes generation with a per-model thread lock; it does not implement continuous batching. Increasing concurrency therefore mainly increases queueing latency while throughput approaches the single-stream decode limit. This is a property of the chosen local engine, not of the gateway architecture or AMD hardware in general.")
        lines.append("")
        load_table = []
        for result in load_results:
            label = str(result.get("run_label") or result.get("model"))
            for level in result.get("levels", []):
                load_table.append([
                    label,
                    str(level.get("concurrency")),
                    str(level.get("successful_requests")),
                    _pct(level.get("error_rate"), 1),
                    _num(level.get("throughput_rps"), 2),
                    _num(level.get("latency_ms", {}).get("p50"), 1),
                    _num(level.get("latency_ms", {}).get("p95"), 1),
                    _num(level.get("latency_ms", {}).get("p99"), 1),
                    _num(level.get("output_tokens_per_second"), 2),
                    _usd(level.get("estimated_gpu_cost_per_1k_requests_usd")),
                ])
        lines.append(_table(["Target", "Concurrency", "OK requests", "Error rate", "Throughput req/s", "p50 ms", "p95 ms", "p99 ms", "Output tok/s", "Est. compute / 1K req"], load_table))
        lines.append("")
        if "load_latency" in chart_paths:
            lines.append(f"![Latency under load](charts/{chart_paths['load_latency'].name})")
            lines.append("")
        if "load_throughput" in chart_paths:
            lines.append(f"![Throughput under load](charts/{chart_paths['load_throughput'].name})")
            lines.append("")
        lines.append("Latency percentiles are client-side wall time per HTTP request from the load generator. At low request counts, especially at concurrency 1, tail percentiles are coarse estimates. Streaming time-to-first-token was verified separately with live SSE requests; the closed-loop table uses non-streaming requests.")
    else:
        lines.append("No load-test result files were found in this run directory.")
    lines.append("")
    lines.append("## 7. Cost model and assumptions")
    lines.append("")
    if is_cpu_fallback:
        lines.append("The configured AMD configs set a shadow price of **$0.20 per GPU-hour = $0.0000555556 per GPU-second** applied to backend wall time. For this CPU fallback run, that same number is used only as an **illustrative wall-time cost proxy** (CPU backend seconds multiplied by the same constant). It is not a CPU cloud price, not a GPU measurement, and not an invoice. The meaningful measured quantity in this report is backend wall time; percentage cost changes are mathematically identical to wall-time changes under this linear proxy.")
        lines.append("")
        lines.append("Reported quality-retained and cost-change percentages are ratios against the always-strong policy on the same test prompts. The backend-seconds-per-1,000-requests figure is average backend wall time × 1,000. These CPU single-stream timings exclude client-side network time, scheduling noise, and engineering labor. Caching would reduce average cost on a repetitive workload, but evaluation bypasses the cache.")
    else:
        lines.append("The GPU is locally owned, so there is no actual per-request cloud bill. The AMD configs set a transparent shadow price of **$0.20 per GPU-hour = $0.0000555556 per GPU-second**, applied to measured backend wall time (gateway.backend_latency_ms, which excludes gateway overhead). This is a relative what-if cost, not a quoted market price or invoice. Token prices for hosted APIs are supported by the same cost estimator but are not used in this local report.")
        lines.append("")
        lines.append("Reported quality-retained and cost-change percentages are ratios against the always-strong policy on the same test prompts. The measured backend-seconds-per-1,000-requests figure in each summary is the assumption-free physical proxy: average backend wall time × 1,000. Cost figures exclude client-side network time, idle GPU time, power, and engineering labor. Caching would reduce average cost on a repetitive workload, but evaluation bypasses the cache.")
    lines.append("")
    lines.append("## 8. Limitations and threats to validity")
    lines.append("")
    lines.append("- **Small synthetic suite:** 100 held-out prompts with 20 per category, generated from deterministic templates. Confidence intervals are wide (roughly ±9–10 percentage points for mid-range rates), and results do not establish general assistant quality. The dataset is self-authored, so model pretraining contamination cannot be ruled out for common task patterns even though prompts and values were built for this project.")
    lines.append("- **Short-answer tasks only:** no open-ended essay grading, no human preference study, and no LLM judge. Faithfulness on long-form answers is not measured. Grounded QA uses short answers with known ground truth.")
    lines.append("- **Single greedy run:** each model answers each prompt once at temperature 0; decoding variance and repeated-sampling pass@k are not explored. Bootstrap intervals quantify prompt-sampling uncertainty only.")
    lines.append("- **Grader tolerance:** deterministic graders accept small semantic-preserving variations such as a leading article or a currency-formatted numeric field, while strict format compliance is recorded separately per item. Exact code grading could mark a correct value wrong if a model adds explanation, but the prompt requires output-only and dev-set responses were inspected during development.")
    if is_cpu_fallback:
        lines.append("- **CPU fallback for reported evaluation:** the Radeon GPU served real verification requests (model load, generation, streaming) and an initial development run, but Windows placed the display device in problem state 21 during a long-running engine process. The complete dev/test policy evaluation reported here ran on CPU with the same models and gateway code, so its latency and cost-proxy figures are not comparable to GPU serving. The GPU path needs a reboot and a fresh run to produce a GPU benchmark report. See docs/AMD_VERIFICATION.md.")
        lines.append("- **Engine not throughput-optimized:** the local Transformers engine uses eager execution with one lock per model, no continuous batching, no speculative decoding, and no compiled graphs. CPU load behavior would be even less representative of an optimized GPU engine; no GPU load-capacity claim is made from this CPU-fallback run.")
    else:
        lines.append("- **Engine not throughput-optimized:** this native-Windows ROCm path uses eager Hugging Face Transformers with one lock per model, no continuous batching, no speculative decoding, and no compiled graphs. Load-test throughput therefore reflects this simple engine and is not representative of vLLM, SGLang, or llama.cpp batching on the same GPU. Batching, concurrent streaming, and multi-process serving are natural next steps.")
    lines.append("- **Single-process in-memory state:** cache and rate-limit buckets live inside one gateway process. A production multi-replica deployment needs shared state such as Redis, persistent metrics, TLS, and hardened authentication; the optional static API-key check is a baseline, not enterprise identity.")
    lines.append("- **Estimated costs:** the $0.20/GPU-hour shadow price is an assumption. Compare policies by measured backend milliseconds as well as estimated dollars.")
    lines.append("")
    lines.append("## 9. Reproducing the measurements")
    lines.append("")
    lines.append("See the repository README for full Windows/AMD and Docker instructions. The measurement sequence is: start the engine, start the gateway with a config, run the dev baselines through the harness, train the learned router from dev results only, evaluate the final policies on the held-out split, run load tests, collect metadata, and regenerate this report.")
    lines.append("")
    lines.append(FENCE + "powershell")
    lines.append("# after starting the engine and gateway (see README); select CPU or GPU engine there")
    lines.append(f"python -m llm_gateway.evaluation.harness --dataset eval/datasets/dev.jsonl --model small --label dev_small --output reports/{run.name}/results/dev_small.jsonl")
    lines.append(f"python -m llm_gateway.evaluation.harness --dataset eval/datasets/dev.jsonl --model strong --label dev_strong --output reports/{run.name}/results/dev_strong.jsonl")
    lines.append(f"python -m llm_gateway.router_train --dev-small-results reports/{run.name}/results/dev_small.jsonl --dev-strong-results reports/{run.name}/results/dev_strong.jsonl --dataset eval/datasets/dev.jsonl --output configs/router_learned.json --report artifacts/router_dev_report.json")
    lines.append(f"python -m llm_gateway.evaluation.harness --dataset eval/datasets/test.jsonl --model route:rules --label test_rules --output reports/{run.name}/results/test_rules.jsonl")
    lines.append(f"python -m llm_gateway.evaluation.report --run-dir reports/{run.name}")
    lines.append(FENCE)
    lines.append("")
    lines.append("## 10. Resume bullets grounded in these measurements")
    lines.append("")
    lines.append("Use these only for this real project and keep the repository link alongside them. Every number below is computed from the measured files in this report; do not inflate them.")
    lines.append("")
    for bullet in _resume_bullets(default_name_found, default_summary, strong_summary, test_count, load_results, execution_mode=execution_mode):
        lines.append(f"- {bullet}")
    lines.append("")
    markdown_text = "\n".join(lines)
    md_path = run / "REPORT.md"
    md_path.write_text(markdown_text, encoding="utf-8")

    try:
        import markdown as md_lib
        html_body = md_lib.markdown(markdown_text, extensions=["tables", "fenced_code", "sane_lists", "toc"])
    except Exception:
        html_body = "<pre>" + html.escape(markdown_text) + "</pre>"

    def embed_svg(match: re.Match[str]) -> str:
        src = match.group(1)
        candidate = charts_dir / Path(src).name
        if not candidate.exists():
            return match.group(0)
        encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
        return f'src="data:image/svg+xml;base64,{encoded}"'

    html_body = re.sub(r'src="([^"]+\.svg)"', embed_svg, html_body)
    css = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #f3f6fb; color: #1f2937; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; line-height: 1.65; }
main { max-width: 1080px; margin: 32px auto; padding: 44px 54px 60px; background: #ffffff; border: 1px solid #e5e7eb; border-radius: 16px; box-shadow: 0 12px 35px rgba(15, 23, 42, 0.07); }
h1 { margin-top: 0; font-size: 2rem; line-height: 1.2; color: #0f172a; padding-bottom: 16px; border-bottom: 3px solid #2563eb; }
h2 { margin-top: 2.1em; color: #0f172a; padding-bottom: 6px; border-bottom: 1px solid #e2e8f0; }
h3 { color: #1e3a8a; margin-top: 1.5em; }
p, li { font-size: 0.98rem; }
a { color: #1d4ed8; }
code { background: #eff6ff; color: #1e3a8a; border-radius: 4px; padding: 2px 5px; font-size: 0.9em; }
pre { background: #0f172a; color: #e2e8f0; padding: 16px 18px; border-radius: 10px; overflow-x: auto; }
pre code { background: transparent; color: inherit; padding: 0; }
table { width: 100%; border-collapse: collapse; margin: 16px 0 22px; font-size: 0.86rem; display: block; overflow-x: auto; }
th, td { padding: 9px 11px; border: 1px solid #e2e8f0; text-align: left; vertical-align: top; }
th { background: #eff6ff; color: #1e3a8a; font-weight: 600; white-space: nowrap; }
tr:nth-child(even) td { background: #f8fafc; }
blockquote { margin: 18px 0; padding: 12px 18px; border-left: 4px solid #f59e0b; background: #fffbeb; color: #78350f; }
img { max-width: 100%; height: auto; display: block; margin: 18px auto 8px; }
@media (max-width: 760px) { main { margin: 0; border-radius: 0; padding: 26px 20px 40px; } h1 { font-size: 1.55rem; } }
"""
    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LLM Inference Gateway — AMD ROCm Report</title>
<style>{css}</style>
</head>
<body>
<main>
{html_body}
<footer style="margin-top:40px;padding-top:16px;border-top:1px solid #e2e8f0;color:#64748b;font-size:.82rem">
Generated from repository run artifacts by <code>llm_gateway.evaluation.report</code>. Measured numbers are only as reliable as the stated assumptions and limitations.
</footer>
</main>
</body>
</html>
"""
    html_path = run / "report.html"
    html_path.write_text(html_text, encoding="utf-8")
    return {"markdown": str(md_path), "html": str(html_path), "charts_dir": str(charts_dir), **{key: str(path) for key, path in chart_paths.items()}}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Markdown/HTML benchmark report from measured gateway runs.")
    parser.add_argument("--run-dir", default="reports/cpu_fallback")
    parser.add_argument("--config", default="configs/amd.rocm.yaml")
    parser.add_argument("--router-report", default="artifacts/router_dev_report.json")
    parser.add_argument("--router-artifact", default="configs/router_learned.json")
    args = parser.parse_args(argv)
    paths = generate_report(
        run_dir=args.run_dir, config_path=args.config,
        router_report_path=args.router_report, artifact_path=args.router_artifact,
    )
    print(json.dumps(paths, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
