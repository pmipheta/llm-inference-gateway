"""Plot Vulkan vs ROCm engine bakeoff and long-context validation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "charts"
INK = "#171230"
MUTED = "#625b80"
GRID = "#ded8f4"
VULCAN = "#ff7a33"
ROCM = "#335cff"


def load(name):
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def style(ax):
    ax.set_facecolor("#fbfaff")
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8.5)


def engine_chart():
    v = load("engine_vulkan_3b.json")
    r = load("engine_rocm_3b.json")
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    fig.patch.set_facecolor("#fbfaff")
    fig.suptitle(
        "Engine bake-off: Vulkan llama.cpp vs native ROCm PyTorch on Qwen2.5-3B",
        fontsize=16.5,
        fontweight="bold",
        color=INK,
        x=0.055,
        ha="left",
        y=0.975,
    )
    fig.text(
        0.055,
        0.932,
        "Radeon RX 9060 XT 16 GB · streaming · max_tokens 96 · cold cache · exact backend usage · Vulkan: Q4_K_M GGUF 8 slots · ROCm: bf16 HF PyTorch engine",
        fontsize=9.0,
        color=MUTED,
    )
    panels = [
        ("Aggregate output throughput", "aggregate_output_tokens_per_s", "tokens/s"),
        ("p95 time to first token", "ttft_p95_ms", "ms"),
        ("p95 end-to-end latency", "end_to_end_p95_ms", "ms"),
        ("Decode speed per active stream (p50)", "decode_tokens_per_s_p50", "tokens/s"),
    ]
    for ax, (title, key, unit) in zip(axes.flat, panels, strict=True):
        style(ax)
        for rep, label, color in [(v, "Vulkan llama.cpp · Q4_K_M", VULCAN), (r, "ROCm PyTorch · bf16", ROCM)]:
            rows = rep["levels"]
            xs = [row["concurrency"] for row in rows]
            ys = [row[key] for row in rows]
            ax.plot(xs, ys, marker="o", linewidth=2.4, markersize=6, label=label, color=color)
            if key != "decode_tokens_per_s_p50":
                ax.annotate(
                    f"{ys[-1]:.1f}" if ys[-1] < 100 else f"{ys[-1]:,.0f}",
                    (xs[-1], ys[-1]),
                    textcoords="offset points",
                    xytext=(0, 8),
                    ha="center",
                    color=color,
                    fontsize=8,
                    fontweight="bold",
                )
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xlabel("concurrent requests", color=MUTED)
        ax.set_ylabel(unit, color=MUTED)
        ax.legend(frameon=False, fontsize=8.4, loc="best")
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.text(
        0.055,
        0.028,
        "At c=8: Vulkan stack 157.5 tok/s vs ROCm PyTorch 25.4 tok/s (6.2×); p95 TTFT 2.06 s vs 20.96 s; p95 end-to-end 3.86 s vs 24.57 s.\nCaveat: this compares deployable engine+precision stacks (Q4_K_M vs bf16), not an isolated same-precision kernel benchmark. vLLM unavailable on this Windows box; ROCm llama.cpp binary not installed.",
        fontsize=8.3,
        color=MUTED,
    )
    fig.tight_layout(rect=(0.055, 0.075, 0.985, 0.89))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"engine_bakeoff.{ext}", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def long_chart():
    d = load("long_context_benchmark.json")
    s = d["summary"]
    x = [row["actual_prompt_tokens_mean"] for row in s]
    ttft = [row["ttft_ms_mean"] / 1000 for row in s]
    prompt_tps = [row["prompt_tokens_per_s_mean"] for row in s]
    decode_tps = [row["decode_tokens_per_s_mean"] for row in s]
    e2e = [row["end_to_end_ms_mean"] / 1000 for row in s]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    fig.patch.set_facecolor("#fbfaff")
    fig.suptitle(
        "Long-context validation: 4 slots at 6144 context/slot handle ~5.7K-token prompts",
        fontsize=16.5,
        fontweight="bold",
        color=INK,
        x=0.055,
        ha="left",
        y=0.975,
    )
    fig.text(
        0.055,
        0.932,
        "Qwen2.5-14B-Instruct Q5_K_M · strong-only 4 slots · total context 24576 · sequential cold-cache prompts · max_tokens 32 · Radeon RX 9060 XT 16 GB",
        fontsize=9.0,
        color=MUTED,
    )
    series = [
        (
            axes[0, 0],
            ttft,
            "Time to first token",
            "seconds",
            "ms→s",
            "TTFT grows linearly with prompt length",
        ),
        (axes[0, 1], e2e, "End-to-end latency", "seconds", "ms→s", "Prompt prefill dominates long requests"),
        (
            axes[1, 0],
            prompt_tps,
            "Prompt processing throughput",
            "tokens/s",
            "",
            "Prompt throughput stays ~650–840 tok/s",
        ),
        (
            axes[1, 1],
            decode_tps,
            "Decode speed per stream",
            "tokens/s",
            "",
            "Decode slows as KV context grows",
        ),
    ]
    for ax, values, title, unit, _, _subtitle in series:
        style(ax)
        ax.plot(x, values, marker="o", linewidth=2.4, markersize=6, color=ROCM)
        for xx, yy in zip(x, values, strict=True):
            ax.annotate(
                f"{yy:.2f}" if yy < 15 else f"{yy:.0f}",
                (xx, yy),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
                color=MUTED,
            )
        ax.set_xlabel("actual prompt tokens", color=MUTED)
        ax.set_ylabel(unit, color=MUTED)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK)
        ax.set_xlim(0, max(x) * 1.08)
        ax.set_ylim(bottom=0)
    fig.text(
        0.055,
        0.028,
        "All 8 measured requests succeeded (2 reps × 4 prompt sizes). At ~5,658 prompt tokens: TTFT 7.19 s, end-to-end 8.01 s, prompt throughput 787 tok/s, decode 9.75 tok/s.\nContext headroom at the 6144-token slot limit is ~486 tokens after prompt+output; larger RAG prompts need a larger context budget or fewer slots.",
        fontsize=8.3,
        color=MUTED,
    )
    fig.tight_layout(rect=(0.055, 0.075, 0.985, 0.89))
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"long_context.{ext}", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    engine_chart()
    long_chart()
    print("wrote", OUT / "engine_bakeoff.png", OUT / "long_context.png")
