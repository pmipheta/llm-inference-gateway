"""Plot slot-scaling and sustained mixed-load benchmark results."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = REPORTS / "charts"
INK = "#171230"
MUTED = "#625b80"
GRID = "#ded8f4"
COLORS = {"s2_ctx12288": "#335cff", "s4_ctx12288": "#ff7a33", "s8_ctx12288": "#2e9e6b", "s4_ctx24576": "#8b5cf6"}
LABELS = {"s2_ctx12288": "2 slots · ctx 12288", "s4_ctx12288": "4 slots · ctx 12288", "s8_ctx12288": "8 slots · ctx 12288", "s4_ctx24576": "4 slots · ctx 24576"}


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


def slot_chart():
    meta = {c["name"]: c for c in load("slot_sweep_metadata.json")["configs"]}
    reports = {name: load(Path(meta[name]["report"]).name) for name in meta}
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    fig.patch.set_facecolor("#fbfaff")
    fig.suptitle("Slot scaling on a 16 GB AMD GPU: capacity vs context tradeoffs", fontsize=16.5, fontweight="bold", color=INK, x=0.055, ha="left", y=0.975)
    fig.text(0.055, 0.932, "Qwen2.5-14B-Instruct Q5_K_M · Vulkan llama.cpp · Radeon RX 9060 XT 16 GB · max_tokens 96 · cold cache · zero queue to isolate backend capacity", fontsize=9.2, color=MUTED)
    panels = [("Aggregate output throughput", "aggregate_output_tokens_per_s", "tokens/s", "Accepted requests only"),
              ("p95 time to first token", "ttft_p95_ms", "ms", "Admitted requests only"),
              ("Context budget per slot", None, "tokens", "Total KV context held at 12288 except s4 ctx24576"),
              ("Outcomes at concurrency 8", None, "requests", "Zero admission queue: excess rejected with 429")]
    for ax, (title, key, unit, sub) in zip(axes.flat, panels, strict=True):
        style(ax)
        if key and key != "ttft_p95_ms":
            for name, rep in reports.items():
                rows = rep["levels"]
                xs = [r["concurrency"] for r in rows]
                ys = [r[key] for r in rows]
                ax.plot(xs, ys, marker="o", linewidth=2.2, markersize=5, label=LABELS[name], color=COLORS[name])
                ax.axhline(0, color=GRID, linewidth=0)
            ax.set_xlabel("concurrent requests", color=MUTED)
            ax.set_ylabel(unit, color=MUTED)
            ax.set_xticks([1, 2, 4, 8])
            ax.legend(frameon=False, fontsize=8, loc="upper left")
            ax.text(0.0, 1.01, sub, transform=ax.transAxes, fontsize=8.3, color=MUTED)
            for name in ("s8_ctx12288", "s4_ctx24576"):
                rows = reports[name]["levels"]
                ax.annotate(f"{rows[-1][key]:.1f}", (8, rows[-1][key]), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=COLORS[name], fontweight="bold")
        elif key == "ttft_p95_ms":
            for name, rep in reports.items():
                rows = rep["levels"]
                xs = [r["concurrency"] for r in rows]
                ys = [r["ttft_p95_ms"] for r in rows]
                ax.plot(xs, ys, marker="o", linewidth=2.2, markersize=5, label=LABELS[name], color=COLORS[name])
            ax.set_xlabel("concurrent requests", color=MUTED)
            ax.set_ylabel(unit, color=MUTED)
            ax.set_xticks([1, 2, 4, 8])
            ax.set_ylim(bottom=0)
            ax.legend(frameon=False, fontsize=8, loc="upper left")
            ax.text(0.0, 1.01, sub + " · rejected requests excluded", transform=ax.transAxes, fontsize=8.3, color=MUTED)
        elif title == "Context budget per slot":
            names = list(meta)
            vals = [meta[n]["context_per_slot"] for n in names]
            colors = [COLORS[n] for n in names]
            bars = ax.bar(range(len(names)), vals, color=colors, width=0.55, zorder=3)
            ax.set_xticks(range(len(names)), [f"{meta[n]['slots']} slots" + (" · 24k ctx" if n == "s4_ctx24576" else "") for n in names])
            for bar, name, value in zip(bars, names, vals, strict=True):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 100, f"{value:,.0f} tok/slot\nVRAM {meta[name]['gpu_dedicated_gb']:.2f} GB", ha="center", va="bottom", fontsize=8, color=MUTED)
            ax.set_ylim(0, 7600)
            ax.set_ylabel(unit, color=MUTED)
            ax.tick_params(axis="x", rotation=15)
            ax.text(0.0, 1.01, sub, transform=ax.transAxes, fontsize=8.3, color=MUTED)
        else:
            names = list(meta)
            ok = [len([r for r in reports[n]["records"] if r["concurrency"] == 8 and r["ok"]]) for n in names]
            rej = [len([r for r in reports[n]["records"] if r["concurrency"] == 8 and r.get("rejected_queue_full")]) for n in names]
            x = np.arange(len(names))
            ax.bar(x, ok, color=[COLORS[n] for n in names], width=0.56, zorder=3, label="answered")
            ax.bar(x, rej, bottom=ok, color="#e7dcff", width=0.56, zorder=3, label="rejected 429")
            ax.set_xticks(x, [f"{meta[n]['slots']} slots" + (" · 24k ctx" if n == "s4_ctx24576" else "") for n in names])
            for i, (a, r) in enumerate(zip(ok, rej, strict=True)):
                ax.text(i, a, f"{a} ok", ha="center", va="bottom", fontsize=8.5, color=INK)
                if r:
                    ax.text(i, a + r, f"{r} rejected", ha="center", va="bottom", fontsize=8.2, color="#6d4fc2")
            ax.set_ylim(0, 11)
            ax.set_ylabel(unit, color=MUTED)
            ax.legend(frameon=False, fontsize=8, loc="upper left")
            ax.text(0.0, 1.01, sub, transform=ax.transAxes, fontsize=8.3, color=MUTED)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=16)
    fig.text(0.055, 0.028, "Sweep settings: backend max_inflight=slots, max_queue_depth=0 to isolate decode capacity. Production pick: 4 slots + ctx24576 preserves 6144 tokens/slot,\nuses ~14.3 GB dedicated VRAM and peaks at 63.7 tok/s at c=4, versus 42.0 tok/s max for the 2-slot baseline (same context).", fontsize=8.3, color=MUTED)
    fig.tight_layout(rect=(0.055, 0.07, 0.985, 0.89))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"slot_scaling.{ext}", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def mixed_chart():
    old_n, new_n = load("serving_mixed_load.json"), load("serving_mixed_load_s4.json")
    old_o, new_o = load("serving_mixed_load_overload.json"), load("serving_mixed_load_s4_overload.json")
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    fig.patch.set_facecolor("#fbfaff")
    fig.suptitle("Sustained mixed load: 4 slots cut overload rejections nearly in half", fontsize=17, fontweight="bold", color=INK, x=0.055, ha="left", y=0.975)
    fig.text(0.055, 0.932, "Open-loop Poisson arrivals · 60 s nominal at 0.8 req/s + 30 s overload at 1.6 req/s · short 40% / medium 35% / long 25% · cold cache", fontsize=9.2, color=MUTED)
    colors = {"before": "#335cff", "after": "#ff7a33"}
    # overload outcomes
    ax = axes[0, 0]
    style(ax)
    labels = ["2 slots\nbefore", "4 slots\nafter"]
    answered = [old_o["summary"]["answered"], new_o["summary"]["answered"]]
    rejected = [old_o["summary"]["rejected_queue_full"], new_o["summary"]["rejected_queue_full"]]
    ax.bar(labels, answered, color=[colors["before"], colors["after"]], width=0.55, zorder=3, label="answered")
    ax.bar(labels, rejected, bottom=answered, color="#e7dcff", width=0.55, zorder=3, label="fast 429 rejected")
    for i, (a, r) in enumerate(zip(answered, rejected, strict=True)):
        ax.text(i, a / 2, f"{a} answered", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        ax.text(i, a + r + 1.5, f"{r} rejected", ha="center", va="bottom", color="#6d4fc2", fontsize=9)
    ax.set_ylim(0, 66)
    ax.set_title("Overload outcomes · 56 offered in 30 s", loc="left", fontsize=11.5, fontweight="bold", color=INK)
    ax.set_ylabel("requests", color=MUTED)
    # throughput
    ax = axes[0, 1]
    style(ax)
    vals = [old_o["summary"]["aggregate_output_tokens_per_s"], new_o["summary"]["aggregate_output_tokens_per_s"]]
    ax.bar(["2 slots\nbefore", "4 slots\nafter"], vals, color=[colors["before"], colors["after"]], width=0.55, zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v:.1f} tok/s", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 72)
    ax.set_title("Overload accepted output throughput", loc="left", fontsize=11.5, fontweight="bold", color=INK)
    ax.set_ylabel("tokens/s", color=MUTED)
    # overload latency
    ax = axes[1, 0]
    style(ax)
    metrics = [("TTFT p95", "ttft_p95_ms"), ("end-to-end p95", "end_to_end_p95_ms")]
    x = np.arange(len(metrics))
    w = 0.35
    before = [old_o["summary"][k] / 1000 for _, k in metrics]
    after = [new_o["summary"][k] / 1000 for _, k in metrics]
    ax.bar(x - w / 2, before, w, color=colors["before"], label="2 slots before", zorder=3)
    ax.bar(x + w / 2, after, w, color=colors["after"], label="4 slots after", zorder=3)
    for i, (b, a) in enumerate(zip(before, after, strict=True)):
        ax.text(i - w / 2, b + 0.12, f"{b:.2f}s", ha="center", va="bottom", fontsize=8.2)
        ax.text(i + w / 2, a + 0.12, f"{a:.2f}s", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(x, [m for m, _ in metrics])
    ax.set_ylim(0, 8.5)
    ax.set_ylabel("seconds", color=MUTED)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.set_title("Overload tail latency (admitted only)", loc="left", fontsize=11.5, fontweight="bold", color=INK)
    # nominal sustained latency
    ax = axes[1, 1]
    style(ax)
    before = [old_n["summary"]["ttft_p95_ms"] / 1000, old_n["summary"]["end_to_end_p95_ms"] / 1000]
    after = [new_n["summary"]["ttft_p95_ms"] / 1000, new_n["summary"]["end_to_end_p95_ms"] / 1000]
    ax.bar(x - w / 2, before, w, color=colors["before"], label="2 slots before", zorder=3)
    ax.bar(x + w / 2, after, w, color=colors["after"], label="4 slots after", zorder=3)
    for i, (b, a) in enumerate(zip(before, after, strict=True)):
        ax.text(i - w / 2, b + 0.12, f"{b:.2f}s", ha="center", va="bottom", fontsize=8.2)
        ax.text(i + w / 2, a + 0.12, f"{a:.2f}s", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(x, [m for m, _ in metrics])
    ax.set_ylim(0, 6.1)
    ax.set_ylabel("seconds", color=MUTED)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.set_title("Nominal sustained load · 43 offered, all answered", loc="left", fontsize=11.5, fontweight="bold", color=INK)
    fig.text(0.055, 0.028, "Nominal 0.8 req/s: both answer all 43; 4 slots cut p95 TTFT 1.90→0.57 s, while p95 end-to-end stays similar (4.67→5.07 s).\nOverload 1.6 req/s: more long answers are accepted, so p95 end-to-end rises 5.69→6.94 s — an honest throughput/latency tradeoff.", fontsize=8.3, color=MUTED)
    fig.tight_layout(rect=(0.055, 0.07, 0.985, 0.89))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"mixed_load.{ext}", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    slot_chart()
    mixed_chart()
    print("wrote", OUT / "slot_scaling.png", OUT / "mixed_load.png")
