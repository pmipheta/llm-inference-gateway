"""Render serving benchmark baseline vs admission-control charts for the README."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "#335cff"
ADMISSION = "#ff7a33"
INK = "#171230"
MUTED = "#625b80"
GRID = "#ded8f4"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default=str(ROOT / "reports" / "serving_benchmark_baseline.json"))
    parser.add_argument("--admission", default=str(ROOT / "reports" / "serving_benchmark_admission.json"))
    parser.add_argument("--out-dir", default=str(ROOT / "reports" / "charts"))
    args = parser.parse_args()
    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    adm = json.loads(Path(args.admission).read_text(encoding="utf-8"))
    bl = {r["concurrency"]: r for r in base["levels"]}
    al = {r["concurrency"]: r for r in adm["levels"]}
    levels = sorted(set(bl) & set(al))
    x = np.arange(len(levels))
    width = 0.36

    def rejected(row: dict, data: dict) -> int:
        if "rejected_queue_full" in row:
            return int(row["rejected_queue_full"])
        return sum(
            1
            for r in data["records"]
            if r["concurrency"] == row["concurrency"] and "HTTP 429" in str(r.get("error"))
        )

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6))
    fig.patch.set_facecolor("#fbfaff")
    fig.suptitle(
        "Serving benchmark: bounded admission protects tail latency at concurrency 8",
        fontsize=17,
        fontweight="bold",
        color=INK,
        x=0.055,
        ha="left",
        y=0.975,
    )
    fig.text(
        0.055,
        0.932,
        "Qwen2.5-14B-Instruct Q5_K_M  ·  Radeon RX 9060 XT 16 GB  ·  Vulkan llama.cpp, 2 slots  ·  max_tokens 96  ·  cold cache  ·  streaming",
        fontsize=9.5,
        color=MUTED,
    )
    panels = [
        ("p95 time to first token", "ttft_p95_ms", "ms", "Lower is better"),
        ("p95 end-to-end latency", "end_to_end_p95_ms", "ms", "Lower is better"),
        (
            "Aggregate output throughput",
            "aggregate_output_tokens_per_s",
            "tokens/s",
            "Accepted requests only",
        ),
        ("Outcomes at concurrency 8", None, "requests", "Fast 429 rejection"),
    ]
    for ax, (title, key, unit, subtitle) in zip(axes.flat, panels, strict=True):
        ax.set_facecolor("#fbfaff")
        if key is not None:
            bvals = [bl[lv][key] for lv in levels]
            avals = [al[lv][key] for lv in levels]
            ax.bar(x - width / 2, bvals, width, label="before: unbounded queue", color=BASELINE, zorder=3)
            ax.bar(x + width / 2, avals, width, label="after: bounded admission", color=ADMISSION, zorder=3)
            ax.set_xticks(x, [f"c={lv}" for lv in levels])
            ax.set_ylabel(unit, color=MUTED)
            for i, (bv, av) in enumerate(zip(bvals, avals, strict=True)):
                ax.text(
                    i - width / 2,
                    bv,
                    f"{bv:,.0f}" if bv >= 100 else f"{bv:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=MUTED,
                )
                ax.text(
                    i + width / 2,
                    av,
                    f"{av:,.0f}" if av >= 100 else f"{av:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=MUTED,
                )
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        else:
            b_ok = bl[8]["success"]
            a_ok = al[8]["success"]
            a_rej = rejected(al[8], adm)
            b_rej = rejected(bl[8], base)
            ax.bar([0, 1], [b_ok, a_ok], width=0.52, color=BASELINE, label="accepted + answered", zorder=3)
            ax.bar(
                [0, 1],
                [b_rej, a_rej],
                width=0.52,
                bottom=[b_ok, a_ok],
                color=ADMISSION,
                label="fast 429 rejected",
                zorder=3,
            )
            ax.set_xticks([0, 1], ["before", "after"])
            ax.set_ylabel(unit, color=MUTED)
            for i, (ok, rej) in enumerate([(b_ok, b_rej), (a_ok, a_rej)]):
                ax.text(i, ok, f"{ok} answered", ha="center", va="bottom", fontsize=9, color=INK)
                if rej:
                    ax.text(
                        i,
                        ok + rej,
                        f"{rej} × HTTP 429",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                        color=ADMISSION,
                        fontweight="bold",
                    )
            ax.set_ylim(0, 10)
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax.set_title(f"{title} — {subtitle}", loc="left", fontsize=11.5, fontweight="bold", color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8.5)
    fig.text(
        0.055,
        0.022,
        "Admission: max_inflight=2 (matches 2 llama.cpp slots) · max_queue_depth=2 · queue_timeout_s=5 s · c=8 excess: HTTP 429 + Retry-After: 1\nLatency panels include admitted requests only; rejected requests fail immediately without entering the model queue.",
        fontsize=8.6,
        color=MUTED,
    )
    fig.tight_layout(rect=(0.055, 0.075, 0.985, 0.89))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    png, svg = (
        out / "serving_benchmark_baseline_vs_admission.png",
        out / "serving_benchmark_baseline_vs_admission.svg",
    )
    fig.savefig(png, dpi=180, facecolor=fig.get_facecolor())
    fig.savefig(svg, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("wrote", png, svg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
