# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deployment formats on an RTX 4090 (CUDA graphs), read from the
``results/benchmarks/formats__*`` records of ``benchmark/inference/formats.py``.

Three panels, one bar group per model and one bar per format: weight memory,
decode latency per token at batch 1, and decode throughput at batch 16.  A
format that does not fit on the 24 GB card (FP16 LLaMA-2-13B; W4A16 LLaMA-2-13B at
batch 16, whose FP16 KV cache with CUDA-graph capture exceeds it) is marked "OOM".
OBR and QDrift share every format, so the figure holds for both.

    python visualize/plots/deploy_formats.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tables"))

import style as S  # noqa: E402
import paper_tables as P  # noqa: E402
import tablekit as T  # noqa: E402

PANELS = (
    ("weights (GB)", 1, lambda r: r["memory"]["weight_bytes"] / 1e9),
    ("decode, batch 1 (ms/token)", 1, lambda r: r["decode"]["ms_per_token"]),
    ("decode, batch 16 (tokens/s)", 16, lambda r: r["decode"]["tokens_per_s"]),
)
COLORS = (S.MUTED, S.SERIES[0], S.SERIES[2], S.SERIES[1])


def main() -> None:
    S.setup()
    models = list(P.MODEL_DISP)
    if not any(P.load_format(m, f, 1) for m in models for f, _ in P.FORMATS):
        print("deploy_formats: no formats__* records, skipping")
        return
    fig, axes = S.plt.subplots(1, len(PANELS), figsize=(6.9, 2.2))
    width = 0.8 / len(P.FORMATS)
    for ax, (title, batch, value) in zip(axes, PANELS):
        top = 0.0
        for j, ((fmt, label), color) in enumerate(zip(P.FORMATS, COLORS)):
            for i, model in enumerate(models):
                x = i + (j - (len(P.FORMATS) - 1) / 2) * width
                record = P.load_format(model, fmt, batch)
                if record is None:
                    # Only the known out-of-memory cases are marked; any other missing
                    # record has not been measured yet and leaves a gap.
                    if (model, fmt, batch) in P.OOM:
                        ax.annotate("OOM", (x, 0), xytext=(0, 2), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=5, rotation=90,
                                    color=S.INK_2)
                    continue
                v = value(record)
                top = max(top, v)
                ax.bar(x, v, width=width * 0.92, color=color,
                       label=label if i == 0 else None)
        ax.set_xticks(range(len(models)), [P.MODEL_DISP[m] for m in models], fontsize=5.5,
                      rotation=15, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, top * 1.12)
        ax.tick_params(axis="y", labelsize=6)
        ax.grid(axis="x", visible=False)
        S.panel_label(ax, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.02),
               ncol=len(P.FORMATS), frameon=False)
    S.save(fig, "results__deploy_formats__all__memory-latency-throughput")


# Deployed format -> the main-table setting compressed into it.
FORMAT_SETTING = {"w4a16-s50": ("W4A16", "s50"), "w4a4-s50": ("W4A4", "s50"),
                  "w4a4-4to8p": ("W4A4", "4to8p-obs")}
FORMAT_SHORT = {"w4a16-s50": "W4A16", "w4a4-s50": "W4A4KV4", "w4a4-4to8p": "4:8p"}
# Label offsets (points) so neighbouring formats do not collide.
FORMAT_OFFSET = {"w4a16-s50": (5, -10), "w4a4-s50": (5, 2), "w4a4-4to8p": (5, 2)}


def quality_at_cost() -> None:
    """Quality at equal deployment cost: per model, WikiText-2 test PPL of OBR (mixed
    set, hollow) and QDrift (filled) against the batch-16 decode throughput of the deployed
    format; a format that does not fit at batch 16 (W4A16 LLaMA-2-13B) is left out.
    QDrift emits OBR's format, so each pair shares its x-position."""
    S.setup()
    runs = T.load_runs()
    models = list(P.MODEL_DISP)
    fig, axes = S.plt.subplots(1, len(models), figsize=(6.9, 1.75), squeeze=False,
                               gridspec_kw={"wspace": 0.35})
    drawn = False
    for ax, model in zip(axes[0], models):
        for fmt, (bits, pattern) in FORMAT_SETTING.items():
            record = P.load_format(model, fmt, 16)
            obr = runs.get((model, bits, pattern, P.MIX), {}).get("seq")
            _, qd = T.head_pair(runs, model, bits, pattern)
            if record is None or obr is None or qd is None:
                print(f"  quality_at_cost: missing {model} {fmt}")
                continue
            x = record["decode"]["tokens_per_s"]
            y0, y1 = obr["ppl"]["wikitext2"], qd["ppl"]["wikitext2"]
            ax.plot([x, x], [y0, y1], color=S.AXIS, linewidth=1.0, zorder=1)
            ax.plot(x, y0, marker="s", markersize=4.5, markerfacecolor="white",
                    markeredgecolor=S.COMP_COLOR["obr"], linestyle="none", zorder=3)
            ax.plot(x, y1, marker="o", markersize=4.5, color=S.COMP_COLOR["drift"],
                    linestyle="none", zorder=3)
            ax.annotate(FORMAT_SHORT[fmt], (x, max(y0, y1)), textcoords="offset points",
                        xytext=FORMAT_OFFSET[fmt], fontsize=6, color=S.INK_2)
            drawn = True
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.set_xlabel("decode throughput, batch 16 (tokens/s)")
        S.panel_label(ax, P.MODEL_DISP[model])
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 40, hi + 160)
    if not drawn:
        S.plt.close(fig)
        print("quality_at_cost: nothing to draw, skipping")
        return
    axes[0][0].set_ylabel("WikiText-2 test PPL")
    handles = [
        S.plt.Line2D([], [], marker="s", markerfacecolor="white", linestyle="none",
                     markeredgecolor=S.COMP_COLOR["obr"], label="OBR (mixed set)"),
        S.plt.Line2D([], [], marker="o", color=S.COMP_COLOR["drift"], linestyle="none",
                     label="QDrift (mixed set)"),
    ]
    # The upper left of every panel is empty (slow formats lose little quality).
    axes[0][0].legend(handles=handles, loc="upper left", fontsize=6.5, frameon=False)
    S.save(fig, "results__deploy_formats__all__quality-at-cost")


if __name__ == "__main__":
    main()
