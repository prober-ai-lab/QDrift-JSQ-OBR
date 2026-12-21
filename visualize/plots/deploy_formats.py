# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quality at deployment cost on an RTX 4090 (CUDA graphs), read from the
``results/benchmarks/formats__*`` records of ``benchmark/inference/formats.py`` and the
result records of each format (App. K).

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


def main() -> None:
    quality_at_cost()


if __name__ == "__main__":
    main()
