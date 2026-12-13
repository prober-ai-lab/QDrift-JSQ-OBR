# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Figure: inherited drift under INT4 and FP4 weight formats (drift_accumulation minitest).

``formats``
    LLaMA-2-7B, 4-bit weights (activations FP16), 50% SparseGPT sparsity, OBR compensation,
    128 x 1024 WikiText-2 calibration.  (a) Relative input drift ||dX|| / ||X|| per block (mean over
    the block's layers).  (b) Inherited over injected error per block.  (c) Share of the inherited
    error that a free linear update of W could cancel on the calibration tokens.  One curve per
    weight format: INT4 per channel, INT4 in blocks of 16, MXFP4 (blocks of 32), NVFP4 (blocks of 16).

    python visualize/plots/drift_formats.py
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict

import style as S
from matplotlib.ticker import NullFormatter, ScalarFormatter

STEM = "drift_accumulation"
PREFIX = "drift_accumulation__llama2-7b__rot-hadamard_128x1024__"
SUFFIX = "_clip_gptq_u0.5_sparsegpt__obr+drift.json"
FORMATS = (
    ("w4_ch_mt", "INT4, per channel", S.SERIES[0], "-"),
    ("w4_g16_mt", "INT4, blocks of 16", S.SERIES[0], "--"),
    ("w4_g32_mx", "MXFP4 (blocks of 32)", S.SERIES[2], "-"),
    ("w4_g16_nv", "NVFP4 (blocks of 16)", S.SERIES[1], "-"),
)


def load() -> dict[str, dict]:
    out = {}
    for tag, *_ in FORMATS:
        path = S.RESULTS / f"{PREFIX}{tag}{SUFFIX}"
        if path.exists():
            out[tag] = json.loads(path.read_text(encoding="utf-8"))
    return out


def per_block(rows: list[dict], value) -> tuple[list[int], list[float]]:
    blocks = defaultdict(list)
    for row in rows:
        v = value(row)
        if v is not None:
            blocks[row["block"]].append(v)
    keys = sorted(blocks)
    return keys, [statistics.mean(blocks[k]) for k in keys]


def formats_figure() -> None:
    S.setup()
    data = load()
    if not data:
        raise SystemExit("no drift_accumulation format results")
    fig, axes = S.plt.subplots(1, 3, figsize=(6.75, 2.1))
    panels = (
        ("(a) input drift", r"$\|\Delta\|/\|X\|$", lambda r: r["drift"]),
        ("(b) inherited / injected", "ratio", lambda r: r["inherited"] / r["injected"] if r["injected"] > 0 else None),
        ("(c) linearly cancellable", r"share of inherited (\%)", lambda r: 100.0 * r["cancel"]),
    )
    for ax, (title, ylabel, value) in zip(axes, panels):
        for tag, label, color, style in FORMATS:
            if tag not in data:
                continue
            rows = [r for r in data[tag]["rows"] if r["comp"] == "obr"]
            xs, ys = per_block(rows, value)
            ax.plot(xs, ys, color=color, linestyle=style, linewidth=1.3, label=label)
        ax.set_xlabel("block")
        ax.set_ylabel(ylabel)
        S.panel_label(ax, title)
    axes[1].set_yscale("log")
    axes[1].set_yticks([2, 5, 10, 20, 40])
    axes[1].yaxis.set_major_formatter(ScalarFormatter())
    axes[1].yaxis.set_minor_formatter(NullFormatter())
    axes[0].legend(loc="lower right", handlelength=1.6)
    fig.tight_layout(w_pad=1.0)
    S.save(fig, S.figure_name(STEM, "llama2-7b", "drift-by-weight-format"))


def main() -> None:
    formats_figure()


if __name__ == "__main__":
    main()
