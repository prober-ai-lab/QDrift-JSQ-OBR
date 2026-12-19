# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Figure for the MoE drift-estimation minitest (minitests/moe_drift_estimation.py).

``heldout``
    (a) Held-out drift term rho(1/2) of a routed expert (median per token-count bin) against
    the number of calibration tokens it is routed: drift map from its own tokens (held-out
    and on the tokens it is fitted on) and the down projection's own map.  Dotted lines: the input widths 2048 (gate/up) and 512 (down).  (b) Per block:
    median over experts, and the attention input and shared expert (every token).

    python visualize/plots/moe_drift_estimation.py
"""

from __future__ import annotations

import json

import numpy as np

import style as S

STEM = "moe_drift_estimation"
MODEL = "qwen4-35b-a3b"
RUN = "c512x512__blocks__obr-s70"
KEY = "a0.5"


def _load() -> dict | None:
    path = S.RESULTS / f"{STEM}__{MODEL}__{RUN}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def heldout_figure() -> None:
    data = _load()
    if data is None:
        print(f"{STEM}: no result, skipped")
        return
    S.setup()
    rows = [r for b in data["blocks"] for r in b["experts"] if "gate_up_own" in r]
    n = np.array([r["n_a"] for r in rows], dtype=float)
    edges = np.geomspace(16, n.max() * 1.01, 14)
    mids = np.sqrt(edges[:-1] * edges[1:])
    fig, (ax, bx) = S.plt.subplots(1, 2, figsize=(6.75, 2.15), gridspec_kw={"width_ratios": [1.25, 1.0]})
    series = (
        ("gate_up_own", r"gate/up, own tokens", S.SERIES[1], "-"),
        ("gate_up_own_insample", r"gate/up, on its fitting tokens", S.MUTED, ":"),
        ("down_own", r"down, own tokens", S.SERIES[3], "--"),
    )
    for key, label, color, ls in series:
        v = np.array([r[key][KEY] for r in rows])
        med = [np.median(v[(n >= lo) & (n < hi)]) if ((n >= lo) & (n < hi)).sum() >= 10 else np.nan
               for lo, hi in zip(edges[:-1], edges[1:])]
        ax.plot(mids, med, color=color, ls=ls, marker="o", ms=2.2, lw=1.1, label=label)
    for width in (512, 2048):
        ax.axvline(width, color=S.AXIS, lw=0.8, ls=":")
    ax.axhline(1.0, color=S.INK_2, lw=0.7)
    ax.set_xscale("log")
    ax.set_xlabel(r"calibration tokens routed to the expert")
    ax.set_ylabel(r"drift term ratio $\rho(\tfrac12)$")
    ax.legend(loc="lower left", fontsize=6.5, frameon=False)
    S.panel_label(ax, r"(a) Routed experts, all blocks")

    blocks = [b["block"] for b in data["blocks"]]

    def per_block(key):
        return [np.median([r[key][KEY] for r in b["experts"] if key in r]) for b in data["blocks"]]

    bx.plot(blocks, per_block("gate_up_own"), color=S.SERIES[1], marker="o", ms=2.2, lw=1.1, label="routed gate/up, own")
    bx.plot(blocks, per_block("down_own"), color=S.SERIES[3], ls="--", marker="o", ms=2.2, lw=1.1, label="routed down, own")
    bx.plot(blocks, [b["shared_gate_up"][KEY] for b in data["blocks"]], color=S.SERIES[2], marker="s", ms=2.0, lw=0.9,
            label="shared expert")
    bx.plot(blocks, [b["attn_in"][KEY] for b in data["blocks"]], color=S.SERIES[4], marker="^", ms=2.0, lw=0.9,
            label="attention input")
    bx.axhline(1.0, color=S.INK_2, lw=0.7)
    bx.set_xlabel("block")
    bx.legend(loc="lower left", fontsize=6.5, frameon=False, ncol=2)
    bx.set_ylabel(r"held-out $\rho(\tfrac12)$")
    bx.set_ylim(0.6, 1.12)
    S.panel_label(bx, r"(b) Median per block")
    for a in (ax, bx):
        a.grid(True, color=S.GRID, lw=0.5)
    fig.tight_layout()
    S.save(fig, S.figure_name(STEM, MODEL, "heldout-drift-term"))


def main() -> None:
    S.arguments(__doc__)
    heldout_figure()


if __name__ == "__main__":
    main()
