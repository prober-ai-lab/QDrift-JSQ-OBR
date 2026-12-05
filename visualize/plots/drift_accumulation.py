# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Figures for the drift-accumulation minitest.

``input-drift-vs-depth`` (paper Fig. 2)
    Relative input drift ||dX|| / ||X|| at each block (attention input), one
    curve per compensation mode; the legend carries the end-to-end PPL.

``error-split-vs-depth`` (paper Fig. 3)
    Per compensation mode, the inherited drift E||W dx||^2, the injected error
    E||dW x_hat||^2, and the total asymmetric error E||W_hat x_hat - W x||^2,
    each normalized by E||W x||^2 and averaged over the block's layers.

``cancellable-drift-vs-depth`` (paper Fig. 4)
    Share of the inherited drift a free dense update of W could cancel, per
    layer type (OBR run), and the share actually removed by each mode,
    1 - total / (injected + inherited).

``heldout-gap-vs-depth``
    The same two shares measured on the calibration tokens and on held-out
    WikiText-2 test tokens, with the compressed weight and the update fitted on
    calibration only.  The gap between the two is how much of each correction
    is fitted to the calibration sample rather than to the drift.

    python visualize/plots/drift_accumulation.py
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import style as S
from matplotlib.ticker import MaxNLocator

STEM = "drift_accumulation"
KEYS = ("comp", "layer")
# The run the paper reports (Figs. 2-4, Appendix E): W2A16 g128, 50% SparseGPT, GPTQ,
# 128x1024 calibration, evaluated on 16 WikiText-2 test sequences of 2048 tokens.
# Older runs with other recipes share the stem, and merging them would mix recipes,
# so this one is the default input.
PAPER_INPUT = S.RESULTS / (
    "drift_accumulation__llama2-7b__rot-hadamard_128x1024"
    "__w2_g128_mr_clip_gptq_u0.5_sparsegpt__none+obr+drift.json"
)


def per_block(
    rows: list[dict], comp: str, key: str, types: set[str] | None = None
) -> tuple[list, list]:
    """Block-wise mean of ``key`` for one compensation mode."""
    values = defaultdict(list)
    for r in rows:
        if r["comp"] == comp and (types is None or r["type"] in types):
            values[r["block"]].append(r[key])
    blocks = sorted(values)
    return blocks, [float(np.mean(values[b])) for b in blocks]


def comps_of(rows: list[dict]) -> list[str]:
    """Compensation modes present, in a fixed order."""
    return [c for c in ("none", "obr", "drift") if any(r["comp"] == c for r in rows)]


def drift_figure(rows: list[dict], nll: dict, model: str) -> None:
    """Plot the relative input drift against depth."""
    fig, ax = S.plt.subplots(figsize=(3.6, 2.3))
    for comp in comps_of(rows):
        blocks, drift = per_block(rows, comp, "drift", types={"q"})
        label = S.COMP_LABEL[comp]  # perplexities (16 sequences) go in the paper caption
        ax.plot(
            blocks,
            drift,
            color=S.COMP_COLOR[comp],
            marker="o",
            markersize=2.5,
            label=label,
        )
    ax.set_yscale("log")
    ax.set_xlabel("block")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(r"$\|\Delta\|_F/\|X\|_F$ at block input")
    ax.legend(loc="lower right")
    S.save(fig, S.figure_name(STEM, model, "input-drift-vs-depth"))


def split_figure(rows: list[dict], model: str) -> None:
    """Plot the inherited, injected, and total error against depth."""
    comps = comps_of(rows)
    parts = (
        ("inherited", r"inherited $\|W\Delta x\|^2$", S.SERIES[1]),
        ("injected", r"injected $\|\Delta W\hat x\|^2$", S.SERIES[0]),
        ("total", r"total $\|\hat W\hat x-Wx\|^2$", S.INK),
    )
    fig, axes = S.plt.subplots(
        # ~6.9 in with the outside legend: one paper text width (6.75 in) at scale ~1.
        1, len(comps), figsize=(1.95 * len(comps) + 0.8, 2.3), squeeze=False, sharey=True
    )
    for ax, comp in zip(axes[0], comps):
        for key, label, color in parts:
            blocks, values = per_block(rows, comp, key)
            style = "--" if key == "total" else "-"
            ax.plot(blocks, values, color=color, linestyle=style, label=label)
        ax.set_yscale("log")
        ax.set_xlabel("block")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        S.panel_label(ax, S.COMP_LABEL[comp])
    axes[0][0].set_ylabel(r"error / $\|Wx\|^2$ (block mean)")
    ymin, ymax = axes[0][0].get_ylim()
    axes[0][0].set_ylim(ymin, ymax * 2)  # headroom so the top curves clear the top edge
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    S.save(fig, S.figure_name(STEM, model, "error-split-vs-depth"))


def cancel_figure(rows: list[dict], model: str) -> None:
    """Plot the cancellable and the removed drift against depth."""
    comps = comps_of(rows)
    source = "obr" if "obr" in comps else comps[0]
    types = [t for t in S.TYPE_ORDER if any(r["type"] == t for r in rows)]
    palette = S.SERIES + ("#6250d6",)
    fig, axes = S.plt.subplots(1, 2, figsize=(6.2, 2.3))
    for color, layer_type in zip(palette, types):
        blocks, values = per_block(rows, source, "cancel", types={layer_type})
        axes[0].plot(blocks, [100 * v for v in values], color=color, label=layer_type)
    axes[0].set_ylabel("cancellable share of $\\|W\\Delta x\\|^2$ (\\%)")
    S.panel_label(
        axes[0], f"linearly cancellable drift ({S.COMP_LABEL[source]} prefix)"
    )
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), title="layer")
    for comp in comps:
        removed = defaultdict(list)
        for r in rows:
            if r["comp"] == comp:
                removed[r["block"]].append(
                    1 - r["total"] / (r["injected"] + r["inherited"])
                )
        blocks = sorted(removed)
        axes[1].plot(
            blocks,
            [100 * np.mean(removed[b]) for b in blocks],
            color=S.COMP_COLOR[comp],
            label=S.COMP_LABEL[comp],
        )
    axes[1].axhline(0, color=S.AXIS, linewidth=0.8)
    axes[1].set_ylabel(r"error removed vs. inj. + inh. (\%)")
    S.panel_label(axes[1], r"$1-\mathrm{total}/(\mathrm{inj.}+\mathrm{inh.})$")
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for ax in axes:
        ax.set_xlabel("block")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    S.save(fig, S.figure_name(STEM, model, "cancellable-drift-vs-depth"))


def _removed(rows: list[dict], comp: str, prefix: str = "") -> tuple[list, list]:
    """Block-wise mean share of the summed error that ``comp`` removes."""
    removed = defaultdict(list)
    for r in rows:
        if r["comp"] == comp:
            summed = r[f"{prefix}injected"] + r[f"{prefix}inherited"]
            removed[r["block"]].append(1 - r[f"{prefix}total"] / summed)
    blocks = sorted(removed)
    return blocks, [100 * float(np.mean(removed[b])) for b in blocks]


def heldout_figure(rows: list[dict], model: str) -> None:
    """Plot the calibration and held-out shares of cancelled and removed drift."""
    comps = [c for c in comps_of(rows) if c != "none"]
    fig, axes = S.plt.subplots(1, 2, figsize=(6.6, 2.3))
    splits = (("", "-", "calibration"), ("held_", "--", "held-out"))
    for comp in comps:
        for prefix, style, split in splits:
            cancel = defaultdict(list)
            for r in rows:
                value = r[f"{prefix}cancel"]
                if r["comp"] == comp and not math.isnan(value):
                    cancel[r["block"]].append(value)
            blocks = sorted(cancel)
            axes[0].plot(blocks, [100 * np.mean(cancel[b]) for b in blocks],
                         color=S.COMP_COLOR[comp], linestyle=style,
                         label=f"{S.COMP_LABEL[comp]}, {split}")
            axes[1].plot(*_removed(rows, comp, prefix), color=S.COMP_COLOR[comp],
                         linestyle=style, label=f"{S.COMP_LABEL[comp]}, {split}")
    axes[0].set_ylabel("cancellable share of $\\|W\\Delta x\\|^2$ (\\%)")
    S.panel_label(axes[0], "(a) cancellable inherited drift")
    axes[1].axhline(0, color=S.AXIS, linewidth=0.8)
    axes[1].set_ylabel(r"error removed vs. inj. + inh. (\%)")
    S.panel_label(axes[1], "(b) error removed by compensation")
    for ax in axes:
        ax.set_xlabel("block")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    S.save(fig, S.figure_name(STEM, model, "heldout-gap-vs-depth"))


# Blue and orange mean OBR and the full correction in panel (a), so the parts use other slots.
SPLIT_PARTS = (
    ("inherited", r"inherited $\|W\Delta x\|^2$", "#6250d6", "-"),
    ("injected", r"injected $\|\Delta W\hat x\|^2$", S.SERIES[2], "-"),
    ("total", r"total $\|\hat W\hat x-Wx\|^2$", S.INK, "--"),
)


def drift_split_figure(rows: list[dict], model: str) -> None:
    """One text-width row: (a) the relative input drift per compensation mode, then the
    error split of Eq. split for each mode on a shared axis (replaces the separate
    input-drift and error-split figures)."""
    comps = comps_of(rows)
    fig, axes = S.plt.subplots(1, 1 + len(comps), figsize=(6.9, 1.75),
                               gridspec_kw={"wspace": 0.42})
    ax = axes[0]
    for comp in comps:
        blocks, drift = per_block(rows, comp, "drift", types={"q"})
        ax.plot(blocks, drift, color=S.COMP_COLOR[comp], marker="o", markersize=2,
                linewidth=1.3, label=S.COMP_LABEL[comp])
    ax.set_yscale("log")
    ax.set_ylabel(r"$\|\Delta\|_F/\|X\|_F$")
    S.panel_label(ax, "(a) block-input drift")
    ax.legend(loc="lower right", fontsize=6, handlelength=1.4, borderaxespad=0.2)
    split_axes = axes[1:]
    for ax in split_axes[1:]:
        ax.sharey(split_axes[0])
        ax.tick_params(axis="y", labelleft=False)
    for letter, ax, comp in zip("bcdefg", split_axes, comps):
        for key, label, color, style in SPLIT_PARTS:
            blocks, values = per_block(rows, comp, key)
            ax.plot(blocks, values, color=color, linestyle=style, linewidth=1.3, label=label)
        ax.set_yscale("log")
        short = S.COMP_LABEL[comp].replace(" correction", "")
        S.panel_label(ax, f"({letter}) {short}")
    split_axes[0].set_ylabel(r"error / $\|Wx\|^2$")
    ymin, ymax = split_axes[0].get_ylim()
    split_axes[0].set_ylim(ymin, ymax * 2)
    for ax in axes:
        ax.set_xlabel("block")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    handles, labels = split_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.62, -0.1), handlelength=2.0, columnspacing=1.2)
    S.save(fig, S.figure_name(STEM, model, "drift-and-error-split"))


def transfer_figure(rows: list[dict], model: str) -> None:
    """One text-width row: (a) the linearly cancellable share of the inherited error per
    layer type on the OBR prefix, (b) that share and (c) the share of the summed error each
    compensation removes, both on calibration (solid) and held-out (dashed) tokens
    (replaces the separate cancellable and held-out figures, whose calibration curves
    repeated each other)."""
    comps = [c for c in comps_of(rows) if c != "none"]
    source = "obr" if "obr" in comps else comps[0]
    types = [t for t in S.TYPE_ORDER if any(r["type"] == t for r in rows)]
    palette = S.SERIES + ("#6250d6",)
    fig, axes = S.plt.subplots(1, 3, figsize=(6.9, 1.85), gridspec_kw={"wspace": 0.3})
    for color, layer_type in zip(palette, types):
        blocks, values = per_block(rows, source, "cancel", types={layer_type})
        axes[0].plot(blocks, [100 * v for v in values], color=color, linewidth=1.1,
                     label=layer_type)
    axes[0].set_ylabel(r"share of $\|W\Delta x\|^2$ (\%)")
    S.panel_label(axes[0], f"(a) cancellable, by layer ({S.COMP_LABEL[source]})")
    axes[0].legend(loc="lower left", ncol=4, fontsize=5.8, handlelength=1.0,
                   columnspacing=0.6, handletextpad=0.3, borderaxespad=0.2)
    splits = (("", "-", "calibration"), ("held_", "--", "held-out"))
    for comp in comps:
        for prefix, style, _ in splits:
            cancel = defaultdict(list)
            for r in rows:
                value = r[f"{prefix}cancel"]
                if r["comp"] == comp and not math.isnan(value):
                    cancel[r["block"]].append(value)
            blocks = sorted(cancel)
            axes[1].plot(blocks, [100 * np.mean(cancel[b]) for b in blocks],
                         color=S.COMP_COLOR[comp], linestyle=style, linewidth=1.3)
            axes[2].plot(*_removed(rows, comp, prefix), color=S.COMP_COLOR[comp],
                         linestyle=style, linewidth=1.3)
    axes[1].set_ylabel(r"share of $\|W\Delta x\|^2$ (\%)")
    S.panel_label(axes[1], "(b) cancellable, own prefix")
    axes[2].axhline(0, color=S.AXIS, linewidth=0.8)
    axes[2].set_ylabel(r"removed share (\%)")
    S.panel_label(axes[2], r"(c) $1-\mathrm{total}/(\mathrm{inj.}+\mathrm{inh.})$")
    for ax in axes:
        ax.set_xlabel("block")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    handles = [S.plt.Line2D([], [], color=S.COMP_COLOR[c], label=S.COMP_LABEL[c]) for c in comps]
    handles += [S.plt.Line2D([], [], color=S.INK_2, linestyle=style, label=split)
                for _, style, split in splits]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.66, -0.1), handlelength=2.0, columnspacing=1.2)
    S.save(fig, S.figure_name(STEM, model, "cancellable-and-heldout"))


def main() -> None:
    """Render the paper's two figures of this minitest (the four single-purpose figures
    are kept as functions for reference)."""
    args = S.arguments(__doc__.split("\n\n")[0])
    S.setup()
    if not args.inputs and args.model == "llama2-7b":
        args.inputs = [str(PAPER_INPUT)]
    payloads = S.load(STEM, args)
    rows = S.table(payloads, "rows", KEYS)
    drift_split_figure(rows, args.model)
    transfer_figure(rows, args.model)


if __name__ == "__main__":
    main()
