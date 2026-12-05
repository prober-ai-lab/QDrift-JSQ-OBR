# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Figures for QDrift's constant-alpha grid, read from the main campaign results.

Unlike the minitest figures, this script reads ``results/v2/`` run records
(one per alpha) rather than ``results/minitests/``.

QDrift is the ``qdrift-auto`` run (per-layer alpha set by ``--mix-rule auto``); the constant-alpha grid exists for LLaMA-2-7B.

``delta-vs-obr`` (all models)
    Test perplexity of QDrift and of the pure asymmetric target (alpha = 1),
    relative to OBR, for every row of the main table.

``alpha-profiles`` (LLaMA-2-7B)
    Validation PPL / OBR along the constant-alpha grid, with QDrift's
    per-layer alpha placed at its mean.

``localization`` (LLaMA-2-7B, W4A4KV4 70%)
    Test-perplexity change against OBR when the pure asymmetric target is
    applied to a subset of the layers only (Table 2 as a figure).

    python visualize/plots/mixture_grid.py --model llama2-7b --sweep w4a4
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys

import style as S
from matplotlib.ticker import FormatStrFormatter, NullFormatter

sys.path.insert(0, str(S.ROOT / "visualize" / "tables"))
import paper_tables as P  # noqa: E402
import tablekit as T  # noqa: E402

RESULTS_V2 = S.RESULTS_ROOT / "v2"


def _alpha_of(name: str) -> float | None:
    """Parse the constant alpha from a run file name; None if not a grid point.

    ``..._seq_seed42``      -> OBR baseline, alpha = 0
    ``..._qdrift-a0.25_seed42`` -> alpha = 0.25
    ``..._qdrift_seed42``   -> the pure asymmetric target, alpha = 1
    """
    if "_seq_seed42" in name:
        return 0.0
    match = re.search(r"_qdrift-a([0-9.]+)_seed42", name)
    if match:
        return float(match.group(1))
    if "_qdrift_seed42" in name:
        return 1.0
    return None


def load_points(model: str, setting: str, calib: str = f"c{P.MIX}") -> list[dict]:
    """Every constant-alpha point for one model and setting.

    Returns dicts with ``alpha``, ``test`` and ``val`` perplexity.
    """
    pattern = f"{model}_*_{setting}_{calib}_*seed42.json"
    points: dict[float, dict] = {}
    for path in sorted(RESULTS_V2.glob(pattern)):
        alpha = _alpha_of(path.name)
        if alpha is None:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        ppl = payload.get("ppl", {})
        test = ppl.get("wikitext2")
        val = ppl.get("wikitext2_val")
        if test is None or val is None:
            continue
        points[alpha] = {"alpha": alpha, "test": float(test), "val": float(val)}
        print(f"read {path.name}: a={alpha} test={test:.2f} val={val:.2f}")
    return list(points.values())


def _auto_record(model: str, setting: str, need_ppl: bool = True) -> dict | None:
    """QDrift's seed-42 record; the mixture weights do not need a perplexity."""
    path = RESULTS_V2 / f"{model}_obr_{setting}_c{P.MIX}_{T.AUTO_TAG}_seed42.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    has_ppl = (record.get("ppl") or {}).get("wikitext2") is not None
    return record if has_ppl or not need_ppl else None


def _sparsity_rows(model: str, quant: str) -> list[dict]:
    """Per unstructured sparsity: OBR, the pure target, the validation-selected grid point
    (with its alpha) and QDrift, test PPL, all on the mixed set."""
    pattern = re.compile(rf"_{quant}_s(\d+)_c{P.MIX}_")
    sparsities = sorted(
        {
            int(match.group(1))
            for path in RESULTS_V2.glob(f"{model}_*_{quant}_s*_c{P.MIX}_*seed42.json")
            if (match := pattern.search(path.name))
        }
    )
    rows = []
    for s in sparsities:
        points = load_points(model, f"{quant}_s{s}")
        by_alpha = {p["alpha"]: p for p in points}
        obr = by_alpha.get(0.0)
        complete = set(P.GRID_ALPHAS) <= set(by_alpha)
        selected = min(points, key=lambda p: p["val"]) if points and complete else None
        if obr is None:
            continue
        pure = by_alpha.get(1.0)
        auto = _auto_record(model, f"{quant}_s{s}")
        rows.append(
            {
                "s": s / 100,
                "obr": obr["test"],
                "selected": selected["test"] if selected else None,
                "pure": pure["test"] if pure else None,
                "auto": auto["ppl"]["wikitext2"] if auto else None,
                "alpha": selected["alpha"] if selected else None,
            }
        )
    return rows


def _draw_ppl_vs_sparsity(ax, model: str, quant: str, pairwise: bool = True,
                          alpha_offsets: dict | None = None, pairwise_legend: bool = True,
                          note_size: float = 6) -> bool:
    """Test perplexity against sparsity on ``ax``: OBR, the pure target, the best grid
    point (annotated with its alpha) and QDrift; optionally the pairwise 4:8 points as
    hollow markers at s = 0.5.  False when fewer than two sparsities are measured."""
    rows = _sparsity_rows(model, quant)
    if len(rows) < 2:
        print(f"ppl-vs-sparsity: only {len(rows)} sparsities for {quant}, skipping")
        return False
    xs = [r["s"] for r in rows]
    ax.plot(xs, [r["obr"] for r in rows], color=S.COMP_COLOR["obr"],
            marker="s", label="OBR")
    if all(r["pure"] is not None for r in rows):
        ax.plot(xs, [r["pure"] for r in rows], color=S.MUTED, marker="^",
                linestyle="--", label=r"pure asymmetric ($\alpha{=}1$)")
    if all(r["selected"] is not None for r in rows):  # only once every grid is complete
        ax.plot(xs, [r["selected"] for r in rows], color=S.SERIES[2], marker="D",
                markersize=3.5, linestyle=":", label=r"best global $\alpha$ (grid)")
        for r in rows:
            offset = (alpha_offsets or {}).get(round(r["s"], 2), (4, -10))
            ax.annotate(f"$\\alpha{{=}}{r['alpha']:g}$", (r["s"], r["selected"]),
                        textcoords="offset points", xytext=offset, fontsize=note_size,
                        color=S.SERIES[2])
    if all(r["auto"] is not None for r in rows):
        ax.plot(xs, [r["auto"] for r in rows], color=S.COMP_COLOR["drift"],
                marker="o", label="QDrift")
    pair = {p["alpha"]: p for p in load_points(model, f"{quant}_4to8p-obs")} if pairwise else {}
    pair_auto = _auto_record(model, f"{quant}_4to8p-obs") if pairwise else None
    if 0.0 in pair and pair_auto is not None:
        for y, color, marker in ((pair[0.0]["test"], S.COMP_COLOR["obr"], "s"),
                                 (pair_auto["ppl"]["wikitext2"], S.COMP_COLOR["drift"], "o")):
            ax.plot(0.5, y, marker=marker, markersize=5, markerfacecolor="white",
                    markeredgecolor=color, linestyle="none", zorder=4)
        ax.annotate("pairwise 4:8", (0.5, pair[0.0]["test"]), textcoords="offset points",
                    xytext=(5, 2), fontsize=note_size, color=S.INK_2)
        if pairwise_legend:
            ax.plot([], [], marker="o", markersize=5, markerfacecolor="white",
                    markeredgecolor=S.INK_2, linestyle="none", label="pairwise 4:8 (hollow)")
    ax.set_xlabel("sparsity $s$")
    ax.set_ylabel("WikiText-2 perplexity")
    ax.set_xticks(xs)
    ax.legend(loc="upper left")
    return True


def ppl_vs_sparsity(model: str, quant: str) -> None:
    """Test perplexity against sparsity for one bit-width (``_draw_ppl_vs_sparsity``).
    The pure target crossing above OBR at high sparsity is the overfitting story."""
    fig, ax = S.plt.subplots(figsize=(3.4, 2.0))
    if _draw_ppl_vs_sparsity(ax, model, quant):
        S.save(fig, _name(model, "ppl-vs-sparsity", quant))
    else:
        S.plt.close(fig)


PROFILE_MODELS = ("llama2-7b",)
PROFILE_SETTINGS = (
    "w4a16_s50", "w4a16_s70", "w4a4_s50", "w4a4_s60", "w4a4_s70", "w2a16_s50",
)
# Settings get their own palette (blue/orange mean OBR/QDrift everywhere else):
# colour = quantization setting, line style and marker = sparsity.
PROFILE_COLOR = {"w4a4": S.SERIES[2], "w4a16": S.SERIES[3], "w2a16": S.SERIES[4]}
PROFILE_STYLE = {"50": ("-", "o"), "60": ("-.", "s"), "70": ("--", "^")}


def _layer_local_steps() -> list[float]:
    """Held-out layer-local optimal step per support (Appendix B, ``feasible_summary``)."""
    import paper_numbers as N  # noqa: E402  (tables dir is on sys.path)

    return [s["held"] for s in N.feasible_summary()]


# Teaser panel (a): three settings, labelled on the curve (alpha, ratio offset in points).
TEASER_SETTINGS = {"w4a4_s50": (0.75, (2, 4)), "w4a4_s70": (0.25, (4, -12)),
                   "w2a16_s50": (0.75, (2, -11))}


def _draw_alpha_profile(ax, model: str, held: list[float],
                        settings: tuple[str, ...] = PROFILE_SETTINGS, inline: dict | None = None) -> dict:
    """Validation PPL / OBR against a global alpha on ``ax``, one curve per setting; the
    filled marker is each curve's minimum, QDrift's ratio a tick at the right edge, and
    the band the layer-local optimal step.  Returns legend handles by setting."""
    handles = {}
    for setting in settings:
        line = sorted(load_points(model, setting), key=lambda p: p["alpha"])
        obr = next((p for p in line if p["alpha"] == 0.0), None)
        if obr is None or len(line) < 3:
            continue
        quant, _, sparsity = setting.partition("_s")
        style, marker = PROFILE_STYLE[sparsity]
        color = PROFILE_COLOR[quant]
        alphas = [p["alpha"] for p in line]
        ratios = [p["val"] / obr["val"] for p in line]
        (handle,) = ax.plot(alphas, ratios, color=color, linestyle=style, marker=marker,
                            markersize=3, markerfacecolor="white")
        best = min(range(len(line)), key=lambda i: ratios[i])
        ax.plot(alphas[best], ratios[best], color=color, marker=marker,
                markersize=4.5, linestyle="none")
        auto = _auto_record(model, setting)
        if auto is not None:
            ax.plot([1.07, 1.15], [auto["ppl"]["wikitext2_val"] / obr["val"]] * 2,
                    color=color, linewidth=1.6, solid_capstyle="butt", clip_on=False)
        handles.setdefault(_pretty(setting).replace(r"\% sparsity", r"\%"), handle)
        if inline and setting in inline:
            at, offset = inline[setting]
            k = min(range(len(alphas)), key=lambda i: abs(alphas[i] - at))
            ax.annotate(_pretty(setting).replace(r"\% sparsity", r"\%"), (alphas[k], ratios[k]),
                        textcoords="offset points", xytext=offset, fontsize=6, color=color)
    if held:
        ax.axvspan(min(held), max(held), color=S.NEUTRAL, zorder=0)
        ax.annotate("layer-local\noptimal step", ((min(held) + max(held)) / 2, 0.97),
                    xycoords=("data", "axes fraction"), ha="center", va="top",
                    fontsize=5.5, color=S.INK_2)
    ax.annotate("QDrift", (1.11, 0.97), xycoords=("data", "axes fraction"),
                ha="center", va="top", fontsize=5.5, color=S.INK_2)
    ax.set_xlim(-0.04, 1.17)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.axhline(1.0, color=S.INK_2, linewidth=0.8)
    ax.set_yscale("log")
    ax.set_ylim(0.43, 2.0)
    ax.set_yticks([0.5, 0.7, 1.0, 1.5, 2.0])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"global asymmetric weight $\alpha$")
    ax.set_ylabel("validation PPL / OBR")
    return handles


def alpha_profiles() -> None:
    """Validation perplexity relative to OBR against a constant alpha (LLaMA-2-7B, the
    constant-alpha grid), drawn by ``_draw_alpha_profile``."""
    fig, ax = S.plt.subplots(figsize=(3.4, 2.0))
    handles = _draw_alpha_profile(ax, PROFILE_MODELS[0], _layer_local_steps())
    fig.legend(handles.values(), handles.keys(), loc="upper center",
               bbox_to_anchor=(0.5, -0.07), ncol=3, frameon=False, fontsize=6.5,
               handlelength=2.2, columnspacing=1.0)
    S.save(fig, "results__mixture_grid__llama2-7b__alpha-profiles")


# Teaser panel (a): one row per W4A4KV4 support, (feasible_summary key, grid setting, label).
GAP_ROWS = (("s50", "w4a4_s50", r"50\%"), ("s60", "w4a4_s60", r"60\%"),
            ("s70", "w4a4_s70", r"70\%"), ("4to8p", "w4a4_4to8p-obs", "4:8p"))
LAYER_LOCAL_COLOR = S.INK_2      # neutral: blue/orange are reserved for OBR/QDrift
GLOBAL_COLOR = S.SERIES[2]       # the "best fixed grid point" colour of panel (b)


def _alpha_gap_rows(model: str) -> list[dict]:
    """Per W4A4KV4 support: the layer-local optimal step (``feasible_summary``), the best
    global alpha (grid point with the lowest validation PPL, mixed set) and QDrift's mean
    alpha_g (``T.mean_alpha``, the source of the ``mean-alpha`` numbers).  A support without
    a feasible entry, a complete grid or a QDrift record is skipped (and reported)."""
    import paper_numbers as N  # noqa: E402  (tables dir is on sys.path)

    held = {s["key"]: s["held"] for s in N.feasible_summary()}
    rows = []
    for key, setting, label in GAP_ROWS:
        points = load_points(model, setting)
        complete = set(P.GRID_ALPHAS) <= {p["alpha"] for p in points}
        auto = _auto_record(model, setting)
        mean = T.mean_alpha(auto) if auto is not None else None
        if key not in held or not complete or mean is None:
            print(f"  alpha gap: drop {setting} (feasible={key in held}, grid={complete}, "
                  f"auto={mean is not None})")
            continue
        best = min(points, key=lambda p: p["val"])
        rows.append({"label": label, "setting": setting, "layer": held[key],
                     "global": best["alpha"], "qdrift": mean})
        print(f"  alpha gap {setting}: layer-local {held[key]:.2f}, best global "
              f"{best['alpha']:g}, QDrift mean alpha_g {mean:.2f}")
    return rows


def _draw_alpha_gap(ax, model: str) -> bool:
    """Dumbbell per W4A4KV4 support on a shared alpha axis in [0, 1]: hollow = layer-local
    optimal step, filled = best global alpha, joined by a line; orange = QDrift's mean
    alpha_g."""
    rows = _alpha_gap_rows(model)
    if not rows:
        return False
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        ax.plot([r["global"], r["layer"]], [y, y], color=S.AXIS, linewidth=1.4, zorder=1)
        ax.plot(r["layer"], y, marker="D", markersize=4.5, markerfacecolor="white",
                markeredgecolor=LAYER_LOCAL_COLOR, markeredgewidth=1.0, linestyle="none", zorder=3)
        ax.plot(r["global"], y, marker="s", markersize=4.5, color=GLOBAL_COLOR,
                linestyle="none", zorder=3)
        ax.plot(r["qdrift"], y, marker="o", markersize=4.5, color=S.COMP_COLOR["drift"],
                linestyle="none", zorder=4)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks(ys, [r["label"] for r in rows])
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"weight $\alpha$ of the drift correction")
    ax.set_ylabel("W4A4KV4", fontsize=7)
    handles = [
        S.plt.Line2D([], [], marker="D", markersize=4.5, markerfacecolor="white",
                     markeredgecolor=LAYER_LOCAL_COLOR, linestyle="none",
                     label="layer-local optimal step"),
        S.plt.Line2D([], [], marker="s", markersize=4.5, color=GLOBAL_COLOR, linestyle="none",
                     label=r"best global $\alpha$"),
        S.plt.Line2D([], [], marker="o", markersize=4.5, color=S.COMP_COLOR["drift"],
                     linestyle="none", label=r"QDrift, mean $\alpha_g$"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.42, -0.5), ncol=3,
              fontsize=TEASER_NOTE, frameon=False, handletextpad=0.3, columnspacing=0.7)
    return True


# Smallest teaser text: the PDF is placed at column width (~0.94 scale), so 6.6 pt prints >= 6 pt.
TEASER_NOTE = 6.6
# Teaser panel (b): alpha-label offsets (points) by sparsity, clear of the axis and markers.
TEASER_ALPHA_OFFSETS = {0.5: (7, 5), 0.6: (-30, 6), 0.7: (7, -3)}


def teaser(model: str = "llama2-7b", quant: str = "w4a4") -> None:
    """Two stacked panels for the first page: (a) per W4A4KV4 support, the layer-local
    optimal step against the best global alpha and QDrift's mean alpha_g (the model wants
    much less than each layer), (b) QDrift against OBR, the pure target and the best global
    weight across sparsity."""
    fig = S.plt.figure(figsize=(3.4, 3.45))
    grid = fig.add_gridspec(2, 1, height_ratios=[0.62, 1.0], hspace=0.95)
    ax_a, ax_b = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    if not _draw_alpha_gap(ax_a, model):
        S.plt.close(fig)
        return
    S.panel_label(ax_a, "(a) layer-optimal vs model-optimal correction")
    # The pairwise 4:8 points would sit at s = 0.5 next to the unstructured ones; they are
    # in Table 1, so the teaser keeps one sparsity axis.
    if not _draw_ppl_vs_sparsity(ax_b, model, quant, pairwise=False,
                                 alpha_offsets=TEASER_ALPHA_OFFSETS, note_size=TEASER_NOTE):
        S.plt.close(fig)
        return
    ax_b.legend(loc="upper left", fontsize=TEASER_NOTE)
    S.panel_label(ax_b, r"(b) QDrift against OBR, " + _pretty(quant))
    S.save(fig, f"results__mixture_grid__{model}__teaser-{quant}")


MODEL_TITLE = {"llama2-7b": "LLaMA-2-7B", "llama3.1-8b": "LLaMA-3.1-8B"}
WORSE = "#e34948"


def _sparsity_tick(pattern: str) -> str:
    """``s70`` -> ``70%``; 4:8 patterns -> ``4:8p`` (every layer) / ``4:8m`` (mixed)."""
    if pattern.startswith("4to8"):
        return P._nm_label(pattern, "4:8p", "4:8m")
    return rf"{pattern[1:]}\%"


def delta_vs_obr() -> None:
    """QDrift against OBR on the same mixed set, every main-table row.

    One panel per model on a shared log axis of test PPL / OBR (mixed set), so OBR
    on the mixed set is 1.  The filled circle is QDrift, labelled with its change; the
    hollow square is OBR under its own WikiText-2 protocol.
    """
    runs = T.load_runs()
    models = list(dict.fromkeys(m for m, _, _ in P.MAIN_SPEC))
    widths = [sum(m == model for m, _, _ in P.MAIN_SPEC) for model in models]
    fig, axes = S.plt.subplots(
        1, len(models), figsize=(7.7, 2.0), sharey=True, squeeze=False,
        gridspec_kw={"width_ratios": widths},
    )
    for ax, model in zip(axes[0], models):
        ticks, groups = [], {}
        prev = None  # (ratio, staggered) of the left neighbour's label
        for x, (_, bits, pattern) in enumerate(
            spec for spec in P.MAIN_SPEC if spec[0] == model
        ):
            ticks.append(_sparsity_tick(pattern))
            groups.setdefault(bits, []).append(x)
            own, sel = T.head_pair(runs, model, bits, pattern)
            obr = runs.get((model, bits, pattern, P.MIX), {}).get("seq")
            if obr is None:
                continue
            base = obr["ppl"]["wikitext2"]
            if own is not None:
                ax.plot(x, own["ppl"]["wikitext2"] / base, marker="s", markersize=4,
                        linestyle="none", markerfacecolor="white",
                        markeredgecolor=S.COMP_COLOR["obr"])
            if sel is None:
                print(f"  pending delta-vs-obr point {model} {bits} {pattern}")
                continue
            ratio = sel["ppl"]["wikitext2"] / base
            ax.plot(x, ratio, marker="o", markersize=5, linestyle="none",
                    color=S.COMP_COLOR["drift"])
            # Two labels at about the same height would run into each other:
            # drop the right one below its neighbour.
            stagger = (prev is not None and not prev[1]
                       and abs(math.log(ratio / prev[0])) < 0.06)
            pct = 100 * (ratio - 1)
            ax.annotate(rf"${pct:+.0f}$\%" if abs(pct) >= 1 else rf"${pct:+.1f}$\%", (x, ratio),
                        textcoords="offset points", xytext=(0, -17 if stagger else -10),
                        ha="center", fontsize=6, color=S.INK_2)
            prev = (ratio, stagger)
        ax.axhline(1.0, color=S.COMP_COLOR["obr"], linewidth=1.0)
        ax.set_xticks(range(len(ticks)), ticks)
        ax.set_xlim(-0.6, len(ticks) - 0.4)
        ax.tick_params(axis="x", labelsize=6)
        for label, xs in groups.items():
            ax.annotate(T.BITS_LABEL[label].replace(" g128", ""), ((xs[0] + xs[-1]) / 2, -0.17), xycoords=("data", "axes fraction"),
                        ha="center", va="top", fontsize=6, color=S.INK_2)
            ax.annotate("", (xs[0] - 0.3, -0.15), (xs[-1] + 0.3, -0.15),
                        xycoords=("data", "axes fraction"),
                        arrowprops={"arrowstyle": "-", "color": S.AXIS, "linewidth": 0.8})
        S.panel_label(ax, P.MODEL_DISP[model])
    ax = axes[0][0]
    ax.set_yscale("log")
    ax.set_ylim(0.21, 2.5)
    ax.set_yticks([0.3, 0.5, 0.7, 1.0, 1.5, 2.0])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("test PPL / OBR (mixed set = 1)")
    handles = [
        S.plt.Line2D([], [], color=S.COMP_COLOR["drift"], marker="o", linestyle="none",
                     label="QDrift (mixed set)"),
        S.plt.Line2D([], [], color=S.COMP_COLOR["obr"], marker="s", linestyle="none",
                     markerfacecolor="white", label="OBR (own WikiText-2 protocol)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.06),
               ncol=2, frameon=False)
    S.save(fig, "results__mixture_grid__all__delta-vs-obr")


LOCALIZATION_ORDER = (
    "blocks 0--3", "blocks 0--7", "blocks 0--11", "blocks 0--15", "all blocks",
    "blocks 8--31", "attention only", "MLP gate/up-proj only", "MLP down-proj only",
)


# Axis labels of the localization rows: block ranges and sublayer groups.
LOCALIZATION_SHORT = {
    "blocks 0--3": "0–3", "blocks 0--7": "0–7", "blocks 0--11": "0–11",
    "blocks 0--15": "0–15", "all blocks": "all", "blocks 8--31": "8–31",
    "attention only": "q/k/v + out", "MLP gate/up-proj only": "gate/up",
    "MLP down-proj only": "down",
}


LOCALIZATION_BLOCKS = {"blocks 0--3", "blocks 0--7", "blocks 0--11", "blocks 0--15",
                       "all blocks", "blocks 8--31"}
LOCALIZATION_CLIP = 230.0


def _localization_records() -> tuple[dict, list[str]] | None:
    """Localized pure-target runs by row label, and the rows present in display order."""
    tags = dict(P.LOCALIZATION_ROWS)
    records = {}
    for label in ("none (OBR)",) + LOCALIZATION_ORDER:
        path = T.RESULTS_V2 / f"{P.LOCALIZATION_BASE}_{tags[label]}_seed42.json"
        if path.exists():
            records[label] = json.loads(path.read_text(encoding="utf-8"))
    labels = [label for label in LOCALIZATION_ORDER if label in records]
    if records.get("none (OBR)") is None or len(labels) < 3:
        print("localization: the localized runs are missing, skipping")
        return None
    return records, labels


def _localization_panels(labels: list[str]) -> list[list[str]]:
    """Block ranges and layer types are different series: one panel each."""
    panels = [[l for l in labels if l in LOCALIZATION_BLOCKS],
              [l for l in labels if l not in LOCALIZATION_BLOCKS]]
    return [p for p in panels if p]


def _draw_localization(axes, records: dict, panels: list[list[str]],
                       titles=("blocks", "layer type")) -> None:
    """Horizontal bars of the test-PPL change against OBR, one axis per panel, on a linear
    axis; a run beyond CLIP is clipped at the edge and labelled with its perplexity."""
    obr = records["none (OBR)"]
    clip = LOCALIZATION_CLIP
    for ax, rows, title in zip(axes, panels, titles):
        deltas = [T.delta_vs_obr(records[label], obr) for label in rows]
        ys = list(range(len(rows)))[::-1]
        colors = [S.SERIES[0] if d < 0 else WORSE for d in deltas]
        ax.barh(ys, [min(d, clip) for d in deltas], color=colors, height=0.62)
        for y, d, label in zip(ys, deltas, rows):
            if d > clip:
                ppl = records[label]["ppl"]["wikitext2"]
                ax.annotate(rf"collapse ({ppl:.0f})" if d > 5000 else rf"${d:+.0f}$\% ({ppl:.0f})",
                            (clip, y), textcoords="offset points", xytext=(-3, 0),
                            ha="right", va="center", fontsize=6.5, color="white")
            else:
                ax.annotate(rf"${d:+.0f}$\%", (max(d, 0.0), y), textcoords="offset points",
                            xytext=(3, 0), ha="left", va="center", fontsize=7, color=S.INK_2)
        ax.axvline(0, color=S.INK_2, linewidth=0.8)
        ax.set_xlim(-45, clip)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(ys, [LOCALIZATION_SHORT[label] for label in rows])
        ax.tick_params(axis="y", labelsize=7.5, labelcolor=S.INK_2)
        ax.grid(axis="y", visible=False)
        ax.set_ylabel(title)
    axes[-1].set_xlabel(r"test PPL change vs. OBR (\%)")


def localization() -> None:
    """Change of test PPL against OBR with the pure target on a subset of layers."""
    found = _localization_records()
    if found is None:
        return
    records, labels = found
    panels = _localization_panels(labels)
    fig, axes = S.plt.subplots(
        len(panels), 1, figsize=(2.75, 2.1), sharex=True, squeeze=False,
        gridspec_kw={"height_ratios": [len(p) for p in panels], "hspace": 0.12},
    )
    _draw_localization(list(axes[:, 0]), records, panels)
    S.save(fig, "results__mixture_grid__llama2-7b__localization-w4a4-s70")


# QDrift's alpha_g against depth: the settings of paper_numbers.ALPHA_PROFILE_SPEC.
ALPHA_PROFILE_MODELS = tuple(P.MODEL_DISP)


def _alpha_profiles(bits: str, pattern: str) -> dict:
    """QDrift's ``{(block, group): alpha_g}`` per model with per-layer weights."""
    runs = T.load_runs()
    profiles = {}
    for model in ALPHA_PROFILE_MODELS:
        _, sel = T.head_pair(runs, model, bits, pattern)
        alphas = T.group_alphas(sel) if sel is not None else None
        if alphas:
            profiles[model] = alphas
    return profiles


def _draw_alpha_depth(axes, profiles: dict, bins: int = 4, xlabel_axes=None,
                      ylabel_axes=None) -> None:
    """alpha_g against relative depth, one axis per layer group: per model, the mean over
    each quarter of the blocks (line) and every block's value (faint points)."""
    centers = [(i + 0.5) / bins for i in range(bins)]
    for ax, (group, title) in zip(axes, T.ALPHA_GROUPS):
        for i, (model, alphas) in enumerate(profiles.items()):
            n_blocks = 1 + max(b for b, _ in alphas)
            blocks = sorted(b for b, g in alphas if g == group)
            depth = [(b + 0.5) / n_blocks for b in blocks]
            values = [alphas[(b, group)] for b in blocks]
            ax.scatter(depth, values, s=3, color=S.SERIES[i], alpha=0.25, linewidths=0)
            means = []
            for k in range(bins):
                part = [v for d, v in zip(depth, values) if k / bins <= d < (k + 1) / bins]
                means.append(sum(part) / len(part) if part else float("nan"))
            ax.plot(centers, means, color=S.SERIES[i], marker="o", markersize=3, linewidth=1.2,
                    label=P.MODEL_DISP[model])
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.text(0.03, 0.97, title, transform=ax.transAxes, ha="left", va="top", fontsize=7.5,
                color=S.INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5,
                                   "alpha": 0.8})
    for ax in (xlabel_axes if xlabel_axes is not None else axes):
        ax.set_xlabel("relative depth")
    for ax in (ylabel_axes if ylabel_axes is not None else axes[:1]):
        ax.set_ylabel(r"$\alpha_g$")


def alpha_depth(bits: str = "W4A4", pattern: str = "s70", bins: int = 4) -> None:
    """alpha_g chosen by QDrift against depth, one panel per layer group, on relative depth
    so that 32- and 40-block models share an axis (mixed calibration, seed 42)."""
    profiles = _alpha_profiles(bits, pattern)
    if not profiles:
        print("alpha_depth: no QDrift run with per-layer weights, skipping")
        return
    fig, axes = S.plt.subplots(1, len(T.ALPHA_GROUPS), figsize=(6.9, 1.45), sharey=True)
    _draw_alpha_depth(list(axes), profiles, bins)
    axes[-1].legend(loc="upper right", fontsize=6.5, frameon=False)
    S.save(fig, f"results__mixture_grid__all__alpha-vs-depth-{bits.lower()}-{pattern}")


def correction_map(bits: str = "W4A4", pattern: str = "s70") -> None:
    """Where the drift correction pays off, and where QDrift puts it (W4A4KV4, 70%).

    (a) LLaMA-2-7B: change of test PPL against OBR with the pure target on a subset of the
    layers (block ranges, layer types).  (b) QDrift's alpha_g against relative depth, one
    panel per layer group, per model.  One text-width figure so the two read together."""
    found = _localization_records()
    profiles = _alpha_profiles(bits, pattern)
    if found is None or not profiles:
        print("correction_map: localization runs or alpha_g missing, skipping")
        return
    records, labels = found
    panels = _localization_panels(labels)
    fig = S.plt.figure(figsize=(6.9, 2.05))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.22)
    left = outer[0].subgridspec(len(panels), 1, height_ratios=[len(p) for p in panels],
                                hspace=0.12)
    loc_axes = [fig.add_subplot(left[i]) for i in range(len(panels))]
    for ax in loc_axes[1:]:
        ax.sharex(loc_axes[0])
    for ax in loc_axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False)
    _draw_localization(loc_axes, records, panels)
    loc_axes[0].set_title(r"(a) pure asymmetric target on part of LLaMA-2-7B", loc="left")

    right = outer[1].subgridspec(2, 2, hspace=0.18, wspace=0.12)
    a_axes = [fig.add_subplot(right[i // 2, i % 2]) for i in range(4)]
    for ax in a_axes[1:]:
        ax.sharex(a_axes[0])
        ax.sharey(a_axes[0])
    for ax in a_axes[:2]:
        ax.tick_params(axis="x", labelbottom=False)
    for ax in a_axes[1::2]:
        ax.tick_params(axis="y", labelleft=False)
    _draw_alpha_depth(a_axes, profiles, xlabel_axes=a_axes[2:], ylabel_axes=a_axes[::2])
    a_axes[0].set_title(r"(b) QDrift's weights $\alpha_g$", loc="left")
    # gate/up is near 0 past the first quarter, so its upper right is free for the legend.
    a_axes[2].legend(loc="upper right", fontsize=6.3, frameon=True, framealpha=0.85,
                     edgecolor="none", handlelength=1.2, handletextpad=0.3, borderpad=0.2,
                     labelspacing=0.2)
    S.save(fig, f"results__mixture_grid__all__correction-map-{bits.lower()}-{pattern}")


def _pretty(setting: str) -> str:
    """``w4a4_s70`` -> ``W4A4KV4, 70% sparsity``."""
    quant, _, sp = setting.partition("_s")
    bits = {"w4a4": "W4A4KV4", "w4a16": "W4A16", "w2a16": "W2A16"}.get(quant, quant)
    return rf"{bits}, {int(sp)}\% sparsity" if sp.isdigit() else bits


def _name(model: str, content: str, setting: str) -> str:
    return f"results__mixture_grid__{model}__{content}-{setting.replace('_', '-')}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="llama2-7b")
    parser.add_argument(
        "--sweep", default="w4a4", help="bit-width tag of the PPL-vs-sparsity figure"
    )
    args = parser.parse_args()
    S.setup()
    ppl_vs_sparsity(args.model, args.sweep)


if __name__ == "__main__":
    main()
