# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Figure for the alpha-specificity minitest (minitests/alpha_specificity.py).

``groups``
    (a) Measured held-out KL to the full-precision model, relative to OBR's target
    (a = 0), when one layer group's target moves to W + a delta (QDRIFT_KL_PROBE run,
    LLaMA-2-7B W4A4KV4 70 %): one curve per grid weight, the group with the largest
    drop among those whose measured best weight it is.  (b) Where each group's
    measured best weight lies, stacked by layer type.  (c) The share of the summed
    per-group KL reduction (Gauss-Newton model of each auto run) that the best single
    shared weight keeps, per model and setting.

    python visualize/plots/alpha_specificity.py
"""

from __future__ import annotations

import json

import style as S

STEM = "alpha_specificity"
PROBE_SETTING = "w4a4_s70"
TYPES = (("qkv", "q/k/v"), ("o", "o"), ("gateup", "gate/up"), ("down", "down"))
MODELS = (("llama2-7b", "LLaMA-2-7B"), ("llama3.1-8b", "LLaMA-3.1-8B"), ("llama2-13b", "LLaMA-2-13B"))
SETTINGS = (("w4a4_s50", r"50\%"), ("w4a4_s60", r"60\%"), ("w4a4_s70", r"70\%"),
            ("w4a4_4to8p-obs", "4:8p"), ("w2a16_s50", r"W2 50\%"))


def _load(model: str, setting: str) -> dict | None:
    path = S.RESULTS / f"{STEM}__{model}__{setting}__groups__auto.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _probe(model: str = "llama2-7b") -> dict | None:
    path = S.RESULTS / f"{STEM}__{model}__{PROBE_SETTING}__groups__probe.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def groups_figure() -> None:
    S.setup()
    probe = _probe()
    panels = 3 if probe else 1
    fig, axes = S.plt.subplots(1, panels, figsize=(6.75 if probe else 2.6, 2.15),
                               gridspec_kw={"width_ratios": [1.15, 0.9, 1.25][-panels:]})
    axes = list(axes) if panels > 1 else [axes]
    if probe:
        rows = [r for r in probe["rows"] if "kl_probe" in r]
        grid = sorted(float(a) for a in rows[0]["kl_probe"])

        def rel(r, a):
            return 100.0 * (r["kl_probe"][f"{a:g}"] - r["kl_probe"]["0"]) / r["kl_probe"]["0"]

        best = {id(r): min(grid, key=lambda a: r["kl_probe"][f"{a:g}"]) for r in rows}
        ax = axes[0]
        for i, a_star in enumerate(grid):
            pool = [r for r in rows if best[id(r)] == a_star]
            if not pool:
                continue
            r = min(pool, key=lambda r: min(rel(r, a) for a in grid))
            label = dict(TYPES)[r["type"]]
            ys = [rel(r, a) for a in grid]
            ax.plot(grid, ys, marker="o", color=S.SERIES[i % len(S.SERIES)],
                    label=rf"block {r['block']} {label}")
            ax.plot([a_star], [rel(r, a_star)], marker="o", markersize=7, markerfacecolor="none",
                    color=S.SERIES[i % len(S.SERIES)])
        ax.axhline(0.0, color=S.AXIS, linewidth=0.8)
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + 0.55 * (high - low))  # room for the legend
        ax.set_xlabel(r"weight $a$ of the group's correction")
        ax.set_ylabel(r"held-out KL change (\%)")
        ax.legend(loc="upper left", handlelength=1.2, borderaxespad=0.2)
        S.panel_label(ax, "(a) one group at a time")

        ax = axes[1]
        bottom = [0.0] * len(grid)
        for j, (t, label) in enumerate(TYPES):
            counts = [sum(1 for r in rows if r["type"] == t and best[id(r)] == a) for a in grid]
            ax.bar(range(len(grid)), counts, bottom=bottom, color=S.SERIES[j], width=0.7, label=label)
            bottom = [b + c for b, c in zip(bottom, counts)]
        ax.set_xticks(range(len(grid)), [f"{a:g}" for a in grid])
        ax.set_xlabel(r"measured best $a$")
        ax.set_ylabel("layer groups")
        ax.set_ylim(0, 1.32 * max(bottom))
        ax.legend(loc="upper center", ncol=4, handlelength=0.8, columnspacing=0.6, handletextpad=0.3)
        ax.grid(axis="x", visible=False)
        S.panel_label(ax, "(b) best weight per group")

    ax = axes[-1]
    width = 0.8 / len(MODELS)
    for m, (model, label) in enumerate(MODELS):
        xs, ys = [], []
        for k, (setting, _) in enumerate(SETTINGS):
            data = _load(model, setting)
            if data is not None:
                xs.append(k + (m - (len(MODELS) - 1) / 2) * width)
                ys.append(100.0 * data["shared_keeps"])
        ax.bar(xs, ys, width=width, color=S.BLUE_RAMP[m + 1], label=label)
    ax.set_xticks(range(len(SETTINGS)), [s for _, s in SETTINGS])
    ax.set_ylim(0, 100)
    ax.set_ylabel(r"gain kept by one shared $\alpha$ (\%)")
    ax.legend(loc="upper right", handlelength=1.0)
    ax.grid(axis="x", visible=False)
    S.panel_label(ax, "(c) one shared weight" if probe else "one shared weight")
    fig.tight_layout(w_pad=1.2)
    S.save(fig, S.figure_name(STEM, "all", "groups"))


def main() -> None:
    groups_figure()


if __name__ == "__main__":
    main()
