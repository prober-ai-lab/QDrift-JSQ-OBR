# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How layer-specific is the drift weight?  (no GPU; reads auto result records)

``auto`` records, for every layer group g, the Gauss-Newton model of the held-out
KL along the group's correction, KL_g(a) ~ kl0_g - grad_g a + curv_g a^2 / 2
(docs/auto-derivation.md).  Its minimiser on [0, 1] is alpha_g.  Restricted to one
shared weight a for every group, the summed model is minimised at
a* = clip(sum grad / sum curv).  Per group, the predicted KL reduction is

    gain_g(a) = grad_g a - curv_g a^2 / 2,

so the share of the per-group gain that a single weight keeps is
sum_g gain_g(a*) / sum_g gain_g(alpha_g), and the gain it loses in group g is
curv_g (alpha_g - a*)^2 / 2 (for unclipped alpha_g).  Each group's model is taken
at its own prefix state, as auto takes it; the e2e replays
(scripts/alpha_tables.py, ``--mix-rule table``) test the conclusion end to end.

If the record carries ``kl_probe`` (measured KL at several a, QDRIFT_KL_PROBE),
the measured per-group optimum and the quadratic model's error are reported too.

usage: python minitests/alpha_specificity.py <record.json> [...]
writes results/minitests/alpha_specificity__<model>__<setting>__groups__<auto|probe>.json
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

GROUPS = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
          "gate_proj": "gateup", "up_proj": "gateup", "down_proj": "down"}
_NAME = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)$")
OUT = Path("results/minitests")


def groups(record: dict) -> list[dict]:
    seen: dict[tuple[int, str], dict] = {}
    for name, meta in (record.get("layers") or {}).items():
        match = _NAME.search(name)
        if match is None or "mix" not in meta:
            continue
        key = (int(match.group(1)), GROUPS[match.group(2)])
        mix = meta["mix"]
        seen.setdefault(key, {"block": key[0], "type": key[1], **mix})
    return [seen[k] for k in sorted(seen)]


def gain(g: dict, a: float) -> float:
    return g["grad"] * a - 0.5 * g["curv"] * a * a


def analyse(record: dict) -> dict:
    rows = [g for g in groups(record) if g["curv"] > 0.0]
    nblocks = max(g["block"] for g in rows) + 1
    total_grad = sum(g["grad"] for g in rows)
    total_curv = sum(g["curv"] for g in rows)
    shared = min(max(total_grad / total_curv, 0.0), 1.0)
    per_group = sum(gain(g, g["alpha"]) for g in rows)
    single = sum(gain(g, shared) for g in rows)
    alphas = [g["alpha"] for g in rows]
    out = {
        "groups": len(rows),
        "alpha_mean": statistics.mean(alphas),
        "alpha_sd": statistics.pstdev(alphas),
        "clip0": sum(a == 0.0 for a in alphas) / len(alphas),
        "clip1": sum(a == 1.0 for a in alphas) / len(alphas),
        "shared_alpha": shared,
        "gain_per_group": per_group,
        "gain_shared": single,
        "shared_keeps": single / per_group if per_group > 0 else float("nan"),
        "by_type": {},
        "by_quarter": {},
        "rows": [
            {k: g[k] for k in ("block", "type", "alpha", "alpha_raw", "grad", "curv", "kl0")}
            | ({"kl_probe": g["kl_probe"]} if "kl_probe" in g else {})
            for g in rows
        ],
    }
    for t in ("qkv", "o", "gateup", "down"):
        sel = [g["alpha"] for g in rows if g["type"] == t]
        out["by_type"][t] = {"mean": statistics.mean(sel), "sd": statistics.pstdev(sel)}
    for q in range(4):
        sel = [g["alpha"] for g in rows if q * nblocks // 4 <= g["block"] < (q + 1) * nblocks // 4]
        out["by_quarter"][str(q)] = {"mean": statistics.mean(sel), "sd": statistics.pstdev(sel)}
    # Variance decomposition of alpha_g: type, depth quarter, and the rest.
    grand = statistics.mean(alphas)
    total = sum((a - grand) ** 2 for a in alphas)
    t_means = {t: v["mean"] for t, v in out["by_type"].items()}
    q_of = lambda b: min(4 * b // nblocks, 3)  # noqa: E731
    q_means = {int(q): v["mean"] for q, v in out["by_quarter"].items()}
    explained_type = sum((t_means[g["type"]] - grand) ** 2 for g in rows)
    explained_depth = sum((q_means[q_of(g["block"])] - grand) ** 2 for g in rows)
    out["var_share_type"] = explained_type / total if total else float("nan")
    out["var_share_depth_quarter"] = explained_depth / total if total else float("nan")
    probes = [g for g in rows if "kl_probe" in g]
    if probes:
        grid = sorted(float(a) for a in probes[0]["kl_probe"])
        best = []
        model_err = []
        for g in probes:
            curve = {float(a): v for a, v in g["kl_probe"].items()}
            best.append(min(grid, key=lambda a: curve[a]))
            for a in grid:
                predicted = curve[0.0] - gain(g, a)
                model_err.append(abs(predicted - curve[a]) / max(curve[0.0], 1e-12))
        out["probe"] = {
            "grid": grid,
            "measured_argmin_counts": {f"{a:g}": best.count(a) for a in grid},
            "quadratic_rel_err_median": statistics.median(model_err),
        }
        # Measured analogue of shared_keeps: summed measured KL drop at the best
        # shared grid weight versus each group at its own best grid weight.
        drop = lambda g, a: g["kl_probe"]["0"] - g["kl_probe"][f"{a:g}"]  # noqa: E731
        own = sum(max(drop(g, a) for a in grid) for g in probes)
        shared_best = max(grid, key=lambda a: sum(drop(g, a) for g in probes))
        out["probe"]["shared_best"] = shared_best
        out["probe"]["shared_keeps"] = sum(drop(g, shared_best) for g in probes) / own if own > 0 else float("nan")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:]:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        result = analyse(record)
        name = record.get("name", Path(path).stem)
        setting = name.split("_obr_")[1].rsplit("_c", 1)[0] if "_obr_" in name else "unknown"
        variant = "probe" if "probe" in result else "auto"
        target = OUT / f"alpha_specificity__{record['model']}__{setting}__groups__{variant}.json"
        target.write_text(json.dumps({"source": name, **result}, indent=1) + "\n", encoding="utf-8")
        print(f"{name}: groups {result['groups']} alpha {result['alpha_mean']:.3f}+-{result['alpha_sd']:.3f} "
              f"clip0 {result['clip0']:.2f} clip1 {result['clip1']:.2f} shared a*={result['shared_alpha']:.3f} "
              f"keeps {100 * result['shared_keeps']:.1f}% of the per-group gain; var share type "
              f"{result['var_share_type']:.2f} depth {result['var_share_depth_quarter']:.2f}")


if __name__ == "__main__":
    main()
