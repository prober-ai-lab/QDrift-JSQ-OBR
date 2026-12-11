# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-layer alpha schedules for the alpha-specificity ablation (``--mix-rule table``).

From one ``auto`` result record, write JSON schedules {layer name: alpha} that keep
some of auto's information and destroy the rest:

* ``auto``    auto's own weights (control: must reproduce the auto run);
* ``flat``    every group gets the mean of auto's group weights (same average
              correction, no location);
* ``shuffle`` auto's group weights randomly permuted across groups (same values,
              wrong places);
* ``type``    each layer type (q/k/v, o, gate/up, down) gets its mean over depth
              (keeps type, drops depth);
* ``depth``   each block gets the mean over its four groups (keeps depth, drops type).

Layers that share an input (q/k/v; gate/up) always share a weight.

usage: python scripts/alpha_tables.py <auto record.json> <out dir> [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

GROUPS = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
          "gate_proj": "gateup", "up_proj": "gateup", "down_proj": "down"}
_NAME = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)$")


def schedules(layers: dict[str, dict], seed: int) -> dict[str, dict[str, float]]:
    group_of: dict[str, tuple[int, str]] = {}
    alpha: dict[tuple[int, str], float] = {}
    for name, meta in layers.items():
        match = _NAME.search(name)
        if match is None or "mix" not in meta:
            continue
        key = (int(match.group(1)), GROUPS[match.group(2)])
        group_of[name] = key
        value = float(meta["mix"]["alpha"])
        if alpha.setdefault(key, value) != value:
            raise ValueError(f"layers of group {key} have different weights")
    keys = sorted(alpha)
    mean = sum(alpha.values()) / len(alpha)
    rng = random.Random(seed)
    permuted = [alpha[k] for k in keys]
    rng.shuffle(permuted)
    by_type = {t: [alpha[k] for k in keys if k[1] == t] for t in {k[1] for k in keys}}
    by_block = {b: [alpha[k] for k in keys if k[0] == b] for b in {k[0] for k in keys}}
    per_group = {
        "auto": dict(alpha),
        "flat": {k: mean for k in keys},
        "shuffle": dict(zip(keys, permuted)),
        "type": {k: sum(by_type[k[1]]) / len(by_type[k[1]]) for k in keys},
        "depth": {k: sum(by_block[k[0]]) / len(by_block[k[0]]) for k in keys},
    }
    return {
        label: {name: table[key] for name, key in sorted(group_of.items())}
        for label, table in per_group.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("record")
    parser.add_argument("out")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    record = json.loads(Path(args.record).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.record).stem
    for label, table in schedules(record["layers"], args.seed).items():
        path = out / f"{stem}__{label}.json"
        path.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
        print(path, len(table), f"mean={sum(table.values()) / len(table):.4f}")


if __name__ == "__main__":
    main()
