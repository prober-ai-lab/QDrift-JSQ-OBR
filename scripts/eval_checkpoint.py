# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate an existing v2 checkpoint and write its result record, as ``main.py run``
would have (for runs whose compression finished but whose evaluation crashed).

usage: python scripts/eval_checkpoint.py <run name> [--no-zeroshot] [--results-dir results/v2]
"""

from __future__ import annotations

import argparse
import json
import time

from benchmark.eval.evaluation import ZEROSHOT_TASKS, ppl_all, zeroshot_eval
from benchmark.eval.kv_quant import apply_recipe_kv
from benchmark.eval.runtime import load_runtime_model
from qdrift.compress.recipe import CompressionRecipe
from qdrift.compress.runs import CHECKPOINTS_V2, ROOT, run_metadata, run_name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--no-zeroshot", action="store_true")
    parser.add_argument("--results-dir", default="results/v2")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    checkpoint = CHECKPOINTS_V2 / f"{args.name}.safetensors"
    config = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    recipe = CompressionRecipe.from_config(config)
    if run_name(recipe) != args.name:
        raise SystemExit(f"checkpoint recipe names {run_name(recipe)}, not {args.name}")
    result = ROOT / args.results_dir / f"{args.name}.json"
    if result.exists():
        raise SystemExit(f"{result} exists")
    start = time.perf_counter()
    record = {
        **run_metadata(recipe, config.get("layers")),
        "checkpoint": str(checkpoint),
        "compress_s": None,
        "evaluated_by": "scripts/eval_checkpoint.py",
    }
    model, tokenizer, _ = load_runtime_model(
        checkpoint, "joint", manifest_path="modelzoo/manifest.yaml", device=args.device, allow_sparse=False
    )
    record["kv_eval"] = "kv-quant" if apply_recipe_kv(model, recipe) else "kv16"
    record["ppl"] = ppl_all(model, tokenizer, args.device, 2, args.name)
    if not args.no_zeroshot:
        record["zeroshot"] = zeroshot_eval(model, tokenizer, ZEROSHOT_TASKS, batch_size=8)
        print(f"{args.name} zeroshot avg = {record['zeroshot']['avg']:.2f}", flush=True)
    record["total_s"] = time.perf_counter() - start
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"saved {result}", flush=True)


if __name__ == "__main__":
    main()
