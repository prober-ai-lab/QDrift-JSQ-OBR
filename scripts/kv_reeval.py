# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-evaluate a finished checkpoint with its recipe's KV-cache quantizer.

Writes ``<out>/<name>.json`` with the WikiText-2 test/validation and C4 perplexities (and the
zero-shot scores with ``--zeroshot``) measured through ``benchmark.eval.kv_quant``.  Activation
and KV bits never enter compression, so ``--recipe-from <record.json>`` evaluates a checkpoint
under another record's recipe (a W4A16 checkpoint as its W4A4KV4 twin) and names the output
after that record.

usage: python scripts/kv_reeval.py <checkpoint.safetensors> <out dir> [--zeroshot] [--shard]
                                   [--recipe-from results/v2/<name>.json]
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch

from benchmark.eval.evaluation import ZEROSHOT_TASKS, ppl_all, zeroshot_eval
from benchmark.eval.kv_quant import apply_recipe_kv
from qdrift.compress.recipe import CompressionRecipe

MANIFEST = "modelzoo/manifest.yaml"


def _twin(checkpoint: Path, record_path: Path, workdir: Path) -> tuple[Path, str]:
    """A link to ``checkpoint`` whose sidecar carries the record's activation and KV specs."""
    record = json.loads(record_path.read_text(encoding="utf-8"))
    config = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    source = CompressionRecipe.from_config(config).to_dict()
    target = record["config"]
    for key in source:
        if key not in ("activation", "kv_cache") and source[key] != target.get(key):
            raise SystemExit(f"{checkpoint.name} and {record['name']} differ in {key}")
    config["recipe"]["activation"], config["recipe"]["kv_cache"] = target["activation"], target["kv_cache"]
    link = workdir / f"{record['name']}.safetensors"
    link.symlink_to(checkpoint.resolve())
    link.with_suffix(".json").write_text(json.dumps(config) + "\n", encoding="utf-8")
    return link, record["name"]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    parser.add_argument("--zeroshot", action="store_true")
    parser.add_argument("--shard", action="store_true", help="device_map=auto over all visible GPUs")
    parser.add_argument("--moe-devices", default="", help="MoE: comma-separated CUDA devices")
    parser.add_argument("--recipe-from", default="")
    parser.add_argument("--regime", default="joint", help="runtime regime (quant for an unpruned checkpoint)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--zeroshot-batch-size", type=int, default=8)
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    workdir = Path(tempfile.mkdtemp(prefix="kv_reeval_"))
    name = checkpoint.stem
    if args.recipe_from:
        checkpoint, name = _twin(checkpoint, Path(args.recipe_from), workdir)
    out = Path(args.out) / f"{name}.json"
    if out.exists():
        print(f"skip {name}: {out} exists", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if args.moe_devices:
        from qdrift.moe.evaluate import load_compressed_moe

        devices = [f"cuda:{d}" for d in args.moe_devices.split(",")]
        model, tokenizer, recipe = load_compressed_moe(checkpoint, devices)
        applied = apply_recipe_kv(model, recipe, rotate_values=True)
        device = devices[0]
    else:
        from benchmark.eval.runtime import load_runtime_model

        device = "cuda:0"
        model, tokenizer, recipe = load_runtime_model(
            checkpoint, args.regime, manifest_path=MANIFEST, device=device, allow_sparse=False, shard=args.shard
        )
        applied = apply_recipe_kv(model, recipe)
    if not applied:
        raise SystemExit(f"{name}: recipe keeps a 16-bit KV cache, nothing to re-evaluate")
    record = {"name": name, "checkpoint": str(Path(args.checkpoint)), "kv_eval": "kv-quant",
              "kv_cache": recipe.kv_cache.to_dict()}
    record["ppl"] = ppl_all(model, tokenizer, device, args.batch_size, name)
    partial = out.with_suffix(".ppl.json")  # PPL survives a crash in the zero-shot pass
    partial.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if args.zeroshot:
        record["zeroshot"] = zeroshot_eval(model, tokenizer, ZEROSHOT_TASKS, batch_size=args.zeroshot_batch_size)
        print(f"{name} zeroshot avg = {record['zeroshot']['avg']:.2f}", flush=True)
    record["s"] = time.perf_counter() - start
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(workdir, ignore_errors=True)
    partial.unlink(missing_ok=True)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
