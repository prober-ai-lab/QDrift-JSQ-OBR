# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``main.py run`` for the MoE model: compress, evaluate, write the v2 record.

Compression runs offloaded on ``--devices``' first GPU; evaluation spreads the model
over ``--eval-devices``.  The FP reference (``reference``) writes
``results/fp16/<model>__zeroshot.json`` with the same perplexity and zero-shot fields.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace

import torch

from benchmark.eval.evaluation import ppl_all, zeroshot_eval
from benchmark.eval.kv_quant import apply_recipe_kv
from qdrift.compress.recipe import CompressionRecipe
from qdrift.compress.runs import CHECKPOINTS_V2, ROOT, claim, git_rev, run_metadata, run_name
from qdrift.moe.compress import compress_moe
from qdrift.moe.evaluate import load_compressed_moe, load_dense_moe

__all__ = ["reference", "run"]


def _evaluate(model, tokenizer, device: str, args: argparse.Namespace, label: str, partial=None) -> dict:
    """Perplexity, then zero-shot; ``partial(record)`` saves the perplexity before the
    (hours-long) zero-shot pass, so the paper can pick it up early."""
    record: dict[str, object] = {}
    if args.ppl:
        record["ppl"] = ppl_all(model, tokenizer, device, args.eval_batch_size, label)
        if partial is not None and args.zeroshot:
            partial(record)
    if args.zeroshot:
        tasks = tuple(task for task in args.lm_eval_tasks.split(",") if task)
        raw: dict[str, dict[str, float]] = {}
        record["zeroshot"] = zeroshot_eval(model, tokenizer, tasks, batch_size=args.zeroshot_batch_size, raw=raw)
        # Both lm-eval metrics per task, for comparisons with papers that report ``acc``.
        record["zeroshot_metrics"] = raw
        print(f"{label} zeroshot avg = {record['zeroshot']['avg']:.2f}", flush=True)
    return record


def _derive_from_a4(recipe: CompressionRecipe, checkpoint) -> None:
    """A W4A16 checkpoint is the W4A4KV4 one of the same recipe: activation and KV-cache
    bits never enter compression (activations stay full precision during calibration),
    so the weights are identical and only the evaluation differs.  Hard-link the A4
    tensors and write this recipe's sidecar."""
    # The A4 run carries a 4-bit KV cache except in the unpruned W4A4 setting; neither enters
    # compression, so either sibling holds the same weights.
    a4 = replace(recipe, activation=replace(recipe.activation, bits=4))
    siblings = (replace(a4, kv_cache=replace(recipe.kv_cache, k_bits=4, v_bits=4)), a4)
    for sibling in siblings:
        source = CHECKPOINTS_V2 / f"{run_name(sibling)}.safetensors"
        sidecar = source.with_suffix(".json")
        if not sidecar.exists():
            continue
        config = json.loads(sidecar.read_text(encoding="utf-8"))
        if CompressionRecipe.from_config(config).to_dict() == sibling.to_dict():
            break
    else:
        raise ValueError(f"no W4A4 checkpoint compressed with {run_name(siblings[0])}'s recipe")
    if not checkpoint.exists():
        os.link(source, checkpoint)
    config.update(recipe.base_config())
    config["derived_from"] = source.name
    config["run"] = run_metadata(recipe, config["layers"])
    checkpoint.with_suffix(".json").write_text(json.dumps(config) + "\n", encoding="utf-8")
    print(f"derived {checkpoint.name} from {source.name}", flush=True)


def run(args: argparse.Namespace, recipe: CompressionRecipe, devices: list[str]) -> int:
    name = run_name(recipe)
    checkpoint = CHECKPOINTS_V2 / f"{name}.safetensors"
    sidecar = checkpoint.with_suffix(".json")
    result = (ROOT / args.results_dir) / f"{name}.json"
    start = time.perf_counter()
    if args.eval_only:
        if not sidecar.exists():
            _derive_from_a4(recipe, checkpoint)
        claim([result], args.overwrite)
        compress_s = None
    else:
        claim([checkpoint, sidecar, result], args.overwrite)
        compress_moe(recipe, device=devices[0], output_dir=str(CHECKPOINTS_V2), name=name)
        compress_s = time.perf_counter() - start
    config = json.loads(sidecar.read_text(encoding="utf-8"))
    record = {
        **run_metadata(recipe, config.get("layers")),
        "checkpoint": str(checkpoint),
        "compress_s": compress_s if compress_s is not None else config.get("compress_s"),
        "moe": {
            "routing_agreement": config["moe"]["routing_agreement"],
            "alpha": config["moe"]["alpha"],
            "experts_without_tokens": sum(c.count(0) for c in config["moe"]["expert_tokens"]),
            **({"experts": config["moe"]["experts"]} if "experts" in config["moe"] else {}),
        },
    }
    record["layers"] = {}  # 30k per-layer rows live in the sidecar, not in the result
    if args.ppl or args.zeroshot:
        torch.cuda.empty_cache()
        eval_devices = [f"cuda:{d}" for d in args.eval_devices.split(",")] if args.eval_devices else devices
        model, tokenizer, _ = load_compressed_moe(checkpoint, eval_devices)
        # V carries no offline per-head Hadamard in the MoE backbone: rotate it online.
        record["kv_eval"] = "kv-quant" if apply_recipe_kv(model, recipe, rotate_values=True) else "kv16"
        def partial(values: dict) -> None:
            result.write_text(json.dumps({**record, **values}, indent=2) + "\n", encoding="utf-8")

        record.update(_evaluate(model, tokenizer, eval_devices[0], args, name, partial))
    record["total_s"] = time.perf_counter() - start
    result.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"saved {result}", flush=True)
    return 0


def reference(args: argparse.Namespace, model_name: str, devices: list[str]) -> int:
    """The uncompressed model's perplexity and zero-shot accuracy."""
    out = ROOT / "results" / "fp16" / f"{model_name}__zeroshot.json"
    claim([out], args.overwrite)
    start = time.perf_counter()
    model, tokenizer = load_dense_moe(model_name, devices)
    record = {"model": model_name, "regime": "bf16 dense (uncompressed)"}
    record.update(_evaluate(model, tokenizer, devices[0], args, model_name))
    record.update({
        "tasks": args.lm_eval_tasks.split(","),
        "batch_size": args.zeroshot_batch_size,
        "shard": True,
        "devices": ",".join(devices),
        "git": git_rev(),
        "total_s": time.perf_counter() - start,
    })
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out}", flush=True)
    return 0
