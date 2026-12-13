# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""C4 validation perplexity (GPTQ protocol, ``get_loaders("c4")``) of finished checkpoints,
for runs evaluated before C4 joined ``PPL_DATASETS``.  WikiText-2 test PPL is recomputed as
a check that each checkpoint reproduces its record.  Writes ``<out>/<run name>.json``
= {"name", "model", "ppl": {"c4", "wikitext2"}}; existing outputs are skipped.

``fp16:<model>`` evaluates the uncompressed model (name ``fp16_<model>``).
``--shard`` spreads a model over every visible GPU (LLaMA-2-13B).

usage: python scripts/c4_backfill.py results/c4 ckpt.safetensors [fp16:llama2-7b ...] [--shard]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from benchmark.eval.evaluation import ppl_eval
from benchmark.eval.kv_quant import apply_recipe_kv
from benchmark.eval.runtime import load_runtime_model
from qdrift.compress.recipe import CompressionRecipe
from qdrift.data.dataloader import get_loaders
from qdrift.data.tokenizer import load_tokenizer
from qdrift.models.backbone import load_backbone

MANIFEST = "modelzoo/manifest.yaml"


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("items", nargs="+")
    parser.add_argument("--shard", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    for item in args.items:
        if item.startswith("fp16:"):
            model_name = item.split(":", 1)[1]
            name = f"fp16_{model_name}"
        else:
            name = Path(item).stem
            config = json.loads(Path(item).with_suffix(".json").read_text(encoding="utf-8"))
            model_name = CompressionRecipe.from_config(config).model
        target = out / f"{name}.json"
        if target.exists():
            print(f"skip {name}", flush=True)
            continue
        start = time.perf_counter()
        if item.startswith("fp16:"):
            model = load_backbone(model_name, MANIFEST, device=device,
                                  device_map="auto" if args.shard else None)
            tokenizer = load_tokenizer(model_name, MANIFEST)
        else:
            model, tokenizer, _ = load_runtime_model(item, "joint", manifest_path=MANIFEST, device=device,
                                                     allow_sparse=False, shard=args.shard)
            apply_recipe_kv(model, CompressionRecipe.from_config(config))
        ppl = {}
        for split in ("c4", "wikitext2"):
            chunks = get_loaders(split, tokenizer, nsamples=None, seqlen=2048, eval_mode=True, seed=42)
            ppl[split] = ppl_eval(model, chunks, device=device, batch_size=2)[0]
        record = {"name": name, "model": model_name, "ppl": ppl, "s": time.perf_counter() - start}
        target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(name, {k: round(v, 4) for k, v in ppl.items()}, flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
