# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sanity check for a new dense model: WikiText-2 PPL of the FP16 model before
and after the QuaRot rotation (fused norms, rotated weights, online Hadamards).
The rotation is exact in real arithmetic, so the two must agree to ~1e-3.
Writes results/fp16/<model>__ppl.json.

usage: python scripts/check_dense_model.py <model> [--chunks N]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from benchmark.eval.evaluation import ppl_eval
from qdrift.data.dataloader import get_loaders
from qdrift.data.tokenizer import load_tokenizer
from qdrift.models.backbone import load_backbone
from qdrift.models.rotation import fuse_layer_norms, install_online_hadamards, rotate_model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--chunks", type=int, default=None)
    args = parser.parse_args()
    tok = load_tokenizer(args.model)
    out: dict[str, float] = {}
    model = load_backbone(args.model, device="cuda", dtype=torch.float16)
    for split in ("wikitext2", "wikitext2_val"):
        chunks = get_loaders(split, tok, nsamples=None, seqlen=2048, eval_mode=True, seed=42)
        chunks = chunks[: args.chunks] if args.chunks else chunks
        out[split] = ppl_eval(model, chunks, "cuda", batch_size=2)[0]
        print(f"{args.model} fp16 {split} = {out[split]:.4f}", flush=True)
    fuse_layer_norms(model)
    rotate_model(model, "hadamard", "cuda", 42)
    install_online_hadamards(model)
    chunks = get_loaders("wikitext2", tok, nsamples=None, seqlen=2048, eval_mode=True, seed=42)
    chunks = chunks[: args.chunks] if args.chunks else chunks
    out["wikitext2_rotated"] = ppl_eval(model, chunks, "cuda", batch_size=2)[0]
    print(f"{args.model} rotated wikitext2 = {out['wikitext2_rotated']:.4f}", flush=True)
    path = Path("results/fp16") / f"{args.model}__ppl.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
