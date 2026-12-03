# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Zero-shot accuracy (and, with ``--ppl``, perplexity) outside ``python -m main run``: for
records whose checkpoint is already compressed, and for the uncompressed FP16 reference.

Both use the six-task set and batch size of every paper result
(``benchmark.eval.evaluation.ZEROSHOT_TASKS``, batch 8, the same as
``main run --zeroshot``); ``--ppl`` is ``main run``'s WikiText-2 test and validation
perplexity (``benchmark.eval.evaluation.ppl_all``, eval batch 2).

    # add "zeroshot" to every record in results/v2 that matches the glob and lacks it
    python -m benchmark.eval.zeroshot_records records 'llama2-7b_obr_w4a4_s50_c128x1024wa_*'
    # FP16 reference, written to results/fp16/<model>__zeroshot.json
    python -m benchmark.eval.zeroshot_records fp16 --model llama2-7b
    # models that do not fit one GPU (e.g. LLaMA-2-13B): shard across the visible GPUs
    python -m benchmark.eval.zeroshot_records fp16 --model llama2-13b --shard
    # runs compressed with --no-ppl (LLaMA-2-13B): add perplexity and zero-shot, sharded
    python -m benchmark.eval.zeroshot_records records 'llama2-13b_obr_*' --ppl --shard
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from benchmark.eval.evaluation import ZEROSHOT_TASKS, ppl_all, zeroshot_eval
from qdrift.compress.runs import ROOT, git_rev

MANIFEST = "modelzoo/manifest.yaml"
BATCH = 8
PPL_BATCH = 2  # main run --eval-batch-size


def _tasks(value: str) -> tuple[str, ...]:
    return tuple(task for task in value.split(",") if task)


def add_to_records(pattern: str, folder: Path, tasks: tuple[str, ...], batch: int,
                   shard: bool, overwrite: bool, ppl: bool) -> int:
    """Evaluate each matching record's checkpoint and write ``zeroshot`` (and ``ppl``) into the record."""
    from benchmark.eval.runtime import load_runtime_model

    paths = sorted(folder.glob(f"{pattern}.json"))
    todo = []
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        metrics = [m for m in (("ppl",) if ppl else ()) + ("zeroshot",) if overwrite or m not in record]
        if not metrics:
            continue
        if not record.get("checkpoint") or not Path(record["checkpoint"]).exists():
            print(f"skip {path.name}: its checkpoint is missing", flush=True)
            continue
        todo.append((path, record, metrics))
    print(f"{len(todo)} of {len(paths)} matching records to evaluate", flush=True)
    for path, record, metrics in todo:
        model, tokenizer, _ = load_runtime_model(
            record["checkpoint"], "joint", manifest_path=MANIFEST,
            device="cuda:0", allow_sparse=False, shard=shard,
        )
        if "ppl" in metrics:
            record["ppl"] = ppl_all(model, tokenizer, "cuda:0", PPL_BATCH, path.stem)
            path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if "zeroshot" in metrics:
            record["zeroshot"] = zeroshot_eval(model, tokenizer, tasks, batch)
            path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(f"{path.name}: zeroshot avg = {record['zeroshot']['avg']:.2f}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return 0


def fp16_reference(model_name: str, tasks: tuple[str, ...], batch: int, shard: bool) -> int:
    """Zero-shot of the uncompressed FP16 model, to ``results/fp16/<model>__zeroshot.json``."""
    from qdrift.data.tokenizer import load_tokenizer
    from qdrift.models.backbone import load_backbone

    start = time.perf_counter()
    model = load_backbone(model_name, MANIFEST, device="cuda:0", device_map="auto" if shard else None)
    model.eval()
    tokenizer = load_tokenizer(model_name, MANIFEST)
    scores = zeroshot_eval(model, tokenizer, tasks, batch)
    out = ROOT / "results" / "fp16" / f"{model_name}__zeroshot.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "model": model_name,
        "regime": "fp16 dense (uncompressed)",
        "zeroshot": scores,
        "tasks": list(tasks),
        "batch_size": batch,
        "shard": shard,
        "devices": torch.cuda.device_count() if shard else 1,
        "git": git_rev(),
        "total_s": time.perf_counter() - start,
    }
    out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out}: avg = {scores['avg']:.2f}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("records", help="add zero-shot to finished result records")
    rec.add_argument("pattern", help="glob over record names, without .json")
    rec.add_argument("--results-dir", default="results/v2")
    rec.add_argument("--overwrite", action="store_true", help="re-evaluate metrics the record already has")
    rec.add_argument("--ppl", action="store_true", help="also add WikiText-2 test and validation PPL (for runs made with --no-ppl)")
    fp = sub.add_parser("fp16", help="zero-shot of the uncompressed FP16 model")
    fp.add_argument("--model", required=True)
    for p in (rec, fp):
        p.add_argument("--tasks", default=",".join(ZEROSHOT_TASKS))
        p.add_argument("--batch-size", type=int, default=BATCH)
        p.add_argument("--shard", action="store_true", help="shard the model across every visible GPU")
    args = parser.parse_args()
    tasks = _tasks(args.tasks)
    if args.command == "records":
        return add_to_records(args.pattern, ROOT / args.results_dir, tasks, args.batch_size,
                              args.shard, args.overwrite, args.ppl)
    return fp16_reference(args.model, tasks, args.batch_size, args.shard)


if __name__ == "__main__":
    raise SystemExit(main())
