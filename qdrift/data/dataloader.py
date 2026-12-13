# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calibration and PPL data loading: WikiText-2 (train / validation / test), Pile,
a fixed C4 train slice (part of ``--mix-rule auto``'s held-out set), and the
WikiText-2 + Alpaca mixed calibration set of MGAA (``--calib-data wt2-alpaca``, the default)."""

from __future__ import annotations

import gzip
import hashlib
import json
import random
from pathlib import Path

import datasets
import torch
from transformers import PreTrainedTokenizerBase

__all__ = [
    "ALPACA_FILE",
    "C4_SLICE",
    "get_c4_train",
    "get_loaders",
    "get_pile",
    "get_wikitext2",
    "get_wikitext2_heldout",
    "make_calibration_chunks",
]

# The default of ``make_calibration_chunks`` (the minitests).  Compression passes the
# recipe's set: MGAA's mixed set ``wt2-alpaca`` (Li et al., arXiv 2507.03294, Sec. 4.1:
# WikiText-2 + Alpaca in equal shares, the total sample count and length unchanged) by
# default, or ``wikitext2`` (the FlatQuant / OBR protocol, the calibration ablation).
CALIBRATION_DATASET = "wikitext2"
# ``wikitext2`` (test) is the reported PPL, following the GPTQ / OBR / QuaRot
# convention; ``wikitext2_val`` (validation) is for design decisions, so the
# test split is not tuned on.
PPL_DATASETS = ("wikitext2", "wikitext2_val", "c4")
# C4 perplexity, the GPTQ protocol: allenai/c4 en validation shard 0, the first 1100
# documents joined by spaces, the first 256 x 2048 tokens (data/c4val, offline copy).
C4_VAL_PATH = Path(__file__).resolve().parents[2] / "data" / "c4val" / "c4-validation.00000-of-00008.json.gz"
C4_VAL_DOCS = 1100
C4_VAL_CHUNKS = 256
PPL_SPLITS = {"wikitext2": "test", "wikitext2_val": "validation"}
# ``auto``'s held-out C4 text: a fixed slice of C4 ``en`` *train*
# (allenai/c4, streamed, the first 2000 documents, no shuffle), byte-identical on
# every machine under data/calib (docs/server-assets.md).  It is the train split,
# so it cannot overlap any evaluation text; its sha256 is pinned.
C4_SLICE = "c4-en-slice.jsonl"
C4_SLICE_SHA256 = "8b50021ff6ab9b011514b19f03fc580db525c32c47e953db677d7fb9f0b89393"
C4_SLICE_PATH = Path(__file__).resolve().parents[2] / "data" / "calib" / C4_SLICE
# Alpaca (tatsu-lab/alpaca, train, all 52002 rows, the formatted ``text`` field), one
# {"text": ...} per line, byte-identical on every machine under data/calib; sha256 pinned.
ALPACA_FILE = "alpaca-train.jsonl"
ALPACA_SHA256 = "015b64348be9000e0352c528de14678f902e4a41601fddfc343dfd849a3b8d5c"
ALPACA_PATH = Path(__file__).resolve().parents[2] / "data" / "calib" / ALPACA_FILE


def _join_text(dataset: datasets.Dataset, key: str = "text") -> str:
    return "\n\n".join(item for item in dataset[key] if item)


def _slice_chunks(
    ids: list[int],
    seqlen: int,
    limit: int | None = None,
) -> list[torch.Tensor]:
    count = len(ids) // seqlen
    if limit is not None:
        count = min(count, limit)
    return [
        torch.tensor(ids[index * seqlen : (index + 1) * seqlen], dtype=torch.long)
        for index in range(count)
    ]


def _random_chunks(
    ids: list[int],
    nsamples: int,
    seqlen: int,
    seed: int,
) -> list[torch.Tensor]:
    if len(ids) < seqlen:
        return []
    generator = random.Random(seed)
    upper = len(ids) - seqlen
    return [
        torch.tensor(
            ids[generator.randint(0, upper) :][:seqlen],
            dtype=torch.long,
        )
        for _ in range(nsamples)
    ]


def get_wikitext2(
    nsamples: int,
    seqlen: int,
    tokenizer: PreTrainedTokenizerBase,
    eval_mode: bool = False,
    seed: int = 0,
    split: str = PPL_SPLITS["wikitext2"],
) -> list[torch.Tensor]:
    """Load WikiText-2 calibration (train) or PPL (``split``) chunks."""
    if eval_mode:
        data = datasets.load_dataset(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1",
            split=split,
        )
        # Keep the empty lines: the standard test stream joins every row.
        ids = tokenizer("\n\n".join(data["text"])).input_ids
        return _slice_chunks(ids, seqlen, limit=nsamples)
    return _random_chunks(_wikitext2_train_ids(tokenizer), nsamples, seqlen, seed)


def _wikitext2_train_ids(tokenizer: PreTrainedTokenizerBase) -> list[int]:
    data = datasets.load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="train",
    )
    data = data.filter(lambda item: len(item["text"]) > 0)
    data = data.map(lambda item: {"text": item["text"].strip()})
    return tokenizer(_join_text(data)).input_ids


def get_wikitext2_heldout(
    nsamples: int,
    seqlen: int,
    tokenizer: PreTrainedTokenizerBase,
    seed: int,
    calib_nsamples: int,
) -> list[torch.Tensor]:
    """``nsamples`` WikiText-2 *train* windows that overlap neither each other nor
    any of the ``calib_nsamples`` calibration windows drawn with ``seed`` (the
    held-out set of ``--mix-rule auto``).  Validation and test are untouched."""
    ids = _wikitext2_train_ids(tokenizer)
    upper = len(ids) - seqlen
    calib = random.Random(seed)
    taken = [calib.randint(0, upper) for _ in range(calib_nsamples)]
    generator = random.Random(seed + 1)
    chunks: list[torch.Tensor] = []
    for _ in range(100000):
        if len(chunks) == nsamples:
            break
        start = generator.randint(0, upper)
        if any(abs(start - other) < seqlen for other in taken):
            continue
        taken.append(start)
        chunks.append(torch.tensor(ids[start : start + seqlen], dtype=torch.long))
    if len(chunks) < nsamples:
        raise ValueError("could not draw non-overlapping held-out WikiText-2 windows")
    return chunks


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def get_c4_train(
    nsamples: int,
    seqlen: int,
    tokenizer: PreTrainedTokenizerBase,
    seed: int = 0,
    path: str | Path = C4_SLICE_PATH,
) -> tuple[list[torch.Tensor], dict[str, object]]:
    """``nsamples`` windows of ``seqlen`` tokens from the C4 train slice: draw
    ``nsamples`` *distinct* documents longer than ``seqlen`` tokens (so the
    sequences are independent, as the derivation assumes) and one random window
    from each.  Returns the chunks and a record of the slice, its sha256 and the
    ``(document, offset)`` picks."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"C4 slice not found: {path} (docs/server-assets.md)")
    sha = _sha256(path)
    if sha != C4_SLICE_SHA256:
        raise ValueError(f"C4 slice {path} has sha256 {sha}, expected {C4_SLICE_SHA256}")
    with path.open(encoding="utf-8") as handle:
        docs = [json.loads(line)["text"] for line in handle]
    tokens = [tokenizer(doc).input_ids for doc in docs]
    eligible = [index for index, ids in enumerate(tokens) if len(ids) > seqlen]
    if len(eligible) < nsamples:
        raise ValueError(f"C4 slice has {len(eligible)} documents over {seqlen} tokens, need {nsamples}")
    generator = random.Random(seed)
    chunks: list[torch.Tensor] = []
    picks: list[list[int]] = []
    for index in generator.sample(eligible, nsamples):
        ids = tokens[index]
        offset = generator.randint(0, len(ids) - seqlen - 1)
        chunks.append(torch.tensor(ids[offset : offset + seqlen], dtype=torch.long))
        picks.append([index, offset])
    record = {"slice": C4_SLICE, "sha256": sha, "seed": seed, "picks": picks}
    return chunks, record


def _alpaca_ids(tokenizer: PreTrainedTokenizerBase, path: str | Path = ALPACA_PATH) -> list[int]:
    path = Path(path)
    sha = _sha256(path)
    if sha != ALPACA_SHA256:
        raise ValueError(f"Alpaca file {path} has sha256 {sha}, expected {ALPACA_SHA256}")
    texts = [json.loads(line)["text"] for line in path.open(encoding="utf-8")]
    return tokenizer("\n\n".join(texts)).input_ids


def get_wt2_alpaca(
    nsamples: int,
    seqlen: int,
    tokenizer: PreTrainedTokenizerBase,
    seed: int = 0,
) -> list[torch.Tensor]:
    """MGAA's mixed calibration set: ``nsamples // 2`` random WikiText-2 train windows
    and ``nsamples - nsamples // 2`` random Alpaca windows, both drawn with ``seed``,
    interleaved so every batch holds both sources.  The WikiText-2 windows are the
    first draws of the ``wikitext2`` set with the same seed."""
    half = nsamples // 2
    wiki = _random_chunks(_wikitext2_train_ids(tokenizer), half, seqlen, seed)
    alpaca = _random_chunks(_alpaca_ids(tokenizer), nsamples - half, seqlen, seed)
    mixed: list[torch.Tensor] = []
    for index in range(max(len(wiki), len(alpaca))):
        mixed += wiki[index : index + 1] + alpaca[index : index + 1]
    return mixed


def get_pile(
    nsamples: int,
    seqlen: int,
    tokenizer: PreTrainedTokenizerBase,
    seed: int = 0,
) -> list[torch.Tensor]:
    """Load Pile validation chunks for calibration."""
    data = datasets.load_dataset("mit-han-lab/pile-val-backup", split="validation")
    ids = tokenizer(_join_text(data.select(range(min(len(data), 1000))))).input_ids
    return _random_chunks(ids, nsamples, seqlen, seed)


def get_c4_val(
    nsamples: int | None,
    seqlen: int,
    tokenizer: PreTrainedTokenizerBase,
    path: str | Path = C4_VAL_PATH,
) -> list[torch.Tensor]:
    """C4 validation PPL chunks (GPTQ protocol; ``nsamples`` caps the 256 chunks)."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        docs = [json.loads(line)["text"] for _, line in zip(range(C4_VAL_DOCS), handle)]
    ids = tokenizer(" ".join(docs)).input_ids
    limit = C4_VAL_CHUNKS if nsamples is None else min(nsamples, C4_VAL_CHUNKS)
    return _slice_chunks(ids, seqlen, limit=limit)


def get_loaders(
    dataset: str,
    tokenizer: PreTrainedTokenizerBase,
    nsamples: int | None = 32,
    seqlen: int = 1024,
    eval_mode: bool = False,
    seed: int = 0,
) -> list[torch.Tensor]:
    """Return calibration or PPL chunks for a supported dataset.

    In ``eval_mode`` ``nsamples`` caps the number of chunks; None keeps all.
    """
    if dataset == "wikitext2":
        return get_wikitext2(nsamples, seqlen, tokenizer, eval_mode, seed)
    if dataset == "wikitext2_val":
        if not eval_mode:
            raise ValueError("wikitext2_val is for evaluation only; calibrate on wikitext2")
        return get_wikitext2(nsamples, seqlen, tokenizer, True, seed, PPL_SPLITS["wikitext2_val"])
    if dataset == "c4":
        if not eval_mode:
            raise ValueError("c4 (validation) is for evaluation only")
        return get_c4_val(nsamples, seqlen, tokenizer)
    if dataset == "pile":
        if eval_mode:
            raise ValueError("pile only supports calibration")
        return get_pile(nsamples, seqlen, tokenizer, seed)
    if dataset == "wt2-alpaca":
        if eval_mode:
            raise ValueError("wt2-alpaca only supports calibration")
        return get_wt2_alpaca(nsamples, seqlen, tokenizer, seed)
    raise ValueError(f"unknown dataset {dataset}")


def make_calibration_chunks(
    tokenizer: PreTrainedTokenizerBase,
    nsamples: int = 32,
    seqlen: int = 1024,
    dataset: str = CALIBRATION_DATASET,
    seed: int = 0,
) -> list[torch.Tensor]:
    """Build calibration chunks using the FlatQuant protocol."""
    return get_loaders(
        dataset,
        tokenizer,
        nsamples=nsamples,
        seqlen=seqlen,
        eval_mode=False,
        seed=seed,
    )
