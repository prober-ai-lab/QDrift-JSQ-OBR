# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--comp-stages``: the quantization-backend ablation, off by default.

    python -m pytest tests/test_stages.py
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qdrift.compress import pipeline as P  # noqa: E402
from qdrift.compress.recipe import (  # noqa: E402
    CompensationSpec,
    CompressionRecipe,
    GranularitySpec,
    PruneSpec,
    WeightQuantSpec,
)
from qdrift.compress.runs import run_name  # noqa: E402
from qdrift.obr.obr import (  # noqa: E402
    compensate_pruning_error,
    compensate_quantization_error,
    split_mask,
)
from qdrift.quant.gptq import gptq_quantize, rtn_quantize  # noqa: E402
from qdrift.quant.quantize import dequantize, qrange  # noqa: E402
from qdrift.quant.scale import compute_scale  # noqa: E402

ROWS, COLS = 16, 64
QPARAMS = qrange(4, "midtread")
COMPS = [
    CompensationSpec(method="obr"),
    CompensationSpec(method="drift"),
    CompensationSpec(method="drift", mix_asym=0.5, mix_clean=0.2),
]


def _recipe(comp: CompensationSpec, method: str = "gptq") -> CompressionRecipe:
    return CompressionRecipe(
        weight=WeightQuantSpec(
            bits=4, granularity=GranularitySpec("channel", None), grid="midtread", method=method
        ),
        prune=PruneSpec(sparsity=0.5, structure="unstructured", criterion="sparsegpt"),
        compensation=comp,
    )


def _layer(recipe: CompressionRecipe, monkeypatch):
    """The pipeline's result for one layer, and the pieces it is built from."""
    monkeypatch.setattr(P.torch.cuda, "set_device", lambda device: None)
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(256, COLS, generator=generator)
    x = x @ (0.3 * torch.randn(COLS, COLS, generator=generator) + torch.eye(COLS))
    z = x + 0.3 * torch.randn(256, COLS, generator=generator)
    weight = torch.randn(ROWS, COLS, generator=generator)
    comp = recipe.compensation
    fp, hat = (x, z) if comp.method == "drift" else (z, None)
    result = P._process_full_layer(recipe, QPARAMS, "l", weight, fp, hat, "cpu", True)
    _, system, diff = P._hessians(fp, hat, comp.damping, P._mix(recipe, "l"))
    drift = P.drift_weight(weight, diff) if diff is not None else None
    mask = P._unpack_mask(result.tensors["weight_mask"], COLS).bool()
    scale = compute_scale(
        weight, 4, "midtread", "channel", None, recipe.weight.effective_rhos(), mse_clip=True
    ).scale
    state = compensate_pruning_error(
        weight, system, system, diff, mask, alpha=comp.alpha, drift_weight=drift
    )
    return result.new_weight, weight, system, mask, scale, state


def _gptq(values, system, mask, scale, alpha):
    full = torch.zeros(ROWS, COLS).scatter_(1, split_mask(mask)[0], values)
    codes = gptq_quantize(full, system, mask, scale, QPARAMS, "midtread", alpha=alpha, damp=0.0)
    return (dequantize(codes, scale, QPARAMS) * mask).to(torch.float16)


@pytest.mark.parametrize("comp", COMPS)
def test_default_is_bit_identical_to_the_two_stage_solve(comp, monkeypatch) -> None:
    got, weight, system, mask, scale, state = _layer(_recipe(comp), monkeypatch)
    quant_scale = scale.gather(1, split_mask(mask)[0])
    values = compensate_quantization_error(
        weight, state, quant_scale, QPARAMS, "midtread", alpha=0.5
    )
    assert torch.equal(got, _gptq(values, system, mask, scale, 0.5))


@pytest.mark.parametrize("comp", COMPS)
def test_stage1_gptq_covers_every_retained_weight(comp, monkeypatch) -> None:
    recipe = _recipe(replace(comp, stages=1))
    got, _, system, mask, scale, state = _layer(recipe, monkeypatch)
    assert torch.equal(got, _gptq(state.retained, system, mask, scale, 0.0))
    assert not torch.equal(got, _gptq(state.retained, system, mask, scale, 0.5))


@pytest.mark.parametrize("comp", COMPS)
def test_stage1_rtn_rounds_every_retained_weight(comp, monkeypatch) -> None:
    recipe = _recipe(replace(comp, stages=1), "rtn")
    got, _, _, mask, scale, state = _layer(recipe, monkeypatch)
    keep = split_mask(mask)[0]
    _, rounded = rtn_quantize(state.retained, scale.gather(1, keep), QPARAMS, "midtread")
    want = torch.zeros(ROWS, COLS).scatter_(1, keep, rounded).to(torch.float16)
    assert torch.equal(got, want)
    # ``--quant rtn`` alone keeps the second stage, so it is a different baseline.
    assert not torch.equal(got, _layer(_recipe(comp, "rtn"), monkeypatch)[0])


def test_names_ids_and_validation() -> None:
    for comp in COMPS:
        one = replace(comp, stages=1)
        base, recipe = _recipe(comp), _recipe(one)
        recipe.validate()
        assert "stages" not in comp.to_dict() and one.to_dict()["stages"] == 1
        assert CompensationSpec.from_dict(one.to_dict()) == one
        assert CompensationSpec.from_dict(comp.to_dict()).stages == 2
        assert "stage" not in run_name(base) and "stage" not in base.checkpoint_id()
        assert "_stage1_" in run_name(recipe) and "__stage1" in recipe.checkpoint_id()
        assert "_rtn_stage1_" in run_name(_recipe(one, "rtn"))
        assert base.recipe_hash() != recipe.recipe_hash()
    for bad in (CompensationSpec(stages=3), CompensationSpec(method="none", stages=1)):
        with pytest.raises(ValueError):
            bad.validate()
