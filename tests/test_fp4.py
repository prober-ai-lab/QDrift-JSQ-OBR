# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP4 block formats (MXFP4, NVFP4): element grid, block scales, the GPTQ /
pipeline plumbing, and that integer grids are unchanged."""

from __future__ import annotations

import pytest
import torch

from qdrift.compress.recipe import (
    ActivationQuantSpec,
    CompressionRecipe,
    GranularitySpec,
    KVQuantSpec,
    WeightQuantSpec,
)
from qdrift.compress.runs import run_name
from qdrift.quant.gptq import gptq_quantize
from qdrift.quant.quantize import (
    E4M3_MAX,
    FP4_BLOCK,
    dequantize,
    fake_quantize,
    fp4_fake_quantize_rows,
    fp4_scale,
    quantize,
    qrange,
)
from qdrift.quant.scale import compute_scale

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


@pytest.mark.parametrize("grid", ["mxfp4", "nvfp4"])
def test_e2m1_levels_round_trip(grid):
    """Every signed E2M1 level times a scale is reproduced exactly."""
    qparams = qrange(4, grid)
    values = torch.cat([-E2M1.flip(0), E2M1]) * 0.125
    scale = torch.full_like(values, 0.125)
    codes = quantize(values, scale, qparams, grid)
    assert codes.abs().max() <= 7
    assert torch.equal(dequantize(codes, scale, qparams, grid), values)


@pytest.mark.parametrize("grid", ["mxfp4", "nvfp4"])
def test_round_to_nearest_level(grid):
    """Off-grid values go to the nearest E2M1 level; beyond 6 they saturate."""
    qparams = qrange(4, grid)
    x = torch.linspace(-8.0, 8.0, 4001)
    scale = torch.ones_like(x)
    got = fake_quantize(x, scale, qparams, grid)
    levels = torch.cat([-E2M1, E2M1])
    nearest = levels[(x[:, None] - levels[None, :]).abs().argmin(dim=1)]
    # Ties (measure zero) may go either way; compare off the decision boundaries.
    off = ~torch.isclose(
        (x[:, None].abs() - torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])).abs().min(dim=1).values,
        torch.tensor(0.0),
        atol=1e-6,
    )
    assert torch.equal(got[off], nearest[off])


def test_mx_scale_is_smallest_unclipped_power_of_two():
    amax = torch.tensor([0.0123, 1.0, 6.0, 6.01, 47.0])
    scale = fp4_scale(amax, "mxfp4")
    assert torch.equal(torch.log2(scale), torch.round(torch.log2(scale)))
    assert torch.all(amax / scale <= 6.0)
    assert torch.all(amax / (scale / 2) > 6.0)


def test_nv_scale_is_e4m3_times_tensor_scale():
    torch.manual_seed(0)
    amax = torch.rand(64) * 3 + 1e-3
    tensor_amax = amax.max()
    second = tensor_amax / (6.0 * E4M3_MAX)
    scale = fp4_scale(amax, "nvfp4", tensor_amax)
    first = scale / second
    assert torch.allclose(first, first.to(torch.float8_e4m3fn).float())
    assert first.max() <= E4M3_MAX
    # E4M3 rounding of the block scale changes it by at most 1/16 (3 mantissa bits).
    assert torch.all(((scale - amax / 6.0).abs() / (amax / 6.0)) <= 1 / 16 + 1e-6)


@pytest.mark.parametrize("grid", ["mxfp4", "nvfp4"])
def test_weight_scale_and_gptq(grid):
    """compute_scale + GPTQ on an FP4 grid give codes in [-7, 7] whose
    dequantization is close to the weight, and GPTQ with identity H is RTN."""
    torch.manual_seed(0)
    block = FP4_BLOCK[grid]
    w = torch.randn(16, 128)
    qparams = qrange(4, grid)
    res = compute_scale(w, 4, grid, "group", block, (1.0, 0.95, 0.9, 0.85, 0.8))
    assert res.scale_compact.shape == (16, 128 // block)
    mask = torch.ones_like(w, dtype=torch.bool)
    codes = gptq_quantize(w, torch.eye(128), mask, res.scale, qparams, grid, alpha=0.0, damp=0.0)
    assert codes.abs().max() <= 7
    rtn = quantize(w, res.scale, qparams, grid)
    assert torch.equal(codes, rtn)
    err = (dequantize(codes, res.scale, qparams, grid) - w).pow(2).mean() / w.pow(2).mean()
    assert err < 0.02


@pytest.mark.parametrize("grid", ["mxfp4", "nvfp4"])
def test_activation_rows_independent_of_batch(grid):
    torch.manual_seed(0)
    x = torch.randn(4, 256, dtype=torch.float16)
    full = fp4_fake_quantize_rows(x, grid)
    one = fp4_fake_quantize_rows(x[1:2], grid)
    assert torch.equal(full[1:2], one)
    rel = (full.float() - x.float()).pow(2).mean() / x.float().pow(2).mean()
    assert rel < 0.02


def test_integer_grids_unchanged():
    """The optional grid argument leaves integer dequantization as before."""
    torch.manual_seed(0)
    for grid in ("midtread", "midrise"):
        qparams = qrange(4, grid)
        x = torch.randn(8, 64)
        scale = x.abs().amax(dim=1, keepdim=True) / 7
        codes = quantize(x, scale, qparams, grid)
        _, _, offset = qparams
        assert torch.equal(dequantize(codes, scale, qparams, grid), (codes.float() + offset) * scale)
        assert torch.equal(dequantize(codes, scale, qparams), (codes.float() + offset) * scale)


def _fp4_recipe(grid: str, abits: int = 4) -> CompressionRecipe:
    block = GranularitySpec("group", FP4_BLOCK[grid])
    return CompressionRecipe(
        model="llama2-7b",
        weight=WeightQuantSpec(bits=4, granularity=block, grid=grid),
        activation=ActivationQuantSpec(bits=abits, granularity=block, grid=grid),
        kv_cache=KVQuantSpec(k_bits=16, v_bits=16),
    )


@pytest.mark.parametrize("grid", ["mxfp4", "nvfp4"])
def test_recipe_and_name(grid):
    recipe = _fp4_recipe(grid)
    recipe.validate()
    assert f"w4a4-{grid}_" in run_name(recipe)
    assert "__h" not in recipe.compression_tag()  # nothing hidden: the format is in the name
    bad = CompressionRecipe(
        model="llama2-7b",
        weight=WeightQuantSpec(bits=4, granularity=GranularitySpec("group", 128), grid=grid),
    )
    with pytest.raises(ValueError):
        bad.validate()
