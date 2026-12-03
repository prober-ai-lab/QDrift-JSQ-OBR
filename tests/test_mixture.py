# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QDrift's objective alpha (a) + (1 - alpha) (b).

    python -m pytest tests/test_mixture.py
"""

from __future__ import annotations

import sys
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
    PruneSpec,
    WeightQuantSpec,
    GranularitySpec,
)
from qdrift.compress.runs import run_metadata, run_name  # noqa: E402
from qdrift.quant.quantize import qrange  # noqa: E402


def _inputs(rows=512, cols=32, seed=0, dtype=torch.float32):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, cols, generator=generator, dtype=dtype)
    x = x @ (0.3 * torch.randn(cols, cols, generator=generator, dtype=dtype) + torch.eye(cols, dtype=dtype))
    z = x + 0.3 * torch.randn(rows, cols, generator=generator, dtype=dtype) @ (
        0.5 * torch.eye(cols, dtype=dtype) + 0.2 * torch.randn(cols, cols, generator=generator, dtype=dtype)
    )
    return x, z


def test_names_and_validation() -> None:
    for comp, tag in (
        (CompensationSpec(method="obr"), "_seq_seed42"),
        (CompensationSpec(method="drift"), "_qdrift_seed42"),
        (CompensationSpec(method="drift", mix_asym=0.5), "_qdrift-a0.5_seed42"),
        (CompensationSpec(method="drift", mix_asym=0.0), "_qdrift-a0_seed42"),
    ):
        recipe = CompressionRecipe(compensation=comp)
        recipe.validate()
        assert run_name(recipe).endswith(tag)
        assert CompensationSpec.from_dict(comp.to_dict()) == comp
    assert "mix_asym" not in CompensationSpec(method="drift").to_dict()
    for bad in (
        CompensationSpec(method="drift", mix_asym=1.2),
        CompensationSpec(method="drift", mix_asym=-0.1),
        CompensationSpec(method="obr", mix_asym=0.5),
    ):
        with pytest.raises(ValueError):
            bad.validate()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("alpha", [1.0, 0.0, 0.4])
def test_drift_statistics(streaming, alpha, monkeypatch) -> None:
    x, z = _inputs()
    if streaming:
        monkeypatch.setattr(P, "_HESSIAN_STREAM_ROWS", 100)
        hessian, system, diff = P._hessians_streaming(x, z, 0.0, "cpu", alpha)
    else:
        hessian, system, diff = P._hessians(x, z, 0.0, alpha)
    n = len(z)
    hz, d = z.t() @ z / n, (z - x).t() @ z / n
    assert torch.allclose(hessian, hz, atol=1e-4)
    assert torch.allclose(system, hessian, atol=1e-4)
    if alpha == 0.0:
        assert diff is None
    else:
        assert torch.allclose(diff, alpha * d, atol=1e-4)


@pytest.mark.parametrize("alpha", [1.0, 0.5, 0.3])
def test_target_is_the_objective_optimum(alpha) -> None:
    """``w* = W - (alpha W D) H^-1`` solves the normal equations of
    alpha (a) + (1 - alpha) (b)."""
    x, z = _inputs(dtype=torch.float64)
    weight = torch.randn(6, x.shape[1], generator=torch.Generator().manual_seed(3), dtype=torch.float64)
    hessian, _, diff = P._hessians(x, z, 0.0, alpha)
    drift = P.drift_weight(weight, diff) if diff is not None else None
    got = P._unconstrained_target(weight, hessian, drift)
    n = len(z)
    hz, xz = z.t() @ z / n, x.t() @ z / n
    # d/dV: alpha (V hz - W xz) + (1 - alpha) (V hz - W hz) = 0
    rhs = weight @ (alpha * xz + (1 - alpha) * hz)
    assert torch.allclose(got, torch.linalg.solve(hz, rhs.t()).t(), atol=1e-8)


def _layer_recipe(comp: CompensationSpec) -> CompressionRecipe:
    return CompressionRecipe(
        weight=WeightQuantSpec(bits=4, granularity=GranularitySpec("channel", None), grid="midtread", method="gptq"),
        prune=PruneSpec(sparsity=0.5, structure="unstructured", criterion="sparsegpt"),
        compensation=comp,
    )


def test_obr_is_alpha_zero(monkeypatch) -> None:
    """With alpha = 0 the compressed layer is OBR's, whatever the drift."""
    monkeypatch.setattr(P.torch.cuda, "set_device", lambda device: None)
    x, z = _inputs(rows=256, cols=64, seed=5)
    weight = torch.randn(16, 64, generator=torch.Generator().manual_seed(7))
    qparams = qrange(4, "midtread")
    obr = P._process_full_layer(_layer_recipe(CompensationSpec(method="obr")), qparams, "l", weight, z, None, "cpu", True)
    mix = P._process_full_layer(
        _layer_recipe(CompensationSpec(method="drift", mix_asym=0.0)),
        qparams, "l", weight, x, z, "cpu", True,
    )
    asym = P._process_full_layer(_layer_recipe(CompensationSpec(method="drift")), qparams, "l", weight, x, z, "cpu", True)
    assert torch.equal(mix.new_weight, obr.new_weight)
    assert not torch.allclose(asym.new_weight.float(), obr.new_weight.float(), atol=1e-6)


def test_variant_recipes_validate_with_a_mixture() -> None:
    """The fp16 baselines drop the drift weight; every variant must still validate."""
    from qdrift.compress.recipe import variant_recipes

    recipe = CompressionRecipe(
        prune=PruneSpec(sparsity=0.5, structure="4:8"),
        compensation=CompensationSpec(method="drift", mix_asym=0.25),
        pairwise_fraction=1.0,
    )
    variants = variant_recipes(recipe)
    for variant in variants.values():
        variant.validate()
    assert variants["dense"].compensation.method == "none"
    assert variants["sparse"].compensation.method == "obr"
    assert variants["joint"].compensation.mix_asym == 0.25


def test_localized_mixture_scope() -> None:
    """``mix_blocks`` / ``mix_modules`` give the weight inside the scope and
    OBR's 0 outside; the defaults apply it everywhere."""
    attn, gate, down = "model.layers.{}.self_attn.q_proj", "model.layers.{}.mlp.gate_proj", "model.layers.{}.mlp.down_proj"
    full = CompensationSpec(method="drift")
    assert full.is_global_mix() and full.mix_for(None) == 1.0
    early = CompensationSpec(method="drift", mix_blocks=(0, 7))
    assert early.mix_for(attn.format(7)) == 1.0
    assert early.mix_for(attn.format(8)) == 0.0
    assert early.mix_for(down.format(31)) == 0.0
    mlp_in = CompensationSpec(method="drift", mix_asym=0.25, mix_modules="mlp_in")
    assert mlp_in.mix_for(gate.format(3)) == 0.25
    assert mlp_in.mix_for(gate.format(3).replace("gate", "up")) == 0.25
    assert mlp_in.mix_for(down.format(3)) == 0.0
    assert mlp_in.mix_for(attn.format(3)) == 0.0
    attn_only = CompensationSpec(method="drift", mix_modules="attn")
    assert attn_only.mix_for("model.layers.0.self_attn.o_proj") == 1.0
    assert attn_only.mix_for(down.format(0)) == 0.0
    for comp, tag in (
        (early, "_qdrift-L0-7_seed42"),
        (CompensationSpec(method="drift", mix_modules="attn"), "_qdrift-Mattn_seed42"),
        (CompensationSpec(method="drift", mix_asym=0.25, mix_blocks=(8, 31)), "_qdrift-a0.25-L8-31_seed42"),
    ):
        recipe = CompressionRecipe(compensation=comp)
        recipe.validate()
        assert run_name(recipe).endswith(tag)
        assert CompensationSpec.from_dict(comp.to_dict()) == comp
    assert "mix_blocks" not in full.to_dict() and "mix_modules" not in full.to_dict()
    for bad in (
        CompensationSpec(method="obr", mix_blocks=(0, 3)),
        CompensationSpec(method="drift", mix_blocks=(5, 2)),
        CompensationSpec(method="drift", mix_modules="mlp"),
    ):
        with pytest.raises(ValueError):
            bad.validate()
    # Layers sharing one input must share one mixture.
    recipe = CompressionRecipe(compensation=mlp_in)
    assert P._mix(recipe, [gate.format(1), gate.format(1).replace("gate", "up")]) == 0.25
    with pytest.raises(ValueError):
        P._mix(recipe, [gate.format(1), down.format(1)])


def test_localized_mixture_layers(monkeypatch) -> None:
    """In scope the layer equals the global mixture's, out of scope OBR's."""
    monkeypatch.setattr(P.torch.cuda, "set_device", lambda device: None)
    x, z = _inputs(rows=256, cols=64, seed=5)
    weight = torch.randn(16, 64, generator=torch.Generator().manual_seed(7))
    qparams = qrange(4, "midtread")
    inside, outside = "model.layers.2.mlp.down_proj", "model.layers.9.mlp.down_proj"
    obr = P._process_full_layer(_layer_recipe(CompensationSpec(method="obr")), qparams, outside, weight, z, None, "cpu", True)
    glob = P._process_full_layer(_layer_recipe(CompensationSpec(method="drift")), qparams, inside, weight, x, z, "cpu", True)
    local = _layer_recipe(CompensationSpec(method="drift", mix_blocks=(0, 3)))
    assert torch.equal(P._process_full_layer(local, qparams, inside, weight, x, z, "cpu", True).new_weight, glob.new_weight)
    assert torch.equal(P._process_full_layer(local, qparams, outside, weight, x, z, "cpu", True).new_weight, obr.new_weight)


def test_auto_rule_names_and_validation() -> None:
    comp = CompensationSpec(method="drift", mix_rule="auto")
    recipe = CompressionRecipe(compensation=comp)
    recipe.validate()
    assert run_name(recipe).endswith("_qdrift-auto_seed42")
    assert CompensationSpec.from_dict(comp.to_dict()) == comp
    # The alpha rule is part of the id, so no checkpoint of another rule matches.
    assert comp.to_dict()["mix_alpha"] == "newton-kl-v32c4+32wt2"
    assert "mix_alpha" not in CompensationSpec(method="drift").to_dict()
    # The grid rule is implicit: its stored names and hashes do not change.
    assert "mix_rule" not in CompensationSpec(method="drift").to_dict()
    assert CompensationSpec(method="drift").mix_rule == "grid"
    with pytest.raises(ValueError):
        comp.mix_for("model.layers.0.self_attn.q_proj")
    table = replace_table(comp, (("l", 0.3),))
    assert table.mix_for("l") == 0.3
    for bad in (
        CompensationSpec(method="obr", mix_rule="auto"),
        CompensationSpec(method="drift", mix_rule="auto", mix_asym=0.25),
        CompensationSpec(method="drift", mix_rule="auto", mix_blocks=(0, 3)),
        CompensationSpec(method="drift", mix_rule="prec"),
        CompensationSpec(method="drift", mix_rule="nope"),
    ):
        with pytest.raises(ValueError):
            bad.validate()


def replace_table(comp, rows):
    from dataclasses import replace

    return replace(comp, mix_table=rows)


def test_run_metadata_keeps_the_mixture() -> None:
    """The result JSON carries each layer's mixture, which ``--drop-checkpoint``
    would otherwise delete with the sidecar; a layer without one gets no key."""
    info = {"alpha": 0.4, "alpha_raw": 0.4, "kl0": 0.1}
    layers = {
        "auto": {"mechanism": "obr", "damping": 0.01, "mix": info, "nnz": 7},
        "plain": {"mechanism": "obr", "damping": 0.01, "nnz": 7},
    }
    recipe = CompressionRecipe(compensation=CompensationSpec(method="drift", mix_rule="auto"))
    per_layer = run_metadata(recipe, layers)["layers"]
    assert per_layer["auto"] == {"mechanism": "obr", "damping": 0.01, "mix": info}
    assert per_layer["plain"] == {"mechanism": "obr", "damping": 0.01}


def _cli_recipe(*flags: str) -> CompressionRecipe:
    import argparse

    import main as cli

    parser = argparse.ArgumentParser()
    cli._add_common_arguments(parser)
    recipe = cli._build_recipe(parser.parse_args(list(flags)))
    recipe.validate()
    return recipe


def test_cli_defaults_to_auto() -> None:
    """``--comp drift`` alone derives the weights (``auto``); a grid point must
    be asked for with ``--mix-rule grid``, so the stored run names (and recipe
    hashes) of the grid, the pure asymmetric target and OBR stay unchanged."""
    auto = _cli_recipe("--comp", "drift")
    assert auto.compensation.mix_rule == "auto"
    assert run_name(auto).endswith("_qdrift-auto_seed42")
    assert "_c128x2048wa_" in run_name(auto)  # MGAA's mixed calibration is the default
    assert "_c128x2048_" in run_name(_cli_recipe("--comp", "drift", "--calib-data", "wikitext2"))
    assert run_name(_cli_recipe("--comp", "drift", "--mix-rule", "auto")) == run_name(auto)
    assert run_name(_cli_recipe("--comp", "obr")).endswith("_seq_seed42")
    pure = _cli_recipe("--comp", "drift", "--mix-rule", "grid")
    assert run_name(pure) == run_name(CompressionRecipe(compensation=CompensationSpec(method="drift")))
    assert pure.recipe_hash() == CompressionRecipe(compensation=CompensationSpec(method="drift")).recipe_hash()
    grid = _cli_recipe("--comp", "drift", "--mix-rule", "grid", "--mix-asym", "0.25")
    assert run_name(grid).endswith("_qdrift-a0.25_seed42")
    local = _cli_recipe("--comp", "drift", "--mix-rule", "grid", "--mix-blocks", "0-7")
    assert run_name(local).endswith("_qdrift-L0-7_seed42")
    for flags in (("--mix-asym", "1"), ("--mix-blocks", "0-3"), ("--mix-modules", "attn"),
                  ("--mix-rule", "auto", "--mix-asym", "0.25")):
        with pytest.raises(SystemExit):
            _cli_recipe("--comp", "drift", *flags)
    with pytest.raises(SystemExit):
        _cli_recipe("--comp", "drift", "--mix-rule", "prec")
