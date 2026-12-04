# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--mix-rule auto``: alpha as one Gauss-Newton step of the held-out KL to
the full-precision model (docs/lookahead-derivation.md, Eqs. 3-4).

    python -m pytest tests/test_auto.py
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
from qdrift.compress.recipe import CompensationSpec, CompressionRecipe  # noqa: E402
from qdrift.compress.runs import run_name  # noqa: E402
from qdrift.obr import drift as Dr  # noqa: E402
from qdrift.obr.calibrate import CalibrationStart, SequentialCalibration  # noqa: E402

WIDTH, VOCAB = 8, 11


class _Block(torch.nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.mlp = torch.nn.Module()
        self.mlp.down_proj = torch.nn.Linear(WIDTH, WIDTH, bias=False)
        self.mlp.down_proj.weight.data = torch.eye(WIDTH) + 0.3 * torch.randn(WIDTH, WIDTH, generator=g)

    def forward(self, hidden, **kwargs):
        # Linear in the weights, so the logits are exactly linear in alpha.
        return (hidden + self.mlp.down_proj(hidden),)


class _Model(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_Block(s) for s in range(3)])
        self.model.norm = torch.nn.Identity()
        self.lm_head = torch.nn.Linear(WIDTH, VOCAB, bias=False)
        g = torch.Generator().manual_seed(9)
        self.lm_head.weight.data = torch.randn(VOCAB, WIDTH, generator=g)


def _setup():
    model = _Model()
    g = torch.Generator().manual_seed(1)
    start = CalibrationStart(hidden=[torch.randn(2, 5, WIDTH, generator=g) for _ in range(2)], kwargs=[{}] * 2, inputs={})
    heldout = SequentialCalibration(model, start, park=True)
    reference = P._suffix_kl(model, heldout, None, "cpu")
    # A "compressed" block 0, so the prefix has drift.
    model.model.layers[0].mlp.down_proj.weight.data += 0.2 * torch.randn(WIDTH, WIDTH, generator=g)
    x = torch.randn(64, WIDTH, generator=g)
    z = x + 0.3 * torch.randn(64, WIDTH, generator=g)
    name = "model.layers.1.mlp.down_proj"
    layers = {name: model.model.layers[1].mlp.down_proj}
    return model, heldout, reference, x, z, name, layers


def test_step_matches_finite_differences() -> None:
    model, heldout, reference, x, z, name, layers = _setup()
    dense = layers[name].weight.data.clone()
    alpha, info = P._newton_alpha(model, layers, [name], x, z, heldout, reference, 0.01, "cpu", 1)
    assert torch.equal(layers[name].weight.data, dense)  # weights restored
    hessian, drift = Dr.drift_moments(x, z, "cpu")
    delta = Dr.correction(dense, drift, P._damped(hessian, 0.01))

    def loss(a: float) -> float:
        layers[name].weight.data = dense + a * delta
        value = P._suffix_kl(model, heldout, reference, "cpu")
        layers[name].weight.data = dense
        return value

    h = 1e-2
    first = (loss(h) - loss(-h)) / (2 * h)
    second = (loss(h) - 2 * loss(0.0) + loss(-h)) / h**2
    assert info["grad"] == pytest.approx(-first, rel=2e-2, abs=1e-6)
    assert info["curv"] == pytest.approx(second, rel=2e-2, abs=1e-6)
    assert info["kl0"] == pytest.approx(loss(0.0), rel=1e-5)
    assert alpha == min(max(info["alpha_raw"], 0.0), 1.0)


def test_no_drift_gives_zero() -> None:
    model, heldout, reference, x, _, name, layers = _setup()
    alpha, info = P._newton_alpha(model, layers, [name], x, x.clone(), heldout, reference, 0.01, "cpu", 1)
    assert alpha == 0.0 and info["alpha_raw"] == 0.0


def test_full_precision_prefix_needs_no_correction() -> None:
    """With an exact prefix the model already equals the reference: the gradient is 0."""
    model = _Model()
    g = torch.Generator().manual_seed(1)
    start = CalibrationStart(hidden=[torch.randn(2, 5, WIDTH, generator=g) for _ in range(2)], kwargs=[{}] * 2, inputs={})
    heldout = SequentialCalibration(model, start, park=True)
    reference = P._suffix_kl(model, heldout, None, "cpu")
    x = torch.randn(64, WIDTH, generator=g)
    z = x + 0.3 * torch.randn(64, WIDTH, generator=g)
    name = "model.layers.1.mlp.down_proj"
    _, info = P._newton_alpha(model, {name: model.model.layers[1].mlp.down_proj}, [name], x, z, heldout, reference, 0.01, "cpu", 1)
    assert abs(info["grad"]) < 1e-3 * info["curv"]


def test_names() -> None:
    comp = CompensationSpec(method="drift", mix_rule="auto")
    recipe = CompressionRecipe(compensation=comp)
    recipe.validate()
    assert run_name(recipe).endswith("_qdrift-auto_seed42")
    assert CompensationSpec.from_dict(comp.to_dict()) == comp
    assert comp.to_dict()["mix_alpha"] == "newton-kl-v32c4+32wt2"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_offload_is_bit_identical() -> None:
    """``--offload`` (blocks on the host, moved one at a time) gives the same
    reference, KL and step as the model on the device.  As in the pipeline, the
    model is placed before the held-out stream is built."""
    results = []
    for park in (False, True):
        model = _Model().to("cuda")
        if park:
            model.model.layers.to("cpu")
            model._qdrift_offload_device = "cuda"
        g = torch.Generator().manual_seed(1)
        hidden = [torch.randn(2, 5, WIDTH, generator=g) for _ in range(2)]
        heldout = SequentialCalibration(model, CalibrationStart(hidden=hidden, kwargs=[{}] * 2, inputs={}), park=True)
        reference = P._suffix_kl(model, heldout, None, "cuda")
        with torch.no_grad():
            model.model.layers[0].mlp.down_proj.weight.data += 0.2 * torch.randn(WIDTH, WIDTH, generator=g).to(
                model.model.layers[0].mlp.down_proj.weight.device
            )
        x = torch.randn(64, WIDTH, generator=g)
        z = x + 0.3 * torch.randn(64, WIDTH, generator=g)
        name = "model.layers.1.mlp.down_proj"
        layers = {name: model.model.layers[1].mlp.down_proj}
        kl = P._suffix_kl(model, heldout, reference, "cuda")
        alpha, info = P._newton_alpha(model, layers, [name], x, z, heldout, reference, 0.01, "cuda", 1)
        assert next(model.model.layers.parameters()).device.type == ("cpu" if park else "cuda")
        results.append((torch.stack(reference), kl, alpha, info))
    (ref0, kl0, a0, i0), (ref1, kl1, a1, i1) = results
    assert torch.equal(ref0, ref1) and kl0 == kl1 and a0 == a1 and i0 == i1
