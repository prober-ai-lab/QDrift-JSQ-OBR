# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE surgery is exact: a tiny random Qwen4 model (needs transformers >= 5.26).

    python -m pytest tests/test_moe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4MoeForCausalLM"):
    pytest.skip("transformers has no Qwen4", allow_module_level=True)

from qdrift.moe.qwen4 import (  # noqa: E402
    block_targets,
    fake_quant,
    hadamard,
    rotate_block_,
    set_activation_bits,
    wrap_model,
)


def _tiny() -> torch.nn.Module:
    from transformers import AutoConfig, Qwen4MoeForCausalLM

    config = AutoConfig.for_model(
        "qwen4_moe_text",
        hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
        linear_value_head_dim=16, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        num_experts=8, num_experts_per_tok=2, vocab_size=512, hc_lowrank=16, ple_embed_dim=64,
        ple_layer_ids=[2], ngram_vocab_size_base=101, indexer_head_dim=16, indexer_n_heads=2,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        mtp_num_hidden_layers=0, eos_token_id=1,
    )
    torch.manual_seed(0)
    model = Qwen4MoeForCausalLM(config).float().eval()
    for p in model.parameters():  # nonzero norm/gate weights so every path is exercised
        if p.dim() == 1 and float(p.abs().sum()) == 0.0:
            p.data.normal_(0, 0.1)
    return model


@torch.no_grad()
def test_hadamard_is_orthogonal() -> None:
    x = torch.randn(5, 64, dtype=torch.float64)
    assert torch.allclose(hadamard(hadamard(x.float())).double(), x, atol=1e-5)


@torch.no_grad()
def test_wrapped_rotated_model_is_exact() -> None:
    model = _tiny()
    ids = torch.randint(0, 512, (2, 24))
    ref = model(ids).logits
    wrap_model(model)
    unrotated = model(ids).logits  # not yet rotated: the exact W x
    assert torch.allclose(unrotated, ref, atol=1e-5, rtol=1e-5), float((unrotated - ref).abs().max())
    for layer in model.model.layers[:2]:  # a mix of rotated and unrotated blocks
        rotate_block_(layer)
    out = model(ids).logits
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4), float((out - ref).abs().max())
    for layer in model.model.layers[2:]:
        rotate_block_(layer)
    out = model(ids).logits
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4), float((out - ref).abs().max())


@torch.no_grad()
def test_targets_cover_every_compressed_weight_and_write_back() -> None:
    model = _tiny()
    wrap_model(model)
    layer = model.model.layers[0]
    groups = block_targets(0, layer)
    assert len(groups["moe_in"]) == 2 + 2 * 8 and len(groups["moe_out"]) == 1 + 8
    target = groups["moe_in"][2 + 2 * 3 + 1]  # expert 3, up_proj
    assert target.name == "model.layers.0.mlp.experts.3.up_proj"
    new = torch.randn_like(target.get())
    target.set(new)
    assert torch.equal(layer.mlp.gate_up.data[3, 32:], new)


@torch.no_grad()
def test_activation_quantizer_is_max_over_7() -> None:
    z = torch.tensor([[-7.0, 3.5, 1.0, 0.2]])
    q = fake_quant(z, 4, "midtread")
    assert torch.allclose(q, torch.tensor([[-7.0, 4.0, 1.0, 0.0]]))
    model = _tiny()
    wrap_model(model)
    set_activation_bits(model, 4, "midtread")
    assert model.model.layers[3].mlp.a_bits == 4


@torch.no_grad()
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_on_device_runs_a_block_and_restores_the_host_copy() -> None:
    from qdrift.moe.qwen4 import on_device

    model = _tiny()
    layer = model.model.layers[0]
    before = {name: p.data_ptr() for name, p in layer.named_parameters()}
    with on_device(layer, "cuda") as block:
        assert all(p.is_cuda for p in block.parameters())
    assert {name: p.data_ptr() for name, p in layer.named_parameters()} == before
    assert not any(p.is_cuda for p in layer.parameters())


@torch.no_grad()
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_on_device_rotates_the_copy_to_the_same_bits() -> None:
    """A block run through on_device (rotated on the device copy) gives bit-identical
    outputs to the same block rotated for good: auto's reference matches its suffix."""
    from qdrift.moe.qwen4 import move_block, on_device

    model = _tiny().to(torch.bfloat16)
    wrap_model(model)
    layer = model.model.layers[0]
    x = torch.randn(2, 16, 64 * 4, dtype=torch.bfloat16, device="cuda")
    position = model.model.rotary_emb.to("cuda")(x, torch.arange(16, device="cuda").view(1, 1, -1).expand(3, 2, -1))
    with on_device(layer, "cuda") as block:
        transient = block(x, position_embeddings=position)
    assert not layer.mlp.rotated and not any(p.is_cuda for p in layer.parameters())
    move_block(layer, "cuda")
    rotate_block_(layer)
    assert torch.equal(layer(x, position_embeddings=position), transient)


@torch.no_grad()
def test_fast_midtread_quantizer_is_bit_identical() -> None:
    from benchmark.kernels.lib.int8_linear import quantize_activations

    torch.manual_seed(0)
    z = (torch.randn(257, 512) * torch.rand(257, 1) * 5).to(torch.bfloat16)
    z[0, :4] = torch.tensor([3.5, -3.5, 0.5, -7.0])  # ties and the extreme
    codes, scales, _, offset = quantize_activations(z.reshape(-1, 512), 4, "midtread", "token", None, 1.0)
    reference = ((codes.float() + offset) * scales.float().reshape(-1, 1)).to(z.dtype)
    assert torch.equal(fake_quant(z, 4, "midtread"), reference)


@torch.no_grad()
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_grouped_experts_match_the_loop() -> None:
    model = _tiny().to(torch.bfloat16).cuda()
    wrap_model(model)
    moe = model.model.layers[0].mlp
    rotate_block_(model.model.layers[0])
    moe.a_bits = 4
    x = torch.randn(1, 64, 64, dtype=torch.bfloat16, device="cuda")
    loop = moe(x)
    moe.grouped = True
    grouped = moe(x)
    assert torch.allclose(grouped.float(), loop.float(), atol=2e-2, rtol=2e-2), float((grouped - loop).abs().max())
