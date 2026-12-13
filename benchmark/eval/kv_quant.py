# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fake-quantized KV cache for accuracy evaluation (PPL and zero-shot).

Every softmax-attention layer sees keys and values that went through the recipe's KV quantizer,
exactly as if they had been read back from a quantized cache, also during the single prefill
pass that PPL and lm-eval use (QuaRot's evaluation protocol):

* keys are quantized after RoPE; queries and keys first get the same per-head Hadamard
  (QuaRot's online key rotation), which leaves ``q k^T`` unchanged and spreads key outliers;
* values are quantized per head.  Dense backbones already carry QuaRot's per-head Hadamard in
  ``v_proj`` (see ``qdrift.models.rotation.rotate_attention``).  Backbones without it
  (``rotate_values=True``) get an online per-head Hadamard on V and its inverse on the attention
  output, which is exact because attention is linear in V;
* the quantizer is symmetric per (token, head) over ``head_dim``: scale ``clip * amax / qmax``,
  codes rounded and clamped to ``[-qmax, qmax]`` (mid-tread, the activation quantizer's max/7
  convention at 4 bits; mid-rise uses ``(c + 0.5) * s``).

The wrapper is registered as a transformers attention implementation around SDPA, so it applies
to every call path (PPL, lm-eval, generation) and only to softmax-attention layers; linear
attention layers of hybrid models keep a recurrent state, not a KV cache, and are untouched.
"""

from __future__ import annotations

import torch

from qdrift.quant.quantize import qrange
from qdrift.quarot.hadamard import matmul_hadU

__all__ = ["fake_quantize_heads", "install_kv_quantization"]

IMPL = "qdrift_kvq"


def fake_quantize_heads(x: torch.Tensor, bits: int, grid: str, clip_ratio: float = 1.0) -> torch.Tensor:
    """Quantize-dequantize ``x`` symmetrically per row of its last dimension."""
    if bits >= 16:
        return x
    qmin, qmax, offset = qrange(bits, grid)
    work = x.float()
    amax = work.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) * clip_ratio
    if offset:
        # Mid-rise: levels (c + 0.5) * s with c in [qmin, qmax]; the largest level is qmax + 0.5.
        scale = amax / (qmax + offset)
        level = torch.floor(work.abs() / scale).clamp(max=qmax)
        codes = torch.where(work < 0, -level - 1, level).clamp(qmin, qmax)
        out = (codes + offset) * scale
    else:
        scale = amax / qmax
        out = torch.round(work / scale).clamp(-qmax, qmax) * scale
    return out.to(x.dtype)


def _had(x: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    return matmul_hadU(x.contiguous(), transpose=transpose)


def install_kv_quantization(model: torch.nn.Module, kv_spec, rotate_values: bool = False) -> bool:
    """Route the model's softmax attention through the fake-quantized KV path.

    ``kv_spec`` is a ``KVQuantSpec`` (``k_bits``, ``v_bits``, ``grid``, clip ratios).  Returns
    False (and leaves the model unchanged) when both K and V stay at 16 bits.
    """
    k_bits, v_bits = int(kv_spec.k_bits), int(kv_spec.v_bits)
    if k_bits >= 16 and v_bits >= 16:
        return False
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface, sdpa_mask

    grid = str(kv_spec.grid)
    k_clip = float(getattr(kv_spec, "k_clip_ratio", 1.0))
    v_clip = float(getattr(kv_spec, "v_clip_ratio", 1.0))

    def attention(module, query, key, value, attention_mask, **kwargs):
        # query: [b, heads, seq, d]; key/value: [b, kv_heads, seq, d] (after RoPE and the cache).
        if k_bits < 16:
            query = _had(query)
            key = fake_quantize_heads(_had(key), k_bits, grid, k_clip)
        if v_bits < 16:
            if rotate_values:
                value = _had(value)
            value = fake_quantize_heads(value, v_bits, grid, v_clip)
        out, weights = sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
        if v_bits < 16 and rotate_values:
            out = _had(out, transpose=True)  # out: [b, seq, heads, d]; undo the per-head V rotation
        return out, weights

    AttentionInterface.register(IMPL, attention)
    if IMPL not in ALL_MASK_ATTENTION_FUNCTIONS:
        AttentionMaskInterface.register(IMPL, sdpa_mask)
    configs = {id(model.config): model.config}
    for module in model.modules():
        config = getattr(module, "config", None)
        if config is not None and hasattr(config, "_attn_implementation"):
            configs[id(config)] = config
    for config in configs.values():
        for sub in [config] + [getattr(config, k) for k in ("text_config",) if hasattr(config, k)]:
            if getattr(sub, "_attn_implementation", None) in (None, "sdpa", "eager"):
                sub._attn_implementation = IMPL
    return True


def apply_recipe_kv(model: torch.nn.Module, recipe, rotate_values: bool = False) -> bool:
    """Install the recipe's KV-cache quantizer for accuracy evaluation.

    FP4 recipes are evaluated with a 16-bit KV cache (their tables say KV16): the KV quantizer is
    integer-only, and pairing an INT4 cache with FP4 weights and activations is not a format any
    FP4 hardware runs.  Returns whether the KV cache is quantized.
    """
    from qdrift.quant.quantize import is_fp4

    if is_fp4(recipe.activation.grid) or is_fp4(recipe.weight.grid):
        return False
    applied = install_kv_quantization(model, recipe.kv_cache, rotate_values=rotate_values)
    if applied:
        kv = recipe.kv_cache
        print(f"kv cache: K{kv.k_bits}V{kv.v_bits} {kv.grid}, per token and head, "
              f"online key Hadamard{', online value Hadamard' if rotate_values else ''}", flush=True)
    return applied


def kv_eval_tag(model: torch.nn.Module) -> str:
    """'kv-quant' when the model's attention runs through the fake-quantized KV path."""
    return "kv-quant" if getattr(model.config, "_attn_implementation", None) == IMPL else "kv16"
