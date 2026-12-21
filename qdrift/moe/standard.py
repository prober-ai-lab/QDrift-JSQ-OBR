# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OLMoE-1B-7B and DeepSeek-MoE-16B for compression: the scheme of :mod:`qdrift.moe.qwen4`.

Both are pre-norm decoders with a plain residual and grouped routed experts: OLMoE has
64 routed experts (top 8, softmax router, no shared expert); DeepSeek-MoE-16B has 64
routed experts (top 6, softmax router) plus two shared experts that act as one MLP, and
a dense MLP in block 0.  As for Qwen4, every compressed linear stores ``W H`` and
applies ``H`` to its input online before the activation quantizer (no residual rotation,
so both models go through the same code path as Qwen4).  DeepSeek-MoE's widths 1408,
2816 and 10944 use Paley x Sylvester Hadamard matrices (:func:`qwen4.hadamard_matrix`).

Compressed: ``q/k/v/o_proj``, the shared expert (DeepSeek-MoE), block 0's dense MLP
(DeepSeek-MoE, handled as a shared expert of a block without routed experts) and every
routed expert.  Routers, norms, embeddings and head stay in BF16.

DeepSeek-MoE's own modelling code predates transformers 5, so the model is assembled
from transformers' Llama decoder (its attention is Llama's) with the MoE block below.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from qdrift.models.backbone import resolve_model_source
from qdrift.moe.qwen4 import DTYPE, HadamardLinear, QMoE, fake_quant, hadamard

__all__ = ["STANDARD_MODELS", "QStdMoE", "load_moe", "wrap_model"]

STANDARD_MODELS = ("olmoe-1b-7b", "deepseek-moe-16b")


class _Router(nn.Module):
    """DeepSeek-MoE's softmax top-k router without renormalisation (``norm_topk_prob``
    false), with OLMoE's interface: ``(logits, top-k weights, top-k indices)``."""

    def __init__(self, experts: int, hidden: int, top_k: int) -> None:
        super().__init__()
        self.top_k = top_k
        self.weight = nn.Parameter(torch.empty(experts, hidden))

    def forward(self, x: torch.Tensor):
        logits = F.linear(x.reshape(-1, x.shape[-1]), self.weight)
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        top, idx = torch.topk(probs, self.top_k, dim=-1)
        return logits, top.to(logits.dtype), idx


class _MLP(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _DeepseekMoE(nn.Module):
    """DeepSeek-MoE's MoE block (BF16 reference; :class:`QStdMoE` replaces it)."""

    def __init__(self, raw: dict) -> None:
        super().__init__()
        hidden, inter, experts = raw["hidden_size"], raw["moe_intermediate_size"], raw["n_routed_experts"]
        self.gate = _Router(experts, hidden, raw["num_experts_per_tok"])
        self.gate_up_proj = nn.Parameter(torch.empty(experts, 2 * inter, hidden))
        self.down_proj = nn.Parameter(torch.empty(experts, hidden, inter))
        self.shared_experts = _MLP(hidden, inter * raw["n_shared_experts"])


class QStdMoE(QMoE):
    """:class:`QMoE` for a block with an optional shared expert (added without a gate)
    and optional routed experts (none: block 0's dense MLP of DeepSeek-MoE, which then
    is the "shared expert" of the block and reads every token)."""

    def __init__(self, gate: nn.Module | None, shared: nn.Module | None, gate_up, down, shared_name: str) -> None:
        nn.Module.__init__(self)
        self.gate = gate
        self.has_shared = shared is not None
        self.shared_name = shared_name
        if shared is not None:
            self.shared_gate = HadamardLinear(shared.gate_proj)
            self.shared_up = HadamardLinear(shared.up_proj)
            self.shared_down = HadamardLinear(shared.down_proj)
        if gate_up is not None:
            self.gate_up = nn.Parameter(gate_up.data, requires_grad=False)
            self.down = nn.Parameter(down.data, requires_grad=False)
            self.num_experts = int(self.gate_up.shape[0])
            self.inter = int(self.down.shape[2])
        else:
            self.gate_up = self.down = None
            self.num_experts, self.inter = 0, 0
        self.a_bits = 16
        self.a_grid = "midtread"
        self.tap = None
        self.rotated = False
        self.grouped = False

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        shape = hidden.shape
        x = hidden.reshape(-1, shape[-1])
        if self.num_experts:
            _, weights, idx = self.gate(x)
        else:
            weights, idx = None, torch.empty(x.shape[0], 0, dtype=torch.long, device=x.device)
        if self.tap is not None:
            self.tap(x, idx)
        zq = fake_quant(hadamard(x) if self.rotated else x, self.a_bits, self.a_grid)
        if self.num_experts:
            out = self.experts(zq, idx, weights)
        else:
            out = torch.zeros_like(x)
        if self.has_shared:
            shared = F.silu(F.linear(zq, self.shared_gate.weight)) * F.linear(zq, self.shared_up.weight)
            out = out + self.shared_down(shared)
        return out.reshape(shape)


def wrap_model(model: nn.Module) -> None:
    """Swap ``q/k/v/o_proj`` for :class:`HadamardLinear` and each MLP for a :class:`QStdMoE`."""
    for layer in model.model.layers:
        attn = layer.self_attn
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(attn, name, HadamardLinear(getattr(attn, name)))
        mlp = layer.mlp
        if hasattr(mlp, "experts") and hasattr(mlp.experts, "gate_up_proj"):  # OLMoE
            layer.mlp = QStdMoE(mlp.gate, None, mlp.experts.gate_up_proj, mlp.experts.down_proj, "")
        elif isinstance(mlp, _DeepseekMoE):
            layer.mlp = QStdMoE(mlp.gate, mlp.shared_experts, mlp.gate_up_proj, mlp.down_proj, "mlp.shared_experts")
        else:  # DeepSeek-MoE block 0: dense MLP
            layer.mlp = QStdMoE(None, mlp, None, None, "mlp")


def _load_olmoe(source: str) -> nn.Module:
    from transformers import OlmoeForCausalLM

    return OlmoeForCausalLM.from_pretrained(source, dtype=DTYPE, low_cpu_mem_usage=True, device_map="cpu")


def _load_deepseek(source: str) -> nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    raw = json.loads((Path(source) / "config.json").read_text(encoding="utf-8"))
    if raw.get("rope_scaling") or raw.get("attention_bias") or raw.get("scoring_func", "softmax") != "softmax" \
            or raw.get("norm_topk_prob") or raw.get("moe_layer_freq", 1) != 1:
        raise ValueError(f"{source}: not the DeepSeek-MoE-16B configuration this loader assembles")
    config = LlamaConfig(
        vocab_size=raw["vocab_size"], hidden_size=raw["hidden_size"], intermediate_size=raw["intermediate_size"],
        num_hidden_layers=raw["num_hidden_layers"], num_attention_heads=raw["num_attention_heads"],
        num_key_value_heads=raw["num_key_value_heads"], max_position_embeddings=raw["max_position_embeddings"],
        rms_norm_eps=raw["rms_norm_eps"], rope_parameters={"rope_type": "default", "rope_theta": raw["rope_theta"]},
        tie_word_embeddings=raw.get("tie_word_embeddings", False), attention_bias=False, mlp_bias=False,
        bos_token_id=raw.get("bos_token_id"), eos_token_id=raw.get("eos_token_id"), hidden_act="silu",
    )
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
        for index, layer in enumerate(model.model.layers):
            if index >= raw["first_k_dense_replace"]:
                layer.mlp = _DeepseekMoE(raw)
    experts = raw["n_routed_experts"]
    state: dict[str, torch.Tensor] = {}
    loose: dict[str, torch.Tensor] = {}
    index = json.loads((Path(source) / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(str(Path(source) / shard), framework="pt", device="cpu") as f:
            for key in f.keys():
                (loose if ".mlp.experts." in key else state)[key] = f.get_tensor(key).to(DTYPE)
    for i in range(raw["first_k_dense_replace"], raw["num_hidden_layers"]):
        p = f"model.layers.{i}.mlp"
        state[f"{p}.gate_up_proj"] = torch.stack([
            torch.cat([loose.pop(f"{p}.experts.{e}.gate_proj.weight"), loose.pop(f"{p}.experts.{e}.up_proj.weight")])
            for e in range(experts)
        ])
        state[f"{p}.down_proj"] = torch.stack([loose.pop(f"{p}.experts.{e}.down_proj.weight") for e in range(experts)])
    if loose:
        raise ValueError(f"unused expert tensors, e.g. {next(iter(loose))}")
    model.load_state_dict(state, strict=True, assign=True)
    model.model.rotary_emb = LlamaRotaryEmbedding(config)  # non-persistent buffers, not in the state
    return model


def load_moe(model_name: str, manifest_path: str | Path = "modelzoo/manifest.yaml") -> nn.Module:
    """The model in BF16 on the host."""
    source = resolve_model_source(model_name, manifest_path)
    model = _load_olmoe(source) if model_name.startswith("olmoe") else _load_deepseek(source)
    model.eval()
    model.config.use_cache = False
    return model
