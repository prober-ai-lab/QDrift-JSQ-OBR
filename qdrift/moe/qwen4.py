# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B for compression: online Hadamards, activation quantization, experts.

The hyper-connection residual (four streams read through a per-channel gate) and the
n-gram PLE convolution are not rotation-equivariant, so QuaRot's residual rotation does
not apply.  Every compressed linear ``y = W x`` instead stores ``W H`` and applies the
normalised Hadamard ``H`` (``H H^T = I``) to its input online (``x H``), before the
activation quantizer (docs/moe-derivation.md, Sec. 1-2).

Compressed: attention ``q/k/v/o_proj``, linear attention ``in_proj_qkv/in_proj_z/out_proj``,
the shared expert and every routed expert (rows of the fused ``gate_up_proj`` and
``down_proj`` tensors).  The router, ``shared_expert_gate``, ``in_proj_a/b``, the indexer,
hyper-connection and PLE linears, embeddings and head stay in BF16.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from benchmark.kernels.lib.int8_linear import quantize_activations
from qdrift.models.backbone import resolve_model_source

__all__ = [
    "HadamardLinear",
    "QMoE",
    "Target",
    "attn_in",
    "attn_out",
    "block_targets",
    "fake_quant",
    "hadamard",
    "head_logits",
    "mark_rotated",
    "load_moe",
    "move_block",
    "offload_moe",
    "on_device",
    "place_on_devices",
    "rotate_block_",
    "set_activation_bits",
    "wrap_model",
]

DTYPE = torch.bfloat16
_HADAMARD: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _sylvester(n: int) -> torch.Tensor:
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h


def _is_prime(q: int) -> bool:
    return q > 1 and all(q % p for p in range(2, int(q**0.5) + 1))


def _paley(m: int) -> torch.Tensor:
    """Paley-I Hadamard matrix of order ``m = q + 1`` (``q`` prime, ``q = 3 mod 4``),
    entries +-1: ``I + S`` with ``S = [[0, 1^T], [-1, Q]]`` and ``Q`` the Jacobsthal
    matrix ``Q_ij = chi(j - i)`` of the quadratic character."""
    q = m - 1
    squares = {(x * x) % q for x in range(1, q)}
    chi = torch.tensor([0.0] + [1.0 if r in squares else -1.0 for r in range(1, q)], dtype=torch.float64)
    i = torch.arange(q)
    jac = chi[(i[None, :] - i[:, None]) % q]
    s = torch.zeros(m, m, dtype=torch.float64)
    s[0, 1:], s[1:, 0], s[1:, 1:] = 1.0, -1.0, jac
    return torch.eye(m, dtype=torch.float64) + s


def _hadamard_unnormalised(n: int) -> torch.Tensor:
    """+-1 Hadamard matrix of order ``n``: Sylvester for a power of two, otherwise
    ``Paley(m) (x) Sylvester(n / m)`` with the smallest Paley order ``m`` that divides ``n``
    with a power-of-two cofactor (DeepSeek-MoE's 1408 = 44 * 32, 2816 = 44 * 64,
    10944 = 684 * 16)."""
    if not n & (n - 1):
        return _sylvester(n)
    for k in range((n & -n).bit_length() - 1, -1, -1):
        m = n >> k
        if (m - 1) % 4 == 3 and _is_prime(m - 1):
            return torch.kron(_paley(m), _sylvester(1 << k))
    raise ValueError(f"no Paley x Sylvester Hadamard matrix of order {n}")


def hadamard_matrix(n: int, device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalised Hadamard matrix ``H`` of order ``n`` (``H H^T = I``; symmetric for a
    power of two, where it is the Sylvester Walsh-Hadamard matrix)."""
    key = (n, str(device), dtype)
    if key not in _HADAMARD:
        _HADAMARD[key] = (_hadamard_unnormalised(n) / n**0.5).to(device=device, dtype=dtype)
    return _HADAMARD[key]


def hadamard(x: torch.Tensor) -> torch.Tensor:
    """``x H`` over the last dimension, computed in float32, returned in ``x``'s dtype."""
    return (x.float() @ hadamard_matrix(x.shape[-1], x.device)).to(x.dtype)


def fake_quant(z: torch.Tensor, bits: int, grid: str) -> torch.Tensor:
    """The deployed activation quantizer (per token, symmetric, max|z| / 7 at 4 bits),
    dequantized: the same quantizer the dense models' evaluation runs."""
    if bits >= 16:
        return z
    if grid == "midtread":
        # The same float32 operations as the reference path below (symmetric codes
        # -qmax..qmax, scale = max|z| / qmax, round half to even): bit-identical, without
        # the int8 round trip (tests/test_moe.py).
        qmax = 2 ** (bits - 1) - 1
        x = z.float()
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
        return (torch.round(x / scale).clamp(-qmax, qmax) * scale).to(z.dtype)
    flat = z.reshape(-1, z.shape[-1])
    rows, cols = flat.shape
    codes, scales, group, offset = quantize_activations(flat, bits, grid, "token", None, 1.0)
    groups = scales.reshape(rows, -1).shape[1]
    deq = (codes.float().reshape(rows, groups, -1)[..., : cols // groups] + offset) * scales.float().reshape(
        rows, groups, 1
    )
    return deq.reshape(z.shape).to(z.dtype)


def _rotate_input_(weight: torch.Tensor) -> None:
    """``W <- W H`` in place, in float32 without TF32 (exact to well below BF16's
    rounding; deterministic, so every copy of a block rotates to the same bits)."""
    h = hadamard_matrix(weight.shape[-1], weight.device, torch.float32)
    flat = weight.reshape(-1, weight.shape[-1])
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for start in range(0, flat.shape[0], 8192):
            part = flat[start : start + 8192]
            part.copy_((part.float() @ h).to(weight.dtype))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32


class HadamardLinear(nn.Module):
    """``y = (W H) Q_a(H x)``; ``weight`` holds ``W H`` once :func:`rotate_block_` ran."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        if linear.bias is not None:
            raise ValueError("compressed Qwen4 linears have no bias")
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.weight = nn.Parameter(linear.weight.data, requires_grad=False)
        self.a_bits = 16
        self.a_grid = "midtread"
        self.tap: Callable[[torch.Tensor], None] | None = None
        # False until rotate_block_ (or a checkpoint) puts W H in ``weight``: the
        # unrotated module computes the exact W x, so a block can run before rotation.
        self.rotated = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = hadamard(x) if self.rotated else x
        if self.tap is not None:
            self.tap(z)
        return F.linear(fake_quant(z, self.a_bits, self.a_grid), self.weight)


class QMoE(nn.Module):
    """Qwen4's sparse MoE block with online Hadamards and activation quantization.

    The router and the shared-expert gate read the BF16 input ``x``; the shared and
    routed experts read ``Q_a(x H)``, and each down projection ``Q_a(H a)``.  ``tap``
    receives ``(x, routing indices)`` of every forward (calibration captures)."""

    has_shared = True  # one shared expert (the generic blocks of qdrift.moe.standard may have none)

    def __init__(self, block: nn.Module) -> None:
        super().__init__()
        self.gate = block.gate
        self.shared_expert_gate = block.shared_expert_gate
        shared = block.shared_expert
        self.shared_gate = HadamardLinear(shared.gate_proj)
        self.shared_up = HadamardLinear(shared.up_proj)
        self.shared_down = HadamardLinear(shared.down_proj)
        experts = block.experts
        self.gate_up = nn.Parameter(experts.gate_up_proj.data, requires_grad=False)
        self.down = nn.Parameter(experts.down_proj.data, requires_grad=False)
        self.num_experts = int(self.gate_up.shape[0])
        self.inter = int(self.down.shape[2])
        self.a_bits = 16
        self.a_grid = "midtread"
        self.tap: Callable[[torch.Tensor, torch.Tensor], None] | None = None
        self.rotated = False  # as HadamardLinear.rotated, for the routed experts
        # Evaluation runs the routed experts as two grouped GEMMs (transformers' default
        # kernel for this model); calibration keeps the per-expert loop of the compressions.
        self.grouped = False

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        shape = hidden.shape
        x = hidden.reshape(-1, shape[-1])
        _, weights, idx = self.gate(x)
        if self.tap is not None:
            self.tap(x, idx)
        zq = fake_quant(hadamard(x) if self.rotated else x, self.a_bits, self.a_grid)
        shared = F.silu(F.linear(zq, self.shared_gate.weight)) * F.linear(zq, self.shared_up.weight)
        shared = self.shared_down(shared)
        out = self.experts(zq, idx, weights)
        out = out + torch.sigmoid(self.shared_expert_gate(x)) * shared
        return out.reshape(shape)

    def expert_hidden(self, e: int, z: torch.Tensor) -> torch.Tensor:
        """Expert ``e``'s down-projection input ``H (silu(G z) * U z)`` (before quantization)."""
        g, u = F.linear(z, self.gate_up[e]).chunk(2, dim=-1)
        a = F.silu(g) * u
        return hadamard(a) if self.rotated else a

    def experts(self, zq: torch.Tensor, idx: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        if self.grouped:
            return self._experts_grouped(zq, idx, weights)
        out = torch.zeros(zq.shape[0], self.down.shape[1], dtype=zq.dtype, device=zq.device)
        k = idx.shape[1]
        flat = idx.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        tokens, slots = order // k, order % k
        start = 0
        for e, n in enumerate(counts):
            if n == 0:
                continue
            t, p = tokens[start : start + n], slots[start : start + n]
            start += n
            a = fake_quant(self.expert_hidden(e, zq[t]), self.a_bits, self.a_grid)
            y = F.linear(a, self.down[e]) * weights[t, p, None]
            out.index_add_(0, t, y.to(out.dtype))
        return out


def _grouped_mm(x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """``x[rows of e] @ weight[e].T`` for every expert ``e`` (``offs``: cumulative row counts)."""
    mm = getattr(F, "grouped_mm", None) or torch._grouped_mm
    return mm(x, weight.transpose(-2, -1), offs=offs)


def _experts_grouped(self, zq: torch.Tensor, idx: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    k = idx.shape[1]
    flat = idx.reshape(-1)
    order = torch.argsort(flat, stable=True)
    offs = torch.cumsum(torch.bincount(flat, minlength=self.num_experts), dim=0).to(torch.int32)
    tokens, slots = order // k, order % k
    g, u = _grouped_mm(zq[tokens], self.gate_up, offs).chunk(2, dim=-1)
    a = F.silu(g) * u
    a = fake_quant(hadamard(a) if self.rotated else a, self.a_bits, self.a_grid)
    y = _grouped_mm(a, self.down, offs) * weights[tokens, slots, None]
    out = torch.zeros(zq.shape[0], self.down.shape[1], dtype=zq.dtype, device=zq.device)
    out.index_add_(0, tokens, y.to(out.dtype))
    return out


QMoE._experts_grouped = _experts_grouped


def attn_in(layer: nn.Module) -> list[tuple[str, HadamardLinear]]:
    """The linears reading the attention input (one shared input)."""
    if hasattr(layer, "self_attn"):
        attn = layer.self_attn
        return [(f"self_attn.{n}", getattr(attn, n)) for n in ("q_proj", "k_proj", "v_proj")]
    attn = layer.linear_attn
    return [(f"linear_attn.{n}", getattr(attn, n)) for n in ("in_proj_qkv", "in_proj_z")]


def attn_out(layer: nn.Module) -> list[tuple[str, HadamardLinear]]:
    """The attention output projection."""
    if hasattr(layer, "self_attn"):
        return [("self_attn.o_proj", layer.self_attn.o_proj)]
    return [("linear_attn.out_proj", layer.linear_attn.out_proj)]


def wrap_model(model: nn.Module) -> None:
    """Swap every compressed linear for a :class:`HadamardLinear` and each MoE block for
    a :class:`QMoE` (weights not rotated yet: :func:`rotate_block_`)."""
    for layer in model.model.layers:
        attn = layer.self_attn if hasattr(layer, "self_attn") else layer.linear_attn
        names = ("q_proj", "k_proj", "v_proj", "o_proj") if hasattr(layer, "self_attn") else (
            "in_proj_qkv", "in_proj_z", "out_proj")
        for name in names:
            setattr(attn, name, HadamardLinear(getattr(attn, name)))
        layer.mlp = QMoE(layer.mlp)


@torch.no_grad()
def rotate_block_(layer: nn.Module) -> None:
    """Fold ``H`` into the input side of every compressed weight of ``layer`` (exact:
    the model's function is unchanged)."""
    for _, linear in attn_in(layer) + attn_out(layer):
        _rotate_input_(linear.weight.data)
    moe = layer.mlp
    for linear in (moe.shared_gate, moe.shared_up, moe.shared_down) if moe.has_shared else ():
        _rotate_input_(linear.weight.data)
    for e in range(moe.num_experts):
        _rotate_input_(moe.gate_up.data[e])
        _rotate_input_(moe.down.data[e])
    mark_rotated(layer)


def mark_rotated(layer: nn.Module) -> None:
    """Declare ``layer``'s compressed weights to be in the rotated basis ``W H``."""
    for module in layer.modules():
        if isinstance(module, (HadamardLinear, QMoE)):
            module.rotated = True


def set_activation_bits(model: nn.Module, bits: int, grid: str) -> None:
    """Activation quantization at every compressed input (16 = off)."""
    for module in model.modules():
        if isinstance(module, (HadamardLinear, QMoE)):
            module.a_bits, module.a_grid = int(bits), grid


@dataclass
class Target:
    """One compressed weight matrix ``(out, in)`` in the rotated basis."""

    name: str
    view: Callable[[], torch.Tensor]

    def get(self) -> torch.Tensor:
        return self.view()

    def set(self, weight: torch.Tensor) -> None:
        view = self.view()
        view.copy_(weight.to(device=view.device, dtype=view.dtype))


def block_targets(index: int, layer: nn.Module) -> dict[str, list[Target]]:
    """The four layer groups of a block (docs/moe-derivation.md, Sec. 4)."""
    prefix = f"model.layers.{index}"

    def lin(name: str, module: HadamardLinear) -> Target:
        return Target(f"{prefix}.{name}", lambda: module.weight.data)

    moe = layer.mlp
    inter = moe.inter

    def expert(e: int, which: str) -> Target:
        name = f"{prefix}.mlp.experts.{e}.{which}"
        if which == "gate_proj":
            return Target(name, lambda: moe.gate_up.data[e, :inter])
        if which == "up_proj":
            return Target(name, lambda: moe.gate_up.data[e, inter:])
        return Target(name, lambda: moe.down.data[e])

    shared = getattr(moe, "shared_name", "mlp.shared_expert")
    moe_in, moe_out = [], []
    if moe.has_shared:
        moe_in = [lin(f"{shared}.gate_proj", moe.shared_gate), lin(f"{shared}.up_proj", moe.shared_up)]
        moe_out = [lin(f"{shared}.down_proj", moe.shared_down)]
    for e in range(moe.num_experts):
        moe_in += [expert(e, "gate_proj"), expert(e, "up_proj")]
        moe_out.append(expert(e, "down_proj"))
    return {
        "attn_in": [lin(n, m) for n, m in attn_in(layer)],
        "attn_out": [lin(n, m) for n, m in attn_out(layer)],
        "moe_in": moe_in,
        "moe_out": moe_out,
    }


def load_moe(model_name: str, manifest_path: str | Path = "modelzoo/manifest.yaml") -> nn.Module:
    """The text model of Qwen4-35B-A3B in BF16 on the host (vision tower and MTP head
    are not loaded)."""
    from transformers import AutoConfig, Qwen4MoeForCausalLM

    source = resolve_model_source(model_name, manifest_path)
    config = AutoConfig.from_pretrained(source)
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    model = Qwen4MoeForCausalLM.from_pretrained(
        source, config=text, dtype=DTYPE, low_cpu_mem_usage=True, device_map="cpu"
    )
    model.eval()
    model.config.use_cache = False
    return model


def _ngram(layer: nn.Module) -> nn.Module | None:
    ple = getattr(layer, "ple", None)
    return None if ple is None else ple.ple_embedding


def move_block(layer: nn.Module, device: torch.device | str) -> None:
    """Move a decoder block, except PLE's 41 GB n-gram table, which stays on the host
    (its lookup runs there; transformers moves the result to the ids' device)."""
    holder = _ngram(layer)
    if holder is None:
        layer.to(device)
        return
    table = holder.ngram_embedding
    holder.ngram_embedding = None
    try:
        layer.to(device)
    finally:
        holder.ngram_embedding = table


class on_device:
    """Run a host-parked block on ``device`` without copying it back: the host tensors
    are kept and restored on exit, so an unchanged block costs one host-to-device copy.
    An unrotated block is rotated on the device copy (``rotate``), so the block computes
    exactly what it will compute once :func:`rotate_block_` has run on it for good."""

    def __init__(self, layer: nn.Module, device: torch.device | str, rotate: bool = True) -> None:
        self.layer, self.device, self.rotate = layer, device, rotate

    def __enter__(self) -> nn.Module:
        holder = _ngram(self.layer)
        skip = {id(p) for p in holder.parameters()} if holder is not None else set()
        self.saved = []
        for module in self.layer.modules():
            for name, tensor in list(module._parameters.items()) + list(module._buffers.items()):
                if tensor is None or id(tensor) in skip:
                    continue
                self.saved.append((tensor, tensor.data))
                tensor.data = tensor.data.to(self.device, non_blocking=True)
        wrapped = [m for m in self.layer.modules() if isinstance(m, (HadamardLinear, QMoE))]
        self.unrotated = [m for m in wrapped if not m.rotated]
        if self.rotate and self.unrotated:
            rotate_block_(self.layer)
        return self.layer

    def __exit__(self, *exc) -> None:
        for tensor, host in self.saved:
            tensor.data = host
        self.saved = []
        if self.rotate:
            for module in self.unrotated:  # the host copy is still unrotated
                module.rotated = False


def _final(model: nn.Module) -> nn.Module:
    """The module between the last block and the head: Qwen4's hyper-connection mixer,
    otherwise the final RMSNorm (qdrift.moe.standard's models)."""
    inner = model.model
    return inner.hyper_connection_mixer if hasattr(inner, "hyper_connection_mixer") else inner.norm


def _globals(model: nn.Module) -> list[nn.Module]:
    inner = model.model
    return [inner.embed_tokens, inner.rotary_emb, _final(model), model.lm_head]


def offload_moe(model: nn.Module, device: str) -> None:
    """Blocks on the host, embedding / rotary / final mixer / head on ``device``
    (the ``--offload`` layout of qdrift.models.backbone)."""
    for layer in model.model.layers:
        move_block(layer, "cpu")
    for module in _globals(model):
        module.to(device)
    model._qdrift_offload_device = device


def head_logits(model: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    """Logits from the last block's state (Qwen4: its hyper-connection state)."""
    return model.lm_head(_final(model)(hidden))


def _move(value: object, device: torch.device | str) -> object:
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, (tuple, list)):
        return type(value)(_move(item, device) for item in value)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def place_on_devices(model: nn.Module, devices: list[str]) -> None:
    """Spread the blocks over ``devices`` in contiguous runs of about equal size (the
    n-gram table stays on the host); embedding and head on ``devices[0]``."""
    layers = list(model.model.layers)

    def size(layer: nn.Module) -> int:
        holder = _ngram(layer)
        skip = {id(p) for p in holder.parameters()} if holder is not None else set()
        return sum(p.numel() for p in layer.parameters() if id(p) not in skip)

    sizes = [size(layer) for layer in layers]
    # devices[0] also holds the embedding, the head and the 248k-vocabulary logits.
    shares = [0.5] + [1.0] * (len(devices) - 1)
    bounds = [sum(shares[: i + 1]) / sum(shares) for i in range(len(shares))]
    total, acc = sum(sizes), 0
    for layer, n in zip(layers, sizes, strict=True):
        where = (acc + n / 2) / total
        device = devices[next(i for i, bound in enumerate(bounds) if where <= bound or i == len(bounds) - 1)]
        acc += n
        move_block(layer, device)

        def pre(module, args, kwargs, device=device):
            return _move(args, device), _move(kwargs, device)

        layer.register_forward_pre_hook(pre, with_kwargs=True)
    layers[-1].register_forward_hook(lambda module, args, output: _move(output, devices[0]))
    for module in _globals(model):
        module.to(devices[0])
