# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Block-sequential OBR / QDrift compression of the MoE models (docs/moe-derivation.md).

Per decoder block, with the block on the GPU and every other block on the host:

1. full-precision pass (QDrift only): the block's full-precision inputs at the
   attention input, the attention output projection and the MoE input;
2. four layer groups, each on the compressed path (OBR's sequential protocol, the
   block replayed with the weights compressed so far, stopped at the capture point):
   attention-in, attention-out, MoE-in (shared + routed gate/up), MoE-out (downs);
   ``auto`` sets one alpha per group before it is compressed;
3. the compressed path (and ``auto``'s held-out set) advances through the block.

Routed expert ``e`` is calibrated on the tokens the compressed path routes to it,
Ŝ_e; its full-precision input on those tokens is the full-precision MoE input (gate/up)
and the full-precision expert's hidden state on it (down).  The per-layer solve is the
dense pipeline's ``_process_full_layer`` (mask, OBR's two-stage compensation, GPTQ).

Under QDrift, routed experts are solved with alpha = 0 (OBR's objective on Ŝ_e): an
expert's drift map is a regression on its own tokens, about as many as its input
width, and removes no drift on held-out tokens (docs/moe-derivation.md, Sec. 8).
Attention and the shared expert, which read every token, keep the drift term and
``auto``'s alpha.  ``QDRIFT_MOE_EXPERTS=own`` restores the per-expert drift map (ablation).
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from qdrift.compress.pipeline import (
    AUTO_HELDOUT,
    _batch_chunks,
    _damped,
    _process_full_layer,
)
from qdrift.compress.recipe import CompressionRecipe
from qdrift.compress.runs import run_metadata
from qdrift.data.dataloader import get_c4_train, get_wikitext2_heldout, make_calibration_chunks
from qdrift.data.tokenizer import load_tokenizer
from qdrift.moe.qwen4 import (
    Target,
    attn_in,
    attn_out,
    block_targets,
    hadamard,
    head_logits,
    move_block,
    offload_moe,
    on_device,
    rotate_block_,

)
from qdrift.moe.arch import load_moe, wrap_model
from qdrift.obr.calibrate import capture_calibration_start
from qdrift.obr.drift import correction, drift_moments
from qdrift.quant.quantize import qrange

__all__ = ["compress_moe"]

GROUPS = ("attn_in", "attn_out", "moe_in", "moe_out")
KL_CHUNK = 256  # held-out positions per KL piece in ``auto``'s step (rows over 512 only)


class _Stop(Exception):
    """Abort a block forward once its capture point has been reached."""


def _store(rows: list[torch.Tensor], value: torch.Tensor) -> None:
    rows.append(value.detach().reshape(-1, value.shape[-1]).to("cpu"))


@torch.no_grad()
def _run(layer, hidden, kwargs, device, stop_at=None, taps=()):
    """``layer`` on every chunk.  ``taps``: (module, callback) pairs set during the run.
    With ``stop_at`` (a module whose tap raises), returns no outputs."""
    for module, callback in taps:
        module.tap = callback
    outputs = []
    try:
        for state, extra in zip(hidden, kwargs, strict=True):
            try:
                value = layer(state.to(device), **extra)
            except _Stop:
                continue
            value = value[0] if isinstance(value, (tuple, list)) else value
            outputs.append(value.to("cpu"))
    finally:
        for module, _ in taps:
            module.tap = None
    return None if stop_at is not None else outputs


def _capture_linear(layer, module, hidden, kwargs, device, stop=True):
    rows: list[torch.Tensor] = []

    def tap(z):
        _store(rows, z)
        if stop:
            raise _Stop

    _run(layer, hidden, kwargs, device, stop_at=module if stop else None, taps=[(module, tap)])
    return torch.cat(rows)


def _capture_moe(layer, hidden, kwargs, device):
    xs, ids = [], []

    def tap(x, idx):
        _store(xs, x)
        ids.append(idx.detach().to("cpu"))
        raise _Stop

    _run(layer, hidden, kwargs, device, stop_at=layer.mlp, taps=[(layer.mlp, tap)])
    return torch.cat(xs), torch.cat(ids)


def _fp_pass(layer, hidden, kwargs, device):
    """The block's full-precision inputs at its three capture points, and its outputs."""
    a_in, a_out, xs = [], [], []
    (_, first), (_, out) = attn_in(layer)[0], attn_out(layer)[0]
    taps = [
        (first, lambda z: _store(a_in, z)),
        (out, lambda z: _store(a_out, z)),
        (layer.mlp, lambda x, idx: _store(xs, x)),
    ]
    outputs = _run(layer, hidden, kwargs, device, taps=taps)
    return {"attn_in": torch.cat(a_in), "attn_out": torch.cat(a_out), "moe": torch.cat(xs)}, outputs


class _Heldout:
    """``auto``'s held-out set: hidden states before the current block (compressed
    prefix) and the full-precision model's log-probabilities."""

    def __init__(self, model, chunks, device):
        start = capture_calibration_start(model, [], chunks, device)
        self.hidden = [h.to("cpu") for h in start.hidden]
        self.kwargs = list(start.kwargs)
        self.model, self.device = model, device
        self.reference = self.reference_logprobs()

    @torch.no_grad()
    def through(self, first: int, reference: bool = False) -> list[torch.Tensor]:
        """Held-out states through blocks ``first`` on.  Block ``first`` is the one being
        compressed, already on the device, except for the reference pass (``first = 0``
        before any block is touched), which shuttles every block like a later one."""
        layers = list(self.model.model.layers)
        states = [h.to(self.device) for h in self.hidden]
        for index in range(first, len(layers)):
            layer = layers[index]
            # Block ``first`` is already on the device; later blocks are unchanged, so
            # they are copied in and dropped, never copied back.
            resident = index == first and not reference
            with contextlib.nullcontext() if resident else on_device(layer, self.device):
                for i, (state, extra) in enumerate(zip(states, self.kwargs, strict=True)):
                    value = layer(state, **extra)
                    states[i] = value[0] if isinstance(value, (tuple, list)) else value
        return states

    @torch.no_grad()
    def reference_logprobs(self) -> list[torch.Tensor]:
        """The rotated full-precision model's per-sequence log-probabilities (host, fp16)."""
        out = []
        for state in self.through(0, reference=True):
            for row in range(state.shape[0]):
                logits = head_logits(self.model, state[row : row + 1]).float()[0]
                out.append(torch.log_softmax(logits, dim=-1).to("cpu", torch.float16))
                del logits
        return out

    @torch.no_grad()
    def newton(self, block: int, targets: list[Target], deltas: list[torch.Tensor]) -> dict[str, float]:
        """One Gauss-Newton step of the held-out KL along the joint direction ``deltas``
        (docs/auto-derivation.md, Eq. 4), clipped to [0, 1]."""
        dense = [t.get().clone() for t in targets]
        bases = self.through(block)
        for t, w, d in zip(targets, dense, deltas, strict=True):
            t.set(w.float() + d.to(w.device))
        moves = self.through(block)
        for t, w in zip(targets, dense, strict=True):
            t.set(w)
        grad = curv = kl0 = 0.0
        count = seq = 0
        for base, moved in zip(bases, moves, strict=True):
            for r in range(base.shape[0]):
                ref_row = self.reference[seq]
                # Rows over 512 positions go in pieces of KL_CHUNK (seqlen <= 512: one
                # piece): the sums decompose, and a 248k-vocabulary row of 1024
                # positions in float32 needs ~6 GB of temporaries.
                piece = base.shape[1] if base.shape[1] <= 512 else KL_CHUNK
                for s0 in range(0, base.shape[1], piece):
                    s1 = min(s0 + piece, base.shape[1])
                    z0 = head_logits(self.model, base[r : r + 1, s0:s1]).float()[0]
                    dz = head_logits(self.model, moved[r : r + 1, s0:s1]).float()[0] - z0
                    logp0 = torch.log_softmax(z0, dim=-1)
                    p0 = logp0.exp()
                    ref = ref_row[s0:s1].to(device=self.device, dtype=torch.float32)
                    pref = ref.exp()
                    mean = (p0 * dz).sum(dim=-1, keepdim=True)
                    grad += float(((pref - p0) * dz).sum(dtype=torch.float64))
                    curv += float((p0 * (dz - mean).square()).sum(dtype=torch.float64))
                    kl0 += float((pref * (ref - logp0)).sum(dtype=torch.float64))
                    count += int(z0.shape[0])
                    del z0, dz, logp0, p0, ref, pref, mean
                seq += 1
        raw = grad / curv if curv > 0.0 else 0.0
        return {
            "alpha": min(max(raw, 0.0), 1.0),
            "alpha_raw": raw,
            "grad": grad / count,
            "curv": curv / count,
            "kl0": kl0 / count,
        }

    @torch.no_grad()
    def advance(self, layer) -> None:
        self.hidden = _run(layer, self.hidden, self.kwargs, self.device)


def _empty_inputs(width: int) -> torch.Tensor:
    """Inputs ``I`` for an expert no calibration token reaches: H = I / d, D = 0."""
    return torch.eye(width, dtype=torch.float32)


def _down_inputs(z, gate_up):
    g, u = F.linear(z, gate_up).chunk(2, dim=-1)
    return hadamard(F.silu(g) * u)


@torch.no_grad()
def compress_moe(
    recipe: CompressionRecipe,
    manifest_path: str = "modelzoo/manifest.yaml",
    device: str = "cuda:0",
    output_dir: str = "checkpoints",
    name: str | None = None,
) -> Path:
    """Compress an MoE model (always offloaded) and write checkpoint + sidecar."""
    begin_load = time.time()
    recipe.validate()
    comp = recipe.compensation
    if recipe.prune.structure in ("2:4", "4:8") and 0.0 < recipe.pairwise_fraction < 1.0:
        raise ValueError("the MoE path supports pairwise fraction 0 or 1 only")
    dual = comp.method == "drift"
    auto = dual and comp.mix_rule == "auto"
    experts = os.environ.get("QDRIFT_MOE_EXPERTS", "obr")
    if experts not in ("obr", "own"):
        raise ValueError(f"QDRIFT_MOE_EXPERTS={experts}: expected obr or own")
    # Routed experts carry the drift term only in the ``own`` ablation.
    routed_drift = dual and experts == "own"
    torch.manual_seed(recipe.rotation.seed)
    torch.cuda.manual_seed_all(recipe.rotation.seed)
    torch.cuda.set_device(device)

    model = load_moe(recipe.model, manifest_path)
    wrap_model(model)
    offload_moe(model, device)
    tokenizer = load_tokenizer(recipe.model, manifest_path)
    chunks = make_calibration_chunks(
        tokenizer, nsamples=recipe.nsamples, seqlen=recipe.seqlen,
        dataset=recipe.calib_data, seed=recipe.rotation.seed,
    )
    chunks = _batch_chunks(chunks, recipe.batch_size)
    start = capture_calibration_start(model, [], chunks, device)
    kwargs = list(start.kwargs)
    hidden_c = [h.to("cpu") for h in start.hidden]
    hidden_f = list(hidden_c) if dual else None
    del start

    heldout = None
    heldout_record = None
    if auto:
        c4, c4_record = get_c4_train(AUTO_HELDOUT, recipe.seqlen, tokenizer, seed=recipe.rotation.seed)
        wt = get_wikitext2_heldout(AUTO_HELDOUT, recipe.seqlen, tokenizer, recipe.rotation.seed, recipe.nsamples)
        # Unrotated blocks compute the exact BF16 model; each block rotates on arrival.
        heldout = _Heldout(model, _batch_chunks(c4 + wt, recipe.batch_size), device)
        heldout_record = {"c4": c4_record, "wikitext2_train": AUTO_HELDOUT}

    qparams = qrange(recipe.weight.bits, recipe.weight.grid)
    tensors: dict[str, torch.Tensor] = {}
    layer_meta: dict[str, dict[str, object]] = {}
    moe_meta: dict[str, object] = {"alpha": {}, "routing_agreement": [], "expert_tokens": []}
    if dual:
        moe_meta["experts"] = experts
    begin = time.time()
    layers = list(model.model.layers)

    def solve(targets, fp_inputs, c_inputs, alpha, info):
        """Compress ``targets`` sharing one input pair; ``alpha`` = QDrift's weight."""
        if dual:
            local = replace(recipe, compensation=replace(comp, mix_rule="grid", mix_asym=alpha, mix_table=()))
        else:
            local = recipe
        for target in targets:
            fp_in, c_in = (fp_inputs, c_inputs) if dual else (c_inputs, None)
            result = _process_full_layer(
                local, qparams, target.name, target.get(), fp_in, c_in, device, True
            )
            target.set(result.new_weight)
            tensors.update({f"{target.name}.{k}": v for k, v in result.tensors.items()})
            meta = dict(result.meta)
            if info is not None:
                meta["mix"] = info
            layer_meta[target.name] = meta

    def deltas_for(pairs):
        """``auto``'s dense corrections ``-W D H^-1`` for (targets, fp, compressed)."""
        out = []
        for targets, fp_in, c_in in pairs:
            hessian, drift = drift_moments(fp_in, c_in, device)
            system = _damped(hessian, comp.damping)
            for target in targets:
                out.append(correction(target.get().to(device, torch.float32), drift, system))
            del hessian, drift, system
        return out

    def group_alpha(block, key, pairs):
        if not auto:
            return (comp.mix_asym if dual else 0.0), None
        targets = [t for ts, _, _ in pairs for t in ts]
        info = heldout.newton(block, targets, deltas_for(pairs))
        moe_meta["alpha"][f"{block}.{key}"] = info
        print(f"mix-auto block {block} {key} alpha={info['alpha']:.4f} raw={info['alpha_raw']:.4f} "
              f"kl0={info['kl0']:.5f}", flush=True)
        return info["alpha"], info

    # Smoke tests only: compress the first N blocks, keep the rest full precision.
    max_blocks = int(os.environ.get("QDRIFT_MOE_MAX_BLOCKS", "0"))
    for b, layer in enumerate(layers):
        if max_blocks and b >= max_blocks:
            break
        move_block(layer, device)
        rotate_block_(layer)
        groups = block_targets(b, layer)
        fp = None
        if dual:
            fp, hidden_f = _fp_pass(layer, hidden_f, kwargs, device)

        # attention-in and attention-out: every token, one input per group
        for key, module in (("attn_in", attn_in(layer)[0][1]), ("attn_out", attn_out(layer)[0][1])):
            c_in = _capture_linear(layer, module, hidden_c, kwargs, device)
            f_in = fp[key] if dual else None
            alpha, info = group_alpha(b, key, [(groups[key], f_in, c_in)])
            solve(groups[key], f_in, c_in, alpha, info)
            del c_in, f_in

        # MoE: inputs on the compressed path and its routing
        moe = layer.mlp
        x_c, idx = _capture_moe(layer, hidden_c, kwargs, device)
        z_c = hadamard(x_c.to(device))
        z_f = hadamard(fp["moe"].to(device)) if dual else None
        if dual and moe.num_experts:
            fp_idx = torch.topk(F.linear(fp["moe"].to(device), moe.gate.weight).float(), idx.shape[1], dim=-1).indices
            agree = (fp_idx.unsqueeze(-1) == idx.to(device).unsqueeze(-2)).any(-1).float().mean()
            moe_meta["routing_agreement"].append(float(agree))
            del fp_idx
        members = [(idx == e).any(dim=-1).nonzero().squeeze(-1) for e in range(moe.num_experts)]
        counts = [int(m.numel()) for m in members]
        moe_meta["expert_tokens"].append(counts)

        def rows(z, e):
            if counts[e] == 0:
                return _empty_inputs(z.shape[1]).to(device)
            return z[members[e].to(device)]

        # ``ns`` = 1 with a shared expert (pairs[0]), 0 without (OLMoE).
        ns = 1 if moe.has_shared else 0
        shared_in, routed_in = groups["moe_in"][: 2 * ns], groups["moe_in"][2 * ns :]
        pairs = [(shared_in, z_f, z_c)] if ns else []
        pairs += [
            (routed_in[2 * e : 2 * e + 2], rows(z_f, e) if dual else None, rows(z_c, e))
            for e in range(moe.num_experts)
        ]
        gate_up_fp = moe.gate_up.data.clone() if moe.num_experts else None
        shared_fp = (moe.shared_gate.weight.data.clone(), moe.shared_up.weight.data.clone()) if ns else None

        def moe_group(key, pairs):
            """``auto``'s direction and alpha cover the linears that carry the drift term:
            the shared expert, and the routed experts in the ``own`` ablation only."""
            drifting = pairs if routed_drift else pairs[:ns]
            alpha, info = group_alpha(b, key, drifting) if drifting else (0.0, None)
            for i, (targets, f_in, c_in) in enumerate(pairs):
                solve(targets, f_in, c_in, alpha if i < ns or routed_drift else 0.0, info)

        moe_group("moe_in", pairs)
        del pairs

        # MoE-out: down inputs from the compressed / full-precision gate and up
        def shared_hidden(z, g, u):
            return hadamard(F.silu(F.linear(z, g)) * F.linear(z, u))

        d_c = d_f = None
        pairs = []
        if ns:
            d_c = shared_hidden(z_c, moe.shared_gate.weight, moe.shared_up.weight)
            d_f = shared_hidden(z_f, *shared_fp) if dual else None
            pairs.append((groups["moe_out"][:1], d_f, d_c))
        for e in range(moe.num_experts):
            if counts[e] == 0:
                empty = _empty_inputs(moe.inter).to(device)
                pairs.append((groups["moe_out"][ns + e : ns + e + 1], empty if dual else None, empty))
                continue
            zc_e = z_c[members[e].to(device)]
            c_e = _down_inputs(zc_e, moe.gate_up.data[e])
            f_e = _down_inputs(z_f[members[e].to(device)], gate_up_fp[e].to(device)) if dual else None
            pairs.append((groups["moe_out"][ns + e : ns + e + 1], f_e, c_e))
        moe_group("moe_out", pairs)
        del pairs, z_c, z_f, d_c, d_f, gate_up_fp, shared_fp, x_c, idx, fp

        hidden_c = _run(layer, hidden_c, kwargs, device)
        if heldout is not None:
            heldout.advance(layer)
        # The block is done: its codes are in ``tensors`` and nothing reads it again,
        # so it is dropped instead of parked (host memory falls as the run proceeds).
        move_block(layer, "meta")
        torch.cuda.empty_cache()
        spread = (f"tokens/expert min={min(counts)} median={sorted(counts)[len(counts) // 2]} "
                  f"max={max(counts)}" if counts else "dense MLP")
        print(f"block {b + 1}/{len(layers)} done, {spread} elapsed={time.time() - begin:.0f}s", flush=True)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_id = name or recipe.checkpoint_id()
    tensor_path = out_dir / f"{checkpoint_id}.safetensors"
    save_file(tensors, str(tensor_path))
    config = recipe.base_config()
    full = recipe.weight.method == "gptq" or recipe.weight.granularity.kind == "group"
    code_encoding = "signed_int4_packed" if recipe.weight.bits == 4 else f"signed_int{recipe.weight.bits}"
    config["layout"] = {
        "pack_axis": "in_features",
        "bit_order": "lsb_first",
        "code_encoding": next(iter(layer_meta.values())).get("code_encoding", code_encoding),
        "code_bits": recipe.weight.bits,
        "scale_dtype": "float16",
        "value_layout": "full" if full else "compacted",
        "scale_layout": "original" if full else "retained",
    }
    config["layers"] = layer_meta
    config["moe"] = moe_meta
    config["compress_s"] = time.time() - begin_load
    if heldout_record is not None:
        config["heldout"] = heldout_record
    if name is not None:
        config["run"] = run_metadata(recipe, layer_meta)
    tensor_path.with_suffix(".json").write_text(json.dumps(config) + "\n", encoding="utf-8")
    print(f"saved {tensor_path}", flush=True)
    return tensor_path
