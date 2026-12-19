# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Does QDrift's drift correction generalize per routed expert? (Qwen4-35B-A3B)

QDrift's target for a linear ``W`` is ``W (I - alpha M)`` with the drift map
``M = D H^-1`` (``D = E[(z_hat - z) z_hat^T]``, ``H = E[z_hat z_hat^T]`` damped), i.e. the
regression of the input drift on the compressed input.  A routed expert estimates it
on its own tokens, about as many as its input width (2048).  This minitest splits the
calibration sequences into two folds, estimates ``M`` on fold A and measures on fold
B the drift term of the objective,

    rho(alpha) = sum_B ||W (z_hat - z) - alpha W M z_hat||^2 / sum_B ||W (z_hat - z)||^2,

(``< 1``: the correction removes held-out drift; ``> 1``: it adds error), for

* ``own``    : M from the expert's own fold-A tokens (QDrift's MoE adaptation),
* ``pooled`` : M from every fold-A token of the block (all experts read one input),

for each routed expert's gate/up, its down projection (``own`` only: its input is
the expert's own hidden state), the shared expert and the attention input.  The
compressed path is a finished checkpoint replayed block by block next to the
full-precision model (both from the same calibration tokens).

    python minitests/moe_drift_estimation.py --checkpoint checkpoints/v2/<run>.safetensors
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # the manifest stores model paths relative to the repository root

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors import safe_open  # noqa: E402

from qdrift.compress.pipeline import _batch_chunks, _damped  # noqa: E402
from qdrift.data.dataloader import make_calibration_chunks  # noqa: E402
from qdrift.data.tokenizer import load_tokenizer  # noqa: E402
from qdrift.moe.evaluate import dequantized_weight  # noqa: E402
from qdrift.moe.qwen4 import (  # noqa: E402
    HadamardLinear,
    QMoE,
    attn_in,
    block_targets,
    hadamard,
    load_moe,
    offload_moe,
    on_device,
    wrap_model,
)
from qdrift.obr.calibrate import capture_calibration_start  # noqa: E402
from qdrift.obr.drift import _solve_right  # noqa: E402

ALPHAS = (0.25, 0.5, 1.0)
KAPPAS = (512, 2048, 8192)
MODEL = "qwen4-35b-a3b"


class Moments:
    """Fold sums ``S_zz = sum z_hat z_hat^T``, ``S_ez = sum (z_hat - z) z_hat^T``,
    ``S_ee = sum (z_hat - z)(z_hat - z)^T`` and the token count."""

    def __init__(self, zf: torch.Tensor, zc: torch.Tensor) -> None:
        e = zc - zf
        self.zz = zc.t() @ zc
        self.ez = e.t() @ zc
        self.ee = e.t() @ e
        self.n = int(zc.shape[0])

    def drift_map(self, damping: float) -> torch.Tensor:
        n = max(self.n, 1)
        return _solve_right(_damped(self.zz / n, damping), self.ez / n)


def ratios(weight: torch.Tensor, m: torch.Tensor, held: Moments) -> dict[str, float]:
    """``rho(alpha)`` on the held-out moments, and the held-out-optimal alpha."""
    wm = weight @ m
    base = float((weight @ held.ee * weight).sum())
    if base <= 0.0:  # no drift at all (block 0's attention input is the embedding)
        return {f"a{a}": 1.0 for a in ALPHAS} | {"best_alpha": 0.0, "best": 1.0}
    cross = float((weight @ held.ez * wm).sum())  # tr(W S_ez M^T W^T)
    quad = float((wm @ held.zz * wm).sum())  # tr(W M S_zz M^T W^T)
    out = {f"a{a}": (base - 2 * a * cross + a * a * quad) / base for a in ALPHAS}
    best = min(max(cross / quad, 0.0), 1.0) if quad > 0 else 0.0
    out["best_alpha"] = best
    out["best"] = (base - 2 * best * cross + best * best * quad) / base
    return out


def _store(rows, value):
    rows.append(value.detach().reshape(-1, value.shape[-1]).to("cpu"))


@torch.no_grad()
def run_block(layer, hidden, kwargs, device, compressed=None, a_bits=16):
    """``layer`` on every chunk with taps at the attention input and the MoE; with
    ``compressed`` (name -> weight), the device copy carries those weights."""
    xs, ids, ain = [], [], []
    with on_device(layer, device):
        if compressed is not None:
            for targets in compressed["targets"].values():
                for t in targets:
                    t.set(compressed["weights"][t.name])
        wrapped = [m for m in layer.modules() if isinstance(m, (HadamardLinear, QMoE))]
        for m in wrapped:
            m.a_bits = a_bits
        first = attn_in(layer)[0][1]
        first.tap = lambda z: _store(ain, z)
        layer.mlp.tap = lambda x, idx: (_store(xs, x), ids.append(idx.detach().to("cpu")))
        outputs = []
        try:
            for state, extra in zip(hidden, kwargs, strict=True):
                value = layer(state.to(device), **extra)
                value = value[0] if isinstance(value, (tuple, list)) else value
                outputs.append(value.to("cpu"))
        finally:
            first.tap = None
            layer.mlp.tap = None
            for m in wrapped:
                m.a_bits = 16
        gate_up = layer.mlp.gate_up.data.clone() if compressed is not None else None
    return outputs, torch.cat(ain), torch.cat(xs), torch.cat(ids), gate_up


def block_weights(handle, config, b, layer, device):
    names = [t.name for ts in block_targets(b, layer).values() for t in ts]
    keys = [k for k in handle.keys() if k.startswith(f"model.layers.{b}.")]
    tensors = {k: handle.get_tensor(k) for k in keys}
    return {n: dequantized_weight(config, tensors, n, device).cpu() for n in names}


@torch.no_grad()
def analyse(b, layer_fp_weights, zf_all, zc_all, idx, seq_of, gate_up_c, damping, device, inter):
    """All fold-A / fold-B ratios of block ``b``."""
    fold = (seq_of % 2).to(device)
    out = {"block": b}

    def moments(zf, zc, rows):
        return Moments(zf[rows].to(device, torch.float32), zc[rows].to(device, torch.float32))

    a_rows = (fold == 0).nonzero().squeeze(-1)
    b_rows = (fold == 1).nonzero().squeeze(-1)

    # attention input: every token (dense-model analogue)
    af, ac = layer_fp_weights["attn"]
    a_zf, a_zc = af, ac
    mA, mB = moments(a_zf, a_zc, a_rows.cpu()), moments(a_zf, a_zc, b_rows.cpu())
    w = layer_fp_weights["attn_w"].to(device, torch.float32)
    out["attn_in"] = ratios(w, mA.drift_map(damping), mB)
    del mA, mB, w

    # MoE input: pooled map from every fold-A token; shared expert uses it
    pA = moments(zf_all, zc_all, a_rows.cpu())
    pooled = pA.drift_map(damping)
    pool_h = pA.zz / max(pA.n, 1)  # per-token moment of every fold-A token
    del pA
    pB = moments(zf_all, zc_all, b_rows.cpu())
    ws = layer_fp_weights["shared_gate_up"].to(device, torch.float32)
    out["shared_gate_up"] = ratios(ws, pooled, pB)
    del pB, ws

    gu_fp = layer_fp_weights["gate_up"]
    dn_fp = layer_fp_weights["down"]
    rows = []
    member = idx.to(device)
    for e in range(gu_fp.shape[0]):
        hit = (member == e).any(-1)
        ra = (hit & (fold == 0)).nonzero().squeeze(-1).cpu()
        rb = (hit & (fold == 1)).nonzero().squeeze(-1).cpu()
        rec = {"expert": e, "n_a": int(ra.numel()), "n_b": int(rb.numel())}
        if ra.numel() < 2 or rb.numel() < 2:
            rows.append(rec)
            continue
        w = gu_fp[e].to(device, torch.float32)
        zfa, zca = zf_all[ra].to(device, torch.float32), zc_all[ra].to(device, torch.float32)
        zfb, zcb = zf_all[rb].to(device, torch.float32), zc_all[rb].to(device, torch.float32)
        A, B = Moments(zfa, zca), Moments(zfb, zcb)
        own = A.drift_map(damping)
        rec["gate_up_own"] = ratios(w, own, B)
        rec["gate_up_own_insample"] = ratios(w, own, A)
        rec["gate_up_pooled"] = ratios(w, pooled, B)
        # partial pooling: the expert's regression with a prior worth kappa tokens at
        # the pooled map, M_e = (S_ez + k M H)(S_zz + k H)^-1 (H = pooled per-token moment)
        for kappa in KAPPAS:
            num = A.ez + kappa * (pooled @ pool_h)
            den = _damped(A.zz + kappa * pool_h, damping)
            rec[f"gate_up_partial{kappa}"] = ratios(w, _solve_right(den, num), B)
        # down: hidden states of the full-precision and the compressed expert
        gc = gate_up_c[e].to(device, torch.float32)

        def hid(z, gu):
            g, u = F.linear(z, gu).chunk(2, dim=-1)
            return hadamard(F.silu(g) * u)

        HA = Moments(hid(zfa, w), hid(zca, gc))
        HB = Moments(hid(zfb, w), hid(zcb, gc))
        wd = dn_fp[e].to(device, torch.float32)
        own_d = HA.drift_map(damping)
        rec["down_own"] = ratios(wd, own_d, HB)
        rec["down_own_insample"] = ratios(wd, own_d, HA)
        rows.append(rec)
        del w, zfa, zca, zfb, zcb, A, B, own, gc, HA, HB, wd, own_d
    out["experts"] = rows
    return out


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="compressed checkpoint (.safetensors) giving the compressed path")
    parser.add_argument("--nsamples", type=int, default=512, help="calibration sequences (two folds)")
    parser.add_argument("--seqlen", type=int, default=512)
    parser.add_argument("--calib-data", default="wt2-alpaca")
    parser.add_argument("--blocks", default="0,3,6,9,12,15,18,21,24,27,30,33,36,39")
    parser.add_argument("--damping", type=float, default=0.01)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tag", default="obr-s70")
    args = parser.parse_args()
    device = args.device
    torch.cuda.set_device(device)
    wanted = {int(b) for b in args.blocks.split(",")}
    checkpoint = Path(args.checkpoint)
    config = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    a_bits = int(config["activation"]["bits"]) if "activation" in config else 16

    model = load_moe(MODEL)
    wrap_model(model)
    offload_moe(model, device)
    tokenizer = load_tokenizer(MODEL)
    chunks = make_calibration_chunks(tokenizer, nsamples=args.nsamples, seqlen=args.seqlen, dataset=args.calib_data, seed=42)
    chunks = _batch_chunks(chunks, 16)
    start = capture_calibration_start(model, [], chunks, device)
    kwargs = list(start.kwargs)
    hidden_f = [h.to("cpu") for h in start.hidden]
    hidden_c = list(hidden_f)
    del start
    total = sum(int(c.numel()) for c in chunks)
    seq_of = torch.arange(total) // args.seqlen

    out_dir = ROOT / "results" / "minitests"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"moe_drift_estimation__{MODEL}__c{args.nsamples}x{args.seqlen}__blocks__{args.tag}.json"
    record = {"checkpoint": checkpoint.name, "nsamples": args.nsamples, "seqlen": args.seqlen,
              "calib_data": args.calib_data, "damping": args.damping, "alphas": ALPHAS, "blocks": []}
    begin = time.time()
    with safe_open(str(checkpoint), framework="pt") as handle:
        for b, layer in enumerate(model.model.layers):
            compressed = {"targets": block_targets(b, layer), "weights": block_weights(handle, config, b, layer, device)}
            new_f, ain_f, x_f, _, _ = run_block(layer, hidden_f, kwargs, device)
            new_c, ain_c, x_c, idx_c, gate_up_c = run_block(layer, hidden_c, kwargs, device, compressed, a_bits)
            hidden_f, hidden_c = new_f, new_c
            if b in wanted:
                fp = {}
                with on_device(layer, device):  # rotated full-precision weights
                    fp["gate_up"] = layer.mlp.gate_up.data.float().cpu()
                    fp["down"] = layer.mlp.down.data.float().cpu()
                    fp["shared_gate_up"] = torch.cat([layer.mlp.shared_gate.weight.data, layer.mlp.shared_up.weight.data]).float().cpu()
                    fp["attn_w"] = torch.cat([m.weight.data for _, m in attn_in(layer)]).float().cpu()
                fp["attn"] = (ain_f, ain_c)
                zf = torch.cat([hadamard(x_f[i : i + 8192].to(device).float()).cpu() for i in range(0, x_f.shape[0], 8192)])
                zc = torch.cat([hadamard(x_c[i : i + 8192].to(device).float()).cpu() for i in range(0, x_c.shape[0], 8192)])
                res = analyse(b, fp, zf, zc, idx_c, seq_of, gate_up_c, args.damping, device, layer.mlp.inter)
                record["blocks"].append(res)
                out.write_text(json.dumps(record) + "\n", encoding="utf-8")
                ex = [r for r in res["experts"] if "gate_up_own" in r]
                med = lambda k, f: sorted(r[k][f] for r in ex)[len(ex) // 2]  # noqa: E731
                print(f"block {b}: n_a median {sorted(r['n_a'] for r in ex)[len(ex) // 2]} attn best {res['attn_in']['best']:.3f} shared best {res['shared_gate_up']['best']:.3f} | "
                      f"gate_up own a.5 {med('gate_up_own', 'a0.5'):.3f} insample {med('gate_up_own_insample', 'a0.5'):.3f} "
                      f"pooled a.5 {med('gate_up_pooled', 'a0.5'):.3f} partial2048 {med('gate_up_partial2048', 'a0.5'):.3f} | down own a.5 {med('down_own', 'a0.5'):.3f} "
                      f"elapsed {time.time() - begin:.0f}s", flush=True)
                del fp, zf, zc, res
            del ain_f, ain_c, x_f, x_c, idx_c, gate_up_c, compressed
            torch.cuda.empty_cache()
    print(f"saved {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
