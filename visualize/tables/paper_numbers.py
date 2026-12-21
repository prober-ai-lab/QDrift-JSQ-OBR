# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every number the paper text cites, as LaTeX macros: ``tables/tex/numbers.tex``.

The paper never types a result by hand; it writes ``\\qd{<key>}``.  An unknown key
is a compile error, so a typo or a renamed result cannot slip through.  Values are
computed with the same loading and selection as ``paper_tables.py``, so the text
and the tables always agree.

Keys are ``/``-separated; ``<m>`` is a model id (``llama2-7b``, ``llama3.1-8b``,
``llama2-13b``) and ``<s>`` a setting (``w4a4-s70``, ``w4a16-s50``, ``w2a16-s50``,
``w4a4-4to8p`` fully pairwise, ``w4a4-4to8m`` mixed 40% pairwise).

    <m>/<s>/{obr,obr-val,qd,qd-val}                   headline: OBR on WikiText-2, QDrift on the mixed set
    <m>/<s>/{obr-mix,obr-mix-val,pure,pure-val}       mixed set: OBR and the pure target (alpha = 1)
    <m>/<s>/{qd-delta,pure-delta}                     signed % vs OBR (pure: vs OBR on the mixed set), test
    <m>/<s>/{qd-red}                                  |qd-delta| rounded to an integer
    <m>/<s>/{qd-abs,pure-abs}                         |qd-delta|, |pure-delta| (1 dp)
    <m>/qd-delta-{min,max}                            signed range of qd-delta over a model's rows
    overfit/w4a4-s50/max-abs                          largest |pure-delta| at W4A4KV4 50%
    <m>/<s>/mean-alpha                                QDrift's per-layer alpha, mean over layers
    <m>/<s>/qd-vs-obr-mix                             signed % of QDrift vs OBR on the mixed set, test
    head/mix-ppl-wins                                 main rows where QDrift beats OBR on the mixed set
    mean-alpha-{min,max}, grid-alpha-{min,max}        ranges over the main rows / the 7B grid
    <m>/<s>/alpha/<g>/{early,late}                    mean alpha_g of group <g> (qkv, o, gateup, down)
                                                      over the first / second half of the blocks
    <m>/<s>/alpha/{clip0,clip1}                       % of group weights clipped to 0 / to 1
    llama2-7b/<s>/{grid,grid-val,grid-delta,grid-alpha,grid-runs}
                                                      best fixed grid point (validation-selected)
    llama2-7b/<s>/grid-share                          (OBR - QDrift) / (OBR - grid), % of test PPL
    grid-share-{min,max}, grid-runs-{min,max}         over the 7B settings
    grid-{qd-wins,grid-wins,settings}                 7B settings where each has the lower test PPL
    <m>/<s>/seed/{obr,qd}-{mean,sd}, delta, se        seed study, test PPL (delta in %)
    <m>/<s>/seed/{obr,qd}-zs-{mean,sd}, zs-delta, zs-se   seed study, zero-shot average (points)
    calib/<s>/{obr-wt,obr-mix,qd-wt,qd-mix}/{ppl,zs}  calibration ablation cells (7B, seed 42)
    calib/<s>/zs-{calib-obr,calib-qd,obj-wt,obj-mix,head}  zero-shot differences (points)
    calib/zs-{calib-obr,obj-mix}-{min,max,pos}, calib/settings
    calib/<size>/<s>/obr                              OBR on WikiText-2 at other calibration sizes
    <m>/<s>/zs/<task>/{obr,qd,diff}                   zero-shot accuracy (1 dp), diff signed
    <m>/<s>/zs/{wins,min-diff,max-diff,max-abs,min-abs}  over the six tasks (avg excluded)
    zs/<g>/{ppl-red-min,ppl-red-max,wins,pairs,max-abs-llama2}  per setting group <g>
                                                      (w4a4-s50, w2a16-s50, 4to8 = 4:8p and 4:8m)
    <m>/<s>/zs/retain                                 best avg / FP16 avg, %
    <m>/fp16/zs/<task>                                FP16 dense reference
    <m>/<s>/time/{obr,qd,ratio}                       compression minutes, QDrift / OBR
    zs/[<m>/]{obr-avg-wins,settings}                  settings where OBR has the higher avg
    zs/qd-avg-wins                                    settings where QDrift has the higher avg
    head/{ppl-wins,settings}                          main rows where QDrift has the lower test PPL
    zs/obr-avg-wins-lt1                               ... of which by less than one point
    zs/chance                                         chance level of the six-task average
    time/ratio-{min,max}                              range of the compression-time ratio
    loc/<row>/{ppl,ppl-val,delta}, loc/late-ratio     Table 2 (localization)
    sweep/a<alpha>/{ppl,ppl-val}                      Table 4
    mask/{score,exact,qd,mask-gain,qd-delta}          Table 5
    drift/<comp>/{ppl,first-above-1,rel-min,rel-max,ratio-min,ratio-max}, drift/dense/ppl
    drift/<comp>/removed-{min,max}                    Fig. 4 right: % of inj.+inh. removed, blocks >= 4
    drift/cancel/{min,max}                            Fig. 4 left: % linearly cancellable (OBR prefix),
                                                      per-layer-type block means, blocks >= 8
    drift/held/<comp>/cancel-{cal,held}-{early,deep}  Sec. 3.2 held-out figure: % cancellable on
                                                      calibration / held-out, blocks 0-7 / >= 8
    drift/held/<comp>/removed-{cal,held,kept}         % removed on calibration / held-out, blocks
                                                      >= 4, and held-out as % of calibration
    grids/b<bits>/{best-ratio,best-s,below,above}     Appendix C: mid-rise / mid-tread joint error
    regime/{dense,sparse,quant,joint}, mem/{fp16,w4a4,ratio,fp16-peak,w4a4-peak,peak-ratio}
    gemm/{prefill,decode}-{min,max}
    deploy/<m>/<fmt>/{weights,peak,prefill,decode,thr16}   deployment format (GB, ms, tokens/s)
    deploy/<m>/<fmt>/{mem-ratio,prefill-speedup,decode-speedup,thr16-speedup}  against FP16
    masks/<s>/<source>/{obr,qd,delta}                 mask sources (LLaMA-2-7B)
    backends/<s>/<backend>/{obr,asym,qd}              quantization backends (LLaMA-2-7B)
    moe/{done,ppl-wins,zs-wins}                     Qwen4-35B-A3B (MoE appendix): completed settings, QDrift wins
    moe/{ppl-delta-min,ppl-delta-max,agree-min,agree-max}  QDrift's PPL change vs OBR (%), routing agreement (%)
    moe/{expert-tokens,expert-width,minitest-blocks}  routed expert: median calibration tokens, input width; blocks
    moe/rho-{own-held,own-fit,down-held,shared-held,attn-held}  held-out / fitting drift-term ratio at alpha 1/2
    moex/<m>/{done,ppl-wins,c4-wins,zs-wins}          OLMoE-1B-7B / DeepSeek-MoE-16B (m = olmoe, deepseek): settings, QDrift wins
    moex/<m>/{experts,topk,tokens}                    routed experts, experts per token, mean calibration tokens per expert
    moex/<m>/meth/<method>-{wt,avg}, moex/deepseek/wo/<method>                   W4A4KV4 without pruning, EAQuant's five tasks (method = qd, obr, eaq, duq)
    <m>/<s>/c4/{obr,obr-mix,qd}, <m>/fp16/c4          C4 validation PPL (GPTQ protocol), main rows + FP16
    c4/{qd-wins,settings}                             main rows where QDrift has the lowest C4 PPL of the three
    fam/<m>/<s>/{obr,obr-mix,qd}/{wt,c4,zs}           Mistral-7B / Qwen3-8B rows; fam/<m>/fp16/{wt,c4}
    fam/{wt-wins,c4-wins,zs-wins,settings}            family rows where QDrift is best of the three
    fp4/<m>/<fmt>-<s>/{obr,obr-mix,qd}/{wt,c4,zs}     MXFP4 / NVFP4 rows (fmt = mxfp4, nvfp4)
    fp4/{wt-wins,c4-wins,zs-wins,settings}            FP4 rows where QDrift is best of the three
    spec/<s>/{qd,flat,type,depth,shuffle,grid}        alpha replays (LLaMA-2-7B, test PPL); grid = val-tuned global
    spec/{type-best,depth-best,flat-best,shuffle-best,grid-best} settings where that row beats QDrift (expected 0)
    spec/{settings,replay-cases,replay-wins}           replay settings, replays run, replays that beat QDrift
    spec/gn/shared-keeps-{min,max}, spec/gn/pairs     % of the per-group KL gain one shared alpha keeps (GN model)
    spec/probe/{argmin-<a>,shared-keeps,shared-best,quad-err,groups}  measured KL probe (7B W4A4KV4 70%)
    fmt/<f>/{obr-ppl,full-ppl,drift,ratio,cancel}    weight-format drift minitest (f = int4ch, int4g16, mxfp4, nvfp4), blocks >= 16

A known key whose result has not been measured yet is ``???`` (``T.PENDING``).  A range,
count or mean is ``--`` until every run behind it has a result.

Signed values carry ``\\ensuremath{-}`` / ``\\ensuremath{+}`` so they work in text and
math; no value contains ``\\%``.

    python visualize/tables/paper_numbers.py            # write tables/tex/numbers.tex
    python visualize/tables/paper_numbers.py --list     # print key = value
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plots"))

import paper_tables as P  # noqa: E402
import tablekit as T  # noqa: E402
from drift_accumulation import PAPER_INPUT as MINITEST  # noqa: E402

MOE_DRIFT_MINITEST = "moe_drift_estimation__qwen4-35b-a3b__c512x512__blocks__obr-s70.json"

OUT = T.TABLES / "tex" / "numbers.tex"
TASKS = [key for key, _ in P.ZEROSHOT_TASKS if key != "avg"]


def setting_id(bits: str, pattern: str) -> str:
    """``w4a4-s70``; 4:8 patterns become ``4to8p`` (all pairwise) or ``4to8m`` (mixed)."""
    if pattern.startswith("4to8"):
        pattern = "4to8p" if pattern.split("-")[0] == "4to8p" else "4to8m"
    return f"{bits.lower()}-{pattern}"


def signed(value: float, digits: int = 1) -> str:
    sign = "-" if round(value, digits) < 0 else "+"
    return rf"\ensuremath{{{sign}}}{abs(value):.{digits}f}"


class Numbers:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def __setitem__(self, key: str, value) -> None:
        if key in self.values:
            raise SystemExit(f"duplicate number key {key}")
        self.values[key] = value if isinstance(value, str) else f"{value}"

    def pending(self, base: str, *names: str) -> None:
        """Keys that exist but whose result has not been measured yet."""
        for name in names:
            self[f"{base}/{name}" if base else name] = T.PENDING

    def ppl(self, key: str, record: dict) -> None:
        self[key] = f"{record['ppl']['wikitext2']:.2f}"
        self[f"{key}-val"] = f"{T._val(record):.2f}"


def main_numbers(n: Numbers, runs) -> None:
    """Headline rows (OBR on WikiText-2 against QDrift on the mixed set) and, on the mixed
    set, OBR (``obr-mix``), the pure target and the validation-selected grid point."""
    model_deltas, overfit_s50, grid_share = defaultdict(list), [], []
    mix_deltas, mean_alphas, grid_alphas = [], [], []
    missing: set[str] = set()  # models with a main row that has no QDrift perplexity yet
    grid_done = True
    for model, bits, pattern in P.MAIN_SPEC + [s for s in P.OVERFIT_SPEC if s not in P.MAIN_SPEC]:
        base = f"{model}/{setting_id(bits, pattern)}"
        mix = runs.get((model, bits, pattern, P.MIX), {})
        obr_mix, pure = mix.get("seq"), mix.get("qdrift")
        if obr_mix is not None:
            n.ppl(f"{base}/obr-mix", obr_mix)
        else:
            n.pending(base, "obr-mix", "obr-mix-val")
        if pure is not None and obr_mix is not None:
            n.ppl(f"{base}/pure", pure)
            n[f"{base}/pure-delta"] = signed(T.delta_vs_obr(pure, obr_mix))
            n[f"{base}/pure-abs"] = f"{abs(T.delta_vs_obr(pure, obr_mix)):.1f}"
            if (bits, pattern) == ("W4A4", "s50"):
                overfit_s50.append(abs(T.delta_vs_obr(pure, obr_mix)))
        else:
            n.pending(base, "pure", "pure-val", "pure-delta", "pure-abs")
        if (model, bits, pattern) not in P.MAIN_SPEC:
            continue
        obr, sel = T.head_pair(runs, model, bits, pattern)
        if obr is not None:
            n.ppl(f"{base}/obr", obr)
        else:
            n.pending(base, "obr", "obr-val")
        if sel is None or obr is None:
            missing.add(model)
            n.pending(base, "qd", "qd-val", "qd-delta", "qd-red", "qd-abs", "mean-alpha")
        else:
            n.ppl(f"{base}/qd", sel)
            delta = T.delta_vs_obr(sel, obr)
            n[f"{base}/qd-delta"] = signed(delta)
            n[f"{base}/qd-red"] = f"{abs(delta):.0f}"
            n[f"{base}/qd-abs"] = f"{abs(delta):.1f}"
            model_deltas[model].append(round(delta, 1))
            mean = T.mean_alpha(sel)
            n[f"{base}/mean-alpha"] = f"{mean:.2f}" if mean is not None else T.PENDING
            if mean is not None:
                mean_alphas.append(mean)
            if obr_mix is not None:
                mix_deltas.append(T.delta_vs_obr(sel, obr_mix))
                n[f"{base}/qd-vs-obr-mix"] = signed(mix_deltas[-1])
            else:
                n.pending(base, "qd-vs-obr-mix")
        if (model, bits, pattern) not in P.GRID_SPEC:
            continue
        _, _, grid = T.select(mix)
        if sel is None or obr_mix is None or grid is None or not P._grid_complete(mix):
            grid_done = False
            n.pending(base, "grid", "grid-val", "grid-delta", "grid-alpha", "grid-runs", "grid-share")
            continue
        n.ppl(f"{base}/grid", grid)
        n[f"{base}/grid-delta"] = signed(T.delta_vs_obr(grid, obr_mix))
        n[f"{base}/grid-alpha"] = f"{T.alpha_of(grid['calibration']):g}"
        grid_alphas.append(T.alpha_of(grid["calibration"]))
        n[f"{base}/grid-runs"] = f"{len(P.GRID_ALPHAS)}"
        o, q, g = (r["ppl"]["wikitext2"] for r in (obr_mix, sel, grid))
        grid_share.append(100 * (o - q) / (o - g) if o != g else float("inf"))
        n[f"{base}/grid-share"] = f"{grid_share[-1]:.0f}"
    if grid_done and grid_share:
        n["grid-share-min"], n["grid-share-max"] = f"{min(grid_share):.0f}", f"{max(grid_share):.0f}"
        n["grid-qd-wins"] = f"{sum(s > 100 for s in grid_share)}"
        n["grid-grid-wins"] = f"{sum(s < 100 for s in grid_share)}"
        n["grid-settings"] = f"{len(grid_share)}"
        n["grid-alpha-min"], n["grid-alpha-max"] = f"{min(grid_alphas):g}", f"{max(grid_alphas):g}"
    else:
        n.pending("", "grid-share-min", "grid-share-max", "grid-qd-wins", "grid-grid-wins", "grid-settings")
    for model in P.MODEL_DISP:
        deltas = model_deltas[model]
        if model in missing or not deltas:
            n.pending(model, "qd-delta-min", "qd-delta-max")
            continue
        n[f"{model}/qd-delta-min"], n[f"{model}/qd-delta-max"] = signed(min(deltas)), signed(max(deltas))
    n["overfit/w4a4-s50/max-abs"] = f"{max(overfit_s50):.1f}" if overfit_s50 else T.PENDING
    rows = sum(len(d) for d in model_deltas.values())
    if missing:
        n.pending("head", "ppl-wins", "settings")
    else:
        n["head/ppl-wins"] = f"{sum(d < 0 for v in model_deltas.values() for d in v)}"
        n["head/settings"] = f"{rows}"
    if missing or len(mix_deltas) != rows or len(mean_alphas) != rows:
        n.pending("", "head/mix-ppl-wins", "mean-alpha-min", "mean-alpha-max")
    else:
        n["head/mix-ppl-wins"] = f"{sum(d < 0 for d in mix_deltas)}"
        n["mean-alpha-min"], n["mean-alpha-max"] = f"{min(mean_alphas):.2f}", f"{max(mean_alphas):.2f}"


# Settings whose alpha_g profile the text summarizes (and Fig. alpha-profile plots).
ALPHA_PROFILE_SPEC = [(m, "W4A4", "s70") for m in P.MODEL_DISP]


def alpha_profile_numbers(n: Numbers, runs) -> None:
    """Mean alpha_g per layer group over the first and the second half of the blocks."""
    for model, bits, pattern in ALPHA_PROFILE_SPEC:
        base = f"{model}/{setting_id(bits, pattern)}/alpha"
        _, sel = T.head_pair(runs, model, bits, pattern)
        alphas = T.group_alphas(sel) if sel is not None else None
        if alphas is None:
            n.pending(base, "clip0", "clip1")
        else:
            values = list(alphas.values())
            n[f"{base}/clip0"] = f"{100 * sum(v <= 0.0 for v in values) / len(values):.0f}"
            n[f"{base}/clip1"] = f"{100 * sum(v >= 1.0 for v in values) / len(values):.0f}"
        for group, _ in T.ALPHA_GROUPS:
            if alphas is None:
                n.pending(f"{base}/{group}", "early", "late")
                continue
            blocks = sorted(b for b, g in alphas if g == group)
            half = (blocks[-1] + 1) // 2
            for part, keep in (("early", lambda b: b < half), ("late", lambda b: b >= half)):
                values = [alphas[(b, group)] for b in blocks if keep(b)]
                n[f"{base}/{group}/{part}"] = f"{statistics.mean(values):.2f}"


def seed_numbers(n: Numbers, runs) -> None:
    """Seed study: OBR (WikiText-2) against QDrift (mixed set), PPL and zero-shot average."""
    for model, bits, pattern in P.SEED_SPEC:
        base = f"{model}/{setting_id(bits, pattern)}/seed"
        for metric, digits in (("ppl", 2), ("zs", 1)):
            key = "" if metric == "ppl" else "zs-"
            values = {side: P.seed_values(runs, model, bits, pattern, side, metric) for side in ("obr", "qd")}
            stats = {}
            for side, vals in values.items():
                if len(vals) != len(T.SEEDS):
                    n.pending(base, f"{side}-{key}mean", f"{side}-{key}sd")
                    continue
                m, sd = T.mean_sd(vals)
                stats[side] = (m, sd)
                n[f"{base}/{side}-{key}mean"], n[f"{base}/{side}-{key}sd"] = f"{m:.{digits}f}", f"{sd:.{digits}f}"
            if len(stats) < 2:
                n.pending(base, f"{key}delta", f"{key}se")
                continue
            (om, osd), (qm, qsd) = stats["obr"], stats["qd"]
            k = len(T.SEEDS)
            se = math.sqrt(osd**2 / (k - 1) + qsd**2 / (k - 1))  # SE of the difference of means (sample SD)
            if metric == "ppl":
                n[f"{base}/delta"] = signed(100 * (qm - om) / om)
            else:
                n[f"{base}/zs-delta"] = signed(qm - om, 2)
            n[f"{base}/{key}se"] = f"{se:.2f}"


def zeroshot_numbers(n: Numbers, runs) -> None:
    fp16 = {}
    for model in P.MODEL_DISP:
        path = P.FP16_RESULTS / f"{model}__zeroshot.json"
        if path.exists():
            fp16[model] = json.loads(path.read_text(encoding="utf-8"))["zeroshot"]
            for key in TASKS + ["avg"]:
                n[f"{model}/fp16/zs/{key}"] = f"{fp16[model][key]:.1f}"
    obr_wins = obr_wins_lt1 = settings = qd_wins = 0
    per_model = {model: [0, 0, True] for model in P.MODEL_DISP}  # OBR wins, settings, complete
    complete, missing = True, set()  # missing: setting groups without every zero-shot result
    group = defaultdict(lambda: {"red": [], "wins": 0, "pairs": 0, "abs-llama2": []})
    for model, bits, pattern in P.MAIN_SPEC:
        obr, sel = T.head_pair(runs, model, bits, pattern)
        oz, sz = (obr or {}).get("zeroshot"), (sel or {}).get("zeroshot")
        base = f"{model}/{setting_id(bits, pattern)}/zs"
        if not oz or not sz:
            complete = per_model[model][2] = False
            sid = setting_id(bits, pattern)
            missing.add("4to8" if "4to8" in sid else sid)
            for key in TASKS + ["avg"]:
                n[f"{base}/{key}/obr"] = f"{float(oz[key]):.1f}" if oz else T.PENDING
                n.pending(f"{base}/{key}", "qd", "diff")
            n.pending(base, "wins", "min-diff", "max-diff", "max-abs", "min-abs", "retain")
            continue
        diffs = []
        for key in TASKS + ["avg"]:
            oa, sa = round(float(oz[key]), 1), round(float(sz[key]), 1)
            n[f"{base}/{key}/obr"], n[f"{base}/{key}/qd"] = f"{oa:.1f}", f"{sa:.1f}"
            n[f"{base}/{key}/diff"] = signed(sa - oa)
            if key != "avg":
                diffs.append(round(sa - oa, 1))
        n[f"{base}/wins"] = f"{sum(d > 0 for d in diffs)}"
        n[f"{base}/min-diff"], n[f"{base}/max-diff"] = signed(min(diffs)), signed(max(diffs))
        n[f"{base}/max-abs"] = f"{max(abs(d) for d in diffs):.1f}"
        n[f"{base}/min-abs"] = f"{min(abs(d) for d in diffs):.1f}"
        sid = setting_id(bits, pattern)
        g = group["4to8" if "4to8" in sid else sid]
        g["red"].append(abs(T.delta_vs_obr(sel, obr)))
        g["wins"] += sum(d > 0 for d in diffs)
        g["pairs"] += len(diffs)
        if model.startswith("llama2"):
            g["abs-llama2"] += [abs(d) for d in diffs]
        if model in fp16:
            best = max(round(float(oz["avg"]), 1), round(float(sz["avg"]), 1))
            n[f"{base}/retain"] = f"{100 * best / fp16[model]['avg']:.0f}"
        settings += 1
        oa, sa = round(float(oz["avg"]), 1), round(float(sz["avg"]), 1)
        obr_wins += oa > sa
        qd_wins += sa > oa
        per_model[model][0] += oa > sa
        per_model[model][1] += 1
        obr_wins_lt1 += sa < oa < sa + 1.0
    for model, (wins, count, done) in per_model.items():
        if done and count:
            n[f"zs/{model}/obr-avg-wins"], n[f"zs/{model}/settings"] = f"{wins}", f"{count}"
        else:
            n.pending(f"zs/{model}", "obr-avg-wins", "settings")
    if complete:
        n["zs/obr-avg-wins"], n["zs/settings"] = f"{obr_wins}", f"{settings}"
        n["zs/obr-avg-wins-lt1"] = f"{obr_wins_lt1}"
        n["zs/qd-avg-wins"] = f"{qd_wins}"
    else:
        n.pending("zs", "obr-avg-wins", "settings", "obr-avg-wins-lt1", "qd-avg-wins")
    for gid in ("w4a4-s50", "w2a16-s50", "4to8"):
        if gid in missing:
            n.pending(f"zs/{gid}", "ppl-red-min", "ppl-red-max", "wins", "pairs", "max-abs-llama2")
            continue
        g = group[gid]
        if not g["red"]:
            continue
        n[f"zs/{gid}/ppl-red-min"] = f"{min(g['red']):.1f}"
        n[f"zs/{gid}/ppl-red-max"] = f"{max(g['red']):.1f}"
        n[f"zs/{gid}/wins"], n[f"zs/{gid}/pairs"] = f"{g['wins']}", f"{g['pairs']}"
        if g["abs-llama2"]:
            n[f"zs/{gid}/max-abs-llama2"] = f"{max(g['abs-llama2']):.1f}"
    # Chance level of each task (random guessing; LAMBADA is open-vocabulary, so 0).
    chance = {"piqa": 50.0, "hellaswag": 25.0, "arc_easy": 25.0, "arc_challenge": 25.0,
              "winogrande": 50.0, "lambada_openai": 0.0}
    n["zs/chance"] = f"{sum(chance[t] for t in TASKS) / len(TASKS):.0f}"


def time_numbers(n: Numbers) -> None:
    ratios, complete = [], True
    for model, bits, pattern in P.COMPRESS_SPEC:
        base = f"{model}/{setting_id(bits, pattern)}/time"
        pair = T.compress_times(model, bits, pattern)
        if pair is None:
            complete = False
            n.pending(base, "obr", "qd", "ratio")
            continue
        o, q = pair
        n[f"{base}/obr"], n[f"{base}/qd"] = f"{o / 60:.0f}", f"{q / 60:.0f}"
        n[f"{base}/ratio"] = f"{q / o:.2f}"
        ratios.append(round(q / o, 2))
    if complete and ratios:
        n["time/ratio-min"], n["time/ratio-max"] = f"{min(ratios):.2f}", f"{max(ratios):.2f}"
    else:
        n.pending("time", "ratio-min", "ratio-max")


def ablation_numbers(n: Numbers, runs) -> None:
    """Localization, alpha sweep and mask selection (LLaMA-2-7B, mixed set)."""
    ids = {"seq": "none", "qdrift": "all", "qdrift-Mattn": "attn",
           "qdrift-Mmlp_in": "mlp-in", "qdrift-Mmlp_out": "mlp-out"}
    records = P.localization_records()
    loc = {ids.get(tag, "b" + tag.removeprefix("qdrift-L")): records[label] for label, tag in P.LOCALIZATION_ROWS}
    for row, record in loc.items():
        if record is None or loc["none"] is None:
            n.pending(f"loc/{row}", "ppl", "ppl-val", "delta")
            continue
        n.ppl(f"loc/{row}/ppl", record)
        n[f"loc/{row}/delta"] = signed(T.delta_vs_obr(record, loc["none"]))
    late, none = loc["b8-31"], loc["none"]
    n["loc/late-ratio"] = (f"{late['ppl']['wikitext2'] / none['ppl']['wikitext2']:.1f}"
                           if late is not None and none is not None else T.PENDING)

    s70 = runs.get(("llama2-7b", "W4A4", "s70", P.MIX), {})
    line = {T.alpha_of(t): r for t, r in s70.items() if "@" not in t and T.alpha_of(t) is not None}
    for alpha in P.GRID_ALPHAS:
        if alpha in line:
            n.ppl(f"sweep/a{alpha:g}/ppl", line[alpha])
        else:
            n.pending(f"sweep/a{alpha:g}", "ppl", "ppl-val")

    score = runs.get(("llama2-7b", "W4A4", "4to8p", P.MIX), {}).get("seq")
    obs = runs.get(("llama2-7b", "W4A4", "4to8p-obs", P.MIX), {})
    obr, sel = obs.get("seq"), T.qdrift_of(obs)
    for key, record in (("score", score), ("exact", obr), ("qd", sel)):
        if record is None:
            n.pending("mask", key, f"{key}-val")
        else:
            n.ppl(f"mask/{key}", record)
    n["mask/mask-gain"] = f"{-T.delta_vs_obr(obr, score):.0f}" if obr and score else T.PENDING
    n["mask/qd-delta"] = signed(T.delta_vs_obr(sel, obr)) if obr and sel else T.PENDING

    # OBR on WikiText-2 at other calibration sizes (the calibration-size paragraph).
    for (model, bits, pattern, calib), tags in runs.items():
        if model == "llama2-7b" and calib not in (T.OBR_CALIB, T.QD_CALIB) and "seq" in tags:
            n[f"calib/{calib}/{setting_id(bits, pattern)}/obr"] = f"{tags['seq']['ppl']['wikitext2']:.2f}"


def table_numbers(n: Numbers) -> None:
    """Tables A and B (mask sources, quantization backends), test perplexity."""
    for bits, pattern in P.MASK_SOURCE_SETTINGS:
        for source, _ in P.MASK_SOURCES:
            base = f"masks/{setting_id(bits, pattern)}/{source}"
            rec = P.mask_source_records(bits, pattern, source)
            for key, record in rec.items():
                n[f"{base}/{key}"] = P._test(record)
            both = all(r is not None for r in rec.values())
            n[f"{base}/delta"] = signed(T.delta_vs_obr(rec["qd"], rec["obr"])) if both else T.PENDING
    for pattern in P.BACKEND_PATTERNS:
        for backend, _ in P.BACKENDS:
            for key, record in P.backend_records(pattern, backend).items():
                n[f"backends/w4a4-{pattern}/{backend}/{key}"] = P._test(record)


def calibration_numbers(n: Numbers, runs) -> None:
    """The calibration ablation (LLaMA-2-7B, seed 42): each cell's test PPL and zero-shot
    average, the calibration's effect on each method (mixed - WikiText-2) and the
    objective's on each set (QDrift - OBR); ``zs`` differences in points, ``ppl`` in %."""
    names = {("seq", T.OBR_CALIB): "obr-wt", ("seq", P.MIX): "obr-mix",
             (T.AUTO_TAG, T.OBR_CALIB): "qd-wt", (T.AUTO_TAG, P.MIX): "qd-mix"}
    calib_zs, obj_zs = [], []
    for _, bits, pattern in P.GRID_SPEC:
        base = f"calib/{setting_id(bits, pattern)}"
        rec = {name: P.calibration_record(runs, bits, pattern, tag, calib) for (tag, calib), name in names.items()}
        for name, r in rec.items():
            n[f"{base}/{name}/ppl"] = f"{r['ppl']['wikitext2']:.2f}" if r else T.PENDING
            n[f"{base}/{name}/zs"] = (f"{float(r['zeroshot']['avg']):.1f}" if r and r.get("zeroshot")
                                      else T.PENDING)

        def zs(name):
            r = rec[name]
            return float(r["zeroshot"]["avg"]) if r and r.get("zeroshot") else None

        for key, (a, b) in {"calib-obr": ("obr-mix", "obr-wt"), "calib-qd": ("qd-mix", "qd-wt"),
                            "obj-wt": ("qd-wt", "obr-wt"), "obj-mix": ("qd-mix", "obr-mix"),
                            "head": ("qd-mix", "obr-wt")}.items():
            za, zb = zs(a), zs(b)
            n[f"{base}/zs-{key}"] = signed(za - zb) if za is not None and zb is not None else T.PENDING
            if key == "calib-obr" and za is not None and zb is not None:
                calib_zs.append(za - zb)
            if key == "obj-mix" and za is not None and zb is not None:
                obj_zs.append(za - zb)
    complete = len(calib_zs) == len(P.GRID_SPEC) and len(obj_zs) == len(P.GRID_SPEC)
    for key, vals in (("calib-obr", calib_zs), ("obj-mix", obj_zs)):
        if complete:
            n[f"calib/zs-{key}-min"], n[f"calib/zs-{key}-max"] = signed(min(vals)), signed(max(vals))
            n[f"calib/zs-{key}-pos"] = f"{sum(v > 0 for v in vals)}"
        else:
            n.pending("calib", f"zs-{key}-min", f"zs-{key}-max", f"zs-{key}-pos")
    n["calib/settings"] = f"{len(P.GRID_SPEC)}"


def drift_numbers(n: Numbers) -> None:
    """Figs. 2 and 3 statistics, computed as the figures compute them (per-block means;
    inherited / injected is the ratio of the block means), over blocks >= 8."""
    record = json.loads(MINITEST.read_text(encoding="utf-8"))
    n["drift/dense/ppl"] = f"{math.exp(record['nll']['dense']):.2f}"
    for comp in ("none", "obr", "drift"):
        n[f"drift/{comp}/ppl"] = f"{math.exp(record['nll'][comp]):.2f}"
        drift, inh, inj = defaultdict(list), defaultdict(list), defaultdict(list)
        for row in record["rows"]:
            if row["comp"] != comp:
                continue
            if row["type"] == "q":
                drift[row["block"]].append(row["drift"])
            inh[row["block"]].append(row["inherited"])
            inj[row["block"]].append(row["injected"])
        mean = {b: sum(v) / len(v) for b, v in drift.items()}
        ratio = {b: (sum(inh[b]) / len(inh[b])) / (sum(inj[b]) / len(inj[b])) for b in inh}
        deep = [b for b in sorted(mean) if b >= 8]
        above = [b for b in sorted(mean) if mean[b] > 1.0]
        n[f"drift/{comp}/first-above-1"] = f"{above[0]}" if above else "none"
        n[f"drift/{comp}/rel-min"] = f"{min(mean[b] for b in deep):.2f}"
        n[f"drift/{comp}/rel-max"] = f"{max(mean[b] for b in deep):.2f}"
        n[f"drift/{comp}/ratio-min"] = f"{min(ratio[b] for b in deep):.0f}"
        n[f"drift/{comp}/ratio-max"] = f"{max(ratio[b] for b in deep):.0f}"
        # Fig. 4 right, as cancel_figure: block mean of 1 - total / (injected + inherited).
        removed = defaultdict(list)
        for row in record["rows"]:
            if row["comp"] == comp:
                removed[row["block"]].append(1 - row["total"] / (row["injected"] + row["inherited"]))
        share = [100 * sum(v) / len(v) for b, v in sorted(removed.items()) if b >= 4]
        n[f"drift/{comp}/removed-min"] = f"{min(share):.1f}"
        n[f"drift/{comp}/removed-max"] = f"{max(share):.1f}"
    # Fig. 4 left, as cancel_figure: per layer type, block mean of the cancellable share on
    # the OBR prefix.
    cancel = defaultdict(list)
    for row in record["rows"]:
        if row["comp"] == "obr" and row["block"] >= 8 and not math.isnan(row["cancel"]):
            cancel[(row["type"], row["block"])].append(row["cancel"])
    means = [100 * sum(v) / len(v) for v in cancel.values()]
    n["drift/cancel/min"], n["drift/cancel/max"] = f"{min(means):.0f}", f"{max(means):.0f}"
    heldout_numbers(n, record["rows"])


def heldout_numbers(n: Numbers, rows: list[dict]) -> None:
    """The held-out figure (Sec. 3.2), as heldout_figure computes it: block means over the
    layers, then the mean over a block range, on calibration and on held-out tokens."""
    def block_mean(comp: str, value, blocks) -> float:
        per = defaultdict(list)
        for row in rows:
            v = value(row)
            if row["comp"] == comp and row["block"] in blocks and not math.isnan(v):
                per[row["block"]].append(v)
        return 100 * sum(sum(v) / len(v) for v in per.values()) / len(per)

    early, deep, removed = range(0, 8), range(8, 10**3), range(4, 10**3)
    for comp in ("obr", "drift"):
        key = f"drift/held/{comp}"
        for split, prefix in (("cal", ""), ("held", "held_")):
            for part, blocks in (("early", early), ("deep", deep)):
                n[f"{key}/cancel-{split}-{part}"] = (
                    f"{block_mean(comp, lambda r: r[f'{prefix}cancel'], blocks):.0f}")
        cal, held = (block_mean(comp, lambda r, p=p: 1 - r[f"{p}total"]
                                / (r[f"{p}injected"] + r[f"{p}inherited"]), removed)
                     for p in ("", "held_"))
        n[f"{key}/removed-cal"], n[f"{key}/removed-held"] = f"{cal:.1f}", f"{held:.1f}"
        n[f"{key}/removed-kept"] = f"{100 * held / cal:.0f}"


GRID_MINITEST = sorted((T.RESULTS / "minitests").glob("grid_sparsity_crossover__*.json"))


def grid_numbers(n: Numbers) -> None:
    """Appendix C: ratio of the OBR-compensated joint layer error of the mid-rise grid to
    that of the mid-tread grid, summed over the measured layers, per bit width and sparsity."""
    record = json.loads(GRID_MINITEST[0].read_text(encoding="utf-8"))
    errors = defaultdict(float)
    for row in record["errors"]:
        if row.get("joint_err_obr") is not None:
            errors[(row["grid"], row["bits"], row["sparsity"])] += row["joint_err_obr"]
    for bits in sorted({b for _, b, _ in errors}):
        sparsities = sorted({s for g, b, s in errors if b == bits and g == "midrise"})
        ratio = {s: errors[("midrise", bits, s)] / errors[("midtread", bits, s)] for s in sparsities}
        best = min(ratio, key=ratio.get)
        n[f"grids/b{bits}/best-ratio"] = f"{ratio[best]:.2f}"
        n[f"grids/b{bits}/best-s"] = f"{100 * best:.0f}"
        above = [s for s in sparsities if ratio[s] >= 1.0]
        if above:
            first = above[0]
            below = [s for s in sparsities if s < first]
            n[f"grids/b{bits}/above"] = f"{100 * first:.0f}"
            n[f"grids/b{bits}/below"] = f"{100 * below[-1]:.0f}" if below else "none"


def efficiency_numbers(n: Numbers) -> None:
    # LLaMA-2-7B W4A4KV4 50% OBR benchmark run: dense, quantized-only and joint perplexity.
    paths = sorted(P.BENCH.glob("llama2-7b__0.5w4a4kv4__*__obr__*__ppl.json"))
    if len(paths) != 1:
        raise SystemExit(f"expected one LLaMA-2-7B ppl benchmark, found {len(paths)}")
    run = next(iter(json.loads(paths[0].read_text(encoding="utf-8"))["runs"].values()))
    for key, value in run["accuracy"]["ppl"]["wikitext2"].items():
        if key in ("dense", "quant", "joint"):
            n[f"regime/{key}"] = f"{value:.2f}"
    for model in P.MODEL_DISP:
        base1, base16 = P.load_format(model, "fp16", 1), P.load_format(model, "fp16", 16)
        for fmt, _ in P.FORMATS:
            r1, r16 = P.load_format(model, fmt, 1), P.load_format(model, fmt, 16)
            key = f"deploy/{model}/{fmt}"
            if r1 is None:
                if (model, fmt, 1) not in P.OOM:
                    n.pending(key, "weights", "peak", "prefill", "decode", "thr16", "mem-ratio",
                              "prefill-speedup", "decode-speedup", "thr16-speedup")
                continue
            n[f"{key}/weights"] = f"{r1['memory']['weight_bytes'] / 1e9:.1f}"
            n[f"{key}/peak"] = f"{r1['memory']['peak_allocated_bytes'] / 1e9:.1f}"
            n[f"{key}/prefill"] = f"{r1['prefill']['p50_ms']:.0f}"
            n[f"{key}/decode"] = f"{r1['decode']['ms_per_token']:.1f}"
            if r16 is not None:
                n[f"{key}/thr16"] = f"{r16['decode']['tokens_per_s']:.0f}"
            if base1 is not None and fmt != "fp16":
                n[f"{key}/mem-ratio"] = f"{base1['memory']['weight_bytes'] / r1['memory']['weight_bytes']:.1f}"
                n[f"{key}/prefill-speedup"] = f"{base1['prefill']['p50_ms'] / r1['prefill']['p50_ms']:.2f}"
                n[f"{key}/decode-speedup"] = f"{base1['decode']['ms_per_token'] / r1['decode']['ms_per_token']:.2f}"
                if r16 is not None and base16 is not None:
                    n[f"{key}/thr16-speedup"] = (
                        f"{r16['decode']['tokens_per_s'] / base16['decode']['tokens_per_s']:.2f}")
    gemm = P.gemm_rows()
    for phase in ("prefill", "decode"):
        if gemm is None:
            n.pending("gemm", f"{phase}-min", f"{phase}-max")
            continue
        speedups = [row[phase][2] for row in gemm]
        n[f"gemm/{phase}-min"], n[f"gemm/{phase}-max"] = f"{min(speedups):.2f}", f"{max(speedups):.2f}"


FEASIBLE_SUPPORTS = (
    ("u0.5_sparsegpt", "s50"), ("u0.6_sparsegpt", "s60"), ("u0.7_sparsegpt", "s70"),
    ("4to8p-obs", "4to8p"),
)


def feasible_summary() -> list[dict]:
    """Appendix B (feasible_correction minitest, LLaMA-2-7B, OBR prefix), as
    visualize/plots/feasible_correction.py draws it: per block, the ratio of the summed
    numerator to the summed denominator; then the mean over blocks.  One dict per support
    with ``key``, ``rho``, ``held``, ``held_early``, ``held_deep``, ``below``, ``layers``."""
    out = []
    for tag, key in FEASIBLE_SUPPORTS:
        paths = sorted((T.RESULTS / "minitests").glob(
            f"feasible_correction__llama2-7b__*_{tag}__obr-prefix.json"))
        if not paths:
            continue
        rows = json.loads(paths[-1].read_text(encoding="utf-8"))["rows"]
        sums = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
        for r in rows:
            acc = sums[r["block"]]
            acc[0] += r["feasible"]
            acc[1] += r["dense"]
            acc[2] += r["held_num"]
            acc[3] += r["held_den"]
        blocks = sorted(sums)
        rho = [sums[b][0] / sums[b][1] for b in blocks]
        held = [sums[b][2] / sums[b][3] for b in blocks]
        half = len(blocks) // 2
        mean = lambda v: sum(v) / len(v)  # noqa: E731
        layers = [r["held_num"] / r["held_den"] for r in rows if r["held_den"] > 0]
        out.append({"key": key, "rho": mean(rho), "held": mean(held),
                    "held_early": mean(held[:half]), "held_deep": mean(held[half:]),
                    "below": sum(v < 1 for v in layers), "layers": len(layers)})
    return out


def feasible_numbers(n: Numbers) -> None:
    """Appendix B numbers from ``feasible_summary``."""
    rho_all, held_all, below = [], [], []
    for s in feasible_summary():
        key = s["key"]
        n[f"feasible/{key}/rho"] = f"{s['rho']:.2f}"
        n[f"feasible/{key}/held"] = f"{s['held']:.2f}"
        n[f"feasible/{key}/held-early"] = f"{s['held_early']:.2f}"
        n[f"feasible/{key}/held-deep"] = f"{s['held_deep']:.2f}"
        n[f"feasible/{key}/held-below"] = str(s["below"])
        rho_all.append(s["rho"])
        held_all.append(s["held"])
        below.append(s["below"])
        layers = s["layers"]
    if rho_all:
        n["feasible/rho-min"], n["feasible/rho-max"] = f"{min(rho_all):.2f}", f"{max(rho_all):.2f}"
        n["feasible/held-min"], n["feasible/held-max"] = (
            f"{min(held_all):.2f}", f"{max(held_all):.2f}")
        n["feasible/held-below-min"] = str(min(below))
        n["feasible/layers"] = str(layers)


def moe_numbers(n: Numbers, runs) -> None:
    """The Mixture-of-Experts appendix (Qwen4-35B-A3B): counts over the settings whose
    OBR and QDrift runs are both fully evaluated, so every key is always measured."""
    pairs = P.moe_pairs(runs)
    n["moe/done"] = str(len(pairs))
    n["moe/ppl-wins"] = str(sum(qd["ppl"]["wikitext2"] < obr["ppl"]["wikitext2"] for _, _, obr, qd in pairs))
    n["moe/zs-wins"] = str(sum(qd["zeroshot"]["avg"] > obr["zeroshot"]["avg"] for _, _, obr, qd in pairs))
    deltas = [T.delta_vs_obr(qd, obr) for _, _, obr, qd in pairs]
    n["moe/ppl-delta-min"] = f"{min(deltas):.1f}" if deltas else "--"
    n["moe/ppl-delta-max"] = f"{max(deltas):.1f}" if deltas else "--"
    # Per-block share of a token's full-precision experts the compressed path keeps (QDrift runs).
    agree = [a for _, _, _, qd in pairs for a in (qd.get("moe") or {}).get("routing_agreement", [])]
    n["moe/agree-min"] = f"{100 * min(agree):.0f}" if agree else "--"
    n["moe/agree-max"] = f"{100 * max(agree):.0f}" if agree else "--"
    # Held-out drift term of the routed experts' own drift maps (minitests/moe_drift_estimation):
    # medians of rho(1/2) over experts and blocks, on held-out and on the fitting tokens.
    path = T.ROOT / "results" / "minitests" / MOE_DRIFT_MINITEST
    if path.exists():
        blocks = json.loads(path.read_text(encoding="utf-8"))["blocks"]
        experts = [e for b in blocks for e in b["experts"] if "gate_up_own" in e]
        med = lambda xs: statistics.median(xs)  # noqa: E731
        n["moe/expert-tokens"] = f"{med([e['n_a'] for e in experts]):,.0f}".replace(",", "{,}")
        n["moe/expert-width"] = "2{,}048"
        n["moe/rho-own-held"] = f"{med([e['gate_up_own']['a0.5'] for e in experts]):.2f}"
        n["moe/rho-own-fit"] = f"{med([e['gate_up_own_insample']['a0.5'] for e in experts]):.2f}"
        n["moe/rho-down-held"] = f"{med([e['down_own']['a0.5'] for e in experts]):.2f}"
        n["moe/rho-shared-held"] = f"{med([b['shared_gate_up']['a0.5'] for b in blocks]):.2f}"
        n["moe/rho-attn-held"] = f"{med([b['attn_in']['a0.5'] for b in blocks if b['attn_in']]):.2f}"
        n["moe/minitest-blocks"] = str(len(blocks))



# Routing of the two added MoE models (config.json): routed experts, experts per token.
MOEX = {"olmoe": ("olmoe-1b-7b", 64, 8), "deepseek": ("deepseek-moe-16b", 64, 6)}
MOEX_CALIB_TOKENS = 256 * 512  # QDrift's mixed calibration


def moex_numbers(n: Numbers, runs) -> None:
    """OLMoE-1B-7B and DeepSeek-MoE-16B (MoE appendix): QDrift-vs-OBR counts over the
    settings fully evaluated for both, and the W4A4KV4 rows against DuQuant and EAQuant."""
    for key, (model, experts, topk) in MOEX.items():
        pairs = P.moe_pairs(runs, model)
        n[f"moex/{key}/done"] = str(len(pairs))
        n[f"moex/{key}/ppl-wins"] = str(sum(qd["ppl"]["wikitext2"] < obr["ppl"]["wikitext2"] for _, _, obr, qd in pairs))
        n[f"moex/{key}/c4-wins"] = str(sum(qd["ppl"]["c4"] < obr["ppl"]["c4"] for _, _, obr, qd in pairs))
        n[f"moex/{key}/zs-wins"] = str(sum(P._zs_avg(qd) > P._zs_avg(obr) for _, _, obr, qd in pairs))
        n[f"moex/{key}/experts"] = str(experts)
        n[f"moex/{key}/topk"] = str(topk)
        n[f"moex/{key}/tokens"] = f"{MOEX_CALIB_TOKENS * topk // experts:,}".replace(",", "{,}")
        # Against the published DuQuant / EAQuant rows (Table moe_methods; KV4 re-evaluation).
        obr, qd = T.head_pair(T.load_runs(P.KV4_RESULTS), model, "W4A4", "s0")
        rows = {"qd": P._eaq_values(qd) if qd else None, "obr": P._eaq_values(obr) if obr else None,
                "eaq": P.EAQ_REPORTED[model]["EAQuant"], "duq": P.EAQ_REPORTED[model]["DuQuant"]}
        for method, values in rows.items():
            if values is not None:
                n[f"moex/{key}/meth/{method}-wt"] = f"{values[0]:.2f}"
                n[f"moex/{key}/meth/{method}-avg"] = f"{values[-1]:.2f}"
        if model == P.WONLY_MODEL:
            obr_w, qd_w = T.head_pair(T.load_runs(P.WONLY_RESULTS), model, "W4A16", "s0")
            wo = {"qd": qd_w and qd_w["ppl"]["wikitext2"], "obr": obr_w and obr_w["ppl"]["wikitext2"],
                  "gptq": P.MOEQ_REPORTED["GPTQ"], "awq": P.MOEQ_REPORTED["AWQ"],
                  "mqg": P.MOEQ_REPORTED["MoEQuant (GPTQ)"], "mqa": P.MOEQ_REPORTED["MoEQuant (AWQ)"]}
            for method, value in wo.items():
                if value:
                    n[f"moex/{key}/wo/{method}"] = f"{value:.2f}"


# --------------------------------------------------------------------------- #
# Generalization: C4, other dense families, FP4 formats, alpha specificity
# --------------------------------------------------------------------------- #
def _three(runs, model, bits, pattern):
    obr, qd = T.head_pair(runs, model, bits, pattern)
    return {"obr": obr, "obr-mix": runs.get((model, bits, pattern, P.MIX), {}).get("seq"), "qd": qd}


def _metric(record, metric):
    if record is None:
        return None
    if metric == "zs":
        return (record.get("zeroshot") or {}).get("avg")
    return (record.get("ppl") or {}).get({"wt": "wikitext2", "c4": "c4"}[metric])


def _rows(n, runs, spec, prefix, label):
    wins = {"wt": 0, "c4": 0, "zs": 0}
    done = 0
    for model, bits, pattern in spec:
        trio = _three(runs, model, bits, pattern)
        sid = label(bits, pattern)
        complete = True
        for side, record in trio.items():
            for metric in ("wt", "c4", "zs"):
                value = _metric(record, metric)
                key = f"{prefix}/{model}/{sid}/{side}/{metric}"
                if value is None:
                    n[key] = T.PENDING
                    complete = False
                else:
                    n[key] = f"{value:.1f}" if metric == "zs" else f"{value:.2f}"
        if complete:
            done += 1
            for metric, better in (("wt", min), ("c4", min), ("zs", max)):
                values = {side: _metric(r, metric) for side, r in trio.items()}
                wins[metric] += better(values, key=values.get) == "qd"
    for metric, count in wins.items():
        n[f"{prefix}/{metric}-wins"] = str(count) if done == len(spec) else "--"
    n[f"{prefix}/settings"] = str(len(spec))


def _fp4_id(bits, pattern):
    fmt = bits.split("-", 1)[1]
    return f"{fmt}-{setting_id('W4A4', pattern).split('-', 1)[1]}"


def generalization_numbers(n: Numbers, runs) -> None:
    wins, total = 0, 0
    for model, bits, pattern in P.MAIN_SPEC:
        trio = _three(runs, model, bits, pattern)
        sid = setting_id(bits, pattern)
        values = {}
        for side, record in trio.items():
            value = _metric(record, "c4")
            n[f"{model}/{sid}/c4/{side}"] = T.PENDING if value is None else f"{value:.2f}"
            values[side] = value
        if all(v is not None for v in values.values()):
            total += 1
            wins += min(values, key=values.get) == "qd"
    n["c4/qd-wins"] = str(wins) if total == len(P.MAIN_SPEC) else "--"
    n["c4/settings"] = str(len(P.MAIN_SPEC))
    for model in ("llama2-7b", "llama3.1-8b", "llama2-13b", "mistral-7b", "qwen3-8b"):
        c4 = T.fp16_c4(model)
        key = f"{model}/fp16/c4" if model.startswith("llama") else f"fam/{model}/fp16/c4"
        n[key] = T.PENDING if c4 is None else f"{c4:.2f}"
    for model in ("mistral-7b", "qwen3-8b"):
        path = T.RESULTS_C4 / f"fp16_{model}.json"
        n[f"fam/{model}/fp16/wt"] = (f"{json.loads(path.read_text())['ppl']['wikitext2']:.2f}"
                                     if path.exists() else T.PENDING)
    _rows(n, runs, P.FAMILY_SPEC, "fam", setting_id)
    _rows(n, runs, P.FP4_SPEC, "fp4", _fp4_id)
    # alpha replays
    beats = defaultdict(int)
    for bits, pattern in P.SPEC_SETTINGS:
        sid = setting_id(bits, pattern)
        tags = runs.get(("llama2-7b", bits, pattern, P.MIX), {})
        qd = tags.get(T.AUTO_TAG)
        grid = T.select(tags)[2] if P._grid_complete(tags) else None
        rows = {"qd": qd, "grid": grid}
        rows.update({label: P.spec_record(bits, pattern, label) for label, _ in P.SPEC_ROWS})
        for label, record in rows.items():
            n[f"spec/{sid}/{label}"] = T.PENDING if record is None else f"{record['ppl']['wikitext2']:.2f}"
            if label != "qd" and record is not None and qd is not None:
                beats[label] += record["ppl"]["wikitext2"] < qd["ppl"]["wikitext2"]
    for label in ("type", "depth", "flat", "shuffle", "grid"):
        n[f"spec/{label}-best"] = str(beats[label])
    replays = [label for label, _ in P.SPEC_ROWS]
    n["spec/settings"] = str(len(P.SPEC_SETTINGS))
    n["spec/replay-cases"] = str(len(replays) * len(P.SPEC_SETTINGS))
    n["spec/replay-wins"] = str(sum(beats[label] for label in replays))
    keeps = []
    for path in sorted((T.RESULTS / "minitests").glob("alpha_specificity__*__groups__auto.json")):
        keeps.append(100 * json.loads(path.read_text())["shared_keeps"])
    n["spec/gn/shared-keeps-min"] = f"{min(keeps):.0f}" if keeps else T.PENDING
    n["spec/gn/shared-keeps-max"] = f"{max(keeps):.0f}" if keeps else T.PENDING
    n["spec/gn/pairs"] = str(len(keeps))
    probe = T.RESULTS / "minitests" / "alpha_specificity__llama2-7b__w4a4_s70__groups__probe.json"
    if probe.exists():
        d = json.loads(probe.read_text())["probe"]
        for a, count in d["measured_argmin_counts"].items():
            n[f"spec/probe/argmin-{a}"] = str(count)
        n["spec/probe/shared-keeps"] = f"{100 * d['shared_keeps']:.0f}"
        n["spec/probe/shared-best"] = f"{d['shared_best']:g}"
        n["spec/probe/quad-err"] = f"{100 * d['quadratic_rel_err_median']:.2f}"
        n["spec/probe/groups"] = str(sum(d["measured_argmin_counts"].values()))


def format_drift_numbers(n: Numbers) -> None:
    """Weight-format drift minitest (drift_accumulation, LLaMA-2-7B, W4 weights only, 50%)."""
    import math
    tags = {"w4_ch_mt": "int4ch", "w4_g16_mt": "int4g16", "w4_g32_mx": "mxfp4", "w4_g16_nv": "nvfp4"}
    for tag, key in tags.items():
        path = (T.RESULTS / "minitests" /
                f"drift_accumulation__llama2-7b__rot-hadamard_128x1024__{tag}_clip_gptq_u0.5_sparsegpt__obr+drift.json")
        base = f"fmt/{key}"
        if not path.exists():
            n.pending(base, "obr-ppl", "full-ppl", "drift", "ratio", "cancel")
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        late = [r for r in d["rows"] if r["comp"] == "obr" and r["block"] >= 16]
        n[f"{base}/obr-ppl"] = f"{math.exp(d['nll']['obr']):.2f}"
        n[f"{base}/full-ppl"] = f"{math.exp(d['nll']['drift']):.2f}"
        n[f"{base}/drift"] = f"{statistics.mean(r['drift'] for r in late):.2f}"
        n[f"{base}/ratio"] = f"{statistics.mean(r['inherited'] / r['injected'] for r in late if r['injected'] > 0):.1f}"
        n[f"{base}/cancel"] = f"{100 * statistics.mean(r['cancel'] for r in late):.0f}"


def collect() -> Numbers:
    runs = T.load_runs()
    n = Numbers()
    main_numbers(n, runs)
    alpha_profile_numbers(n, runs)
    seed_numbers(n, runs)
    zeroshot_numbers(n, runs)
    time_numbers(n)
    ablation_numbers(n, runs)
    table_numbers(n)
    calibration_numbers(n, runs)
    drift_numbers(n)
    grid_numbers(n)
    feasible_numbers(n)
    efficiency_numbers(n)
    moe_numbers(n, runs)
    moex_numbers(n, runs)
    generalization_numbers(n, runs)
    format_drift_numbers(n)
    return n


def render(n: Numbers) -> str:
    lines = [
        "% Autogenerated by visualize/tables/paper_numbers.py -- do not edit by hand.",
        "% Use \\qd{<key>}; an unknown key is a compile error. Key scheme: see the script.",
        "\\makeatletter",
        "\\providecommand\\qd[1]{\\@ifundefined{qd@#1}"
        "{\\PackageError{qdnumbers}{Unknown number key `#1'}{See numbers.tex}}"
        "{\\@nameuse{qd@#1}}}",
    ]
    lines += [f"\\@namedef{{qd@{k}}}{{{v}}}" for k, v in sorted(n.values.items())]
    lines.append("\\makeatother")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="print key = value and exit")
    args = parser.parse_args()
    n = collect()
    if args.list:
        for key, value in sorted(n.values.items()):
            print(f"{key} = {value}")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(n), encoding="utf-8")
    print(f"wrote {OUT.relative_to(T.ROOT)} ({len(n.values)} numbers)")


if __name__ == "__main__":
    main()
