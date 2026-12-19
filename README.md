<div align="center">

# QDrift-JSQ-OBR

**A constrained mixture of reconstruction targets for joint sparsification and low-bit quantization of LLMs**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-%E2%89%A52.6-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUTLASS](https://img.shields.io/badge/CUTLASS-INT4%20sparse-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://github.com/NVIDIA/cutlass)
[![Training-free](https://img.shields.io/badge/training-free-success?style=flat-square)](#qdrift)

</div>

QDrift compresses decoder-only LLMs by pruning, quantization and closed-form error compensation,
all at once and without retraining. It builds on OBR's two-stage compensation and changes the
objective that compensation minimizes.

<p align="center">
  <img src="figs/png/results__regime_tradeoff__llama2-7b__ppl-and-memory.png" width="88%"
       alt="Perplexity and weight memory of LLaMA-2-7B under no compression, sparsification only, quantization only, and both"/>
  <br/>
  <sub><em>Pruning or 4-bit quantization alone costs little perplexity on LLaMA-2-7B, but combining
  them compounds the error, and the memory saving comes from the quantization. QDrift targets this
  joint regime.</em></sub>
</p>

OBR fits each layer to the input *drifted* by the already compressed prefix, so the drift it
inherits is never corrected. Correcting that drift fully (the asymmetric, GPTAQ-style target)
can make the model worse: at 70% sparsity it does so on all three models. QDrift instead minimizes a constrained mixture of two
targets:

$$
\min_{\hat W}\ \alpha\,\underbrace{\mathbb E\|\hat W\hat X - WX\|^2}_{\text{asymmetric}}
\;+\;(1-\alpha)\,\underbrace{\mathbb E\|\hat W\hat X - W\hat X\|^2}_{\text{OBR (symmetric)}},
\qquad \alpha\in[0,1].
$$

The mixture keeps OBR's Hessian and shifts each row's target, so OBR's solver, both of its stages,
GPTQ and the mask score all run unchanged. Setting $\alpha=0$ gives OBR exactly.

<p align="center">
  <img src="figs/png/method__qdrift_pipeline__all__overview.png" width="92%"
       alt="QDrift pipeline for one linear layer"/>
  <br/>
  <sub><em>How QDrift compresses one linear layer. Orange marks what QDrift changes; blue marks OBR's
  steps, which run unchanged.</em></sub>
</p>

The weights need no search (`--mix-rule auto`, the default). Each layer group's $\alpha$ is one
Gauss–Newton step, along the group's dense drift correction, of the KL divergence from the
full-precision model's output to the compressed model's output on held-out C4 and WikiText-2 train
text, clipped to $[0,1]$. A global constant $\alpha$ remains available (`--mix-rule grid`; $\alpha=0$
is OBR).

Calibration uses MGAA's mixed set (Li et al., [arXiv 2507.03294](https://arxiv.org/abs/2507.03294)):
WikiText-2 train and Alpaca, 128 sequences of 512 tokens from each (`--calib-data wt2-alpaca
--nsamples 256 --seqlen 512`; run names carry `c256x512wa`). WikiText-2 alone
(`--calib-data wikitext2`) is the calibration ablation.

A second, independent contribution is an **exact block-sequential selection of pairwise 4:8
masks**, the only sparse layout that INT4 sparse tensor cores execute. It costs the same as GPTQ.

## Highlights

WikiText-2 test perplexity (lower is better). Calibration is 128 × 1024 tokens from WikiText-2,
with a SparseGPT mask and GPTQ on the late half:

| Model | Setting | OBR | QDrift |
|---|---|---:|---:|
| LLaMA-2-7B | W4A4KV4, 70% unstructured\* | 35.18 | **20.74** (−41.1%) |
| LLaMA-2-7B | W2A16 g128, 50% unstructured\* | 30.55 | **9.41** (−69.2%) |
| LLaMA-2-7B | W4A4KV4, pairwise 4:8 (exact mask) | 18.63 | **14.21** (−23.7%) |
| LLaMA-3.1-8B | W4A4KV4, 70% unstructured | 59.98 | **40.47** (−32.5%) |
| LLaMA-3.1-8B | W2A16 g128, 50% unstructured | 22.59 | **15.20** (−32.7%) |
| LLaMA-2-13B | W4A4KV4, 70% unstructured | 23.50 | **17.57** (−25.2%) |
| LLaMA-2-13B | W2A16 g128, 50% unstructured | 11.01 | **7.97** (−27.6%) |

\* One of the three rows used to choose the depth schedule, with test results visible.

- **Mask.** On LLaMA-2-7B the exact pairwise mask alone lowers OBR's perplexity from 21.42 to
  18.63.
- **All settings.** QDrift has lower WikiText-2 perplexity than OBR in all 21 model and
  setting pairs (LLaMA-2-7B, LLaMA-3.1-8B, LLaMA-2-13B), and in every seed of the seed study
  (LLaMA-2-7B and LLaMA-3.1-8B).
- **Zero-shot.** Zero-shot accuracy does not follow perplexity. OBR has the higher six-task average
  in 16 of 21 settings: 6 of 7 on LLaMA-2-7B, 5 of 7 on LLaMA-3.1-8B and 5 of 7 on LLaMA-2-13B.
  QDrift is ahead on LLaMA-2-7B at W2A16 50%, on LLaMA-3.1-8B at W4A4KV4 60% and pairwise 4:8, and
  on LLaMA-2-13B at W4A4KV4 70% and W2A16 50%. Calibration and perplexity both
  use WikiText-2, so part of the gain may be specific to it; we did not test this.
- **Compression time.** QDrift takes 1.13–1.25× as long as OBR to compress, measured as paired
  runs on the same RTX 4090 server (LLaMA-2-7B W4A4KV4 70%: 60 vs 74 minutes).
- **Kernels.** On an RTX 4090, the pairwise 4:8 sparse INT4 GEMM is 1.14–1.34× faster than dense
  INT4 at prefill and 1.87–3.05× faster at decode.

<p align="center">
  <img src="figs/png/results__mixture_grid__llama2-7b__alpha-profiles.png" width="46%"
       alt="Validation perplexity relative to OBR against the asymmetric weight alpha"/>
  <img src="figs/png/results__mixture_grid__llama2-7b__ppl-vs-sparsity-w4a4.png" width="46%"
       alt="Perplexity against sparsity for OBR, the pure asymmetric target and QDrift"/>
  <br/>
  <sub><em>Left: in every swept setting a small asymmetric weight beats OBR (α = 0), and
  the range of α that does so shrinks as sparsity rises; the pure target (α = 1) is often worse. Right: across sparsity
  levels, QDrift stays below OBR, while the pure target crosses above it.</em></sub>
</p>

<details>
<summary><b>Full main table</b> (all 21 settings, three models)</summary>
<br/>
<p align="center">
  <img src="tables/png/main_results.png" width="92%" alt="Main results table"/>
</p>
</details>

The full tables are in [`tables/`](tables), and every number comes from
[`visualize/`](#reproducing-the-paper).

## Installation

```bash
git clone <this repository> && cd QDrift-JSQ-OBR
pip install -r requirements.txt        # torch>=2.6, transformers>=5, lm-eval, ...
```

**Models.** Models are listed in [`modelzoo/manifest.yaml`](modelzoo/manifest.yaml): LLaMA-2
7B/13B/70B and LLaMA-3/3.1 8B/70B. Weights are read from each entry's `local_path`.

**Kernels.** The INT4 kernels are optional and only needed for the benchmarks. They compile on
first use with `torch.utils.cpp_extension`.
- The W4A4 dense and sparse kernels need the CUTLASS headers, v3.6.0 or newer (3.5.x asserts on the
  INT4 value 7). Point `CUTLASS_INCLUDE` at a CUTLASS `include/` directory.
- W4A16 uses the bundled Marlin and Sparse-Marlin kernels.

## Quick start

Reproduce the headline row, OBR and QDrift on LLaMA-2-7B at W4A4KV4 with 70% sparsity:

```bash
scripts/reproduce.sh                   # extra flags pass through, e.g. --devices cuda:1 --zeroshot
```

Each run compresses one model, evaluates it and writes `results/v2/<run name>.json`. The JSON holds
the WikiText-2 test and validation perplexity, plus zero-shot accuracy if `--zeroshot` is given.
The general form is:

```bash
python -m main run --model llama2-7b \
  --criterion sparsegpt --structure unstructured --sparsity 0.7 \
  --w-bits 4 --a-bits 4 --kv-bits 4 --w-gran channel --grid midtread --range clip --quant gptq \
  --nsamples 128 --seqlen 1024 --seed 42 \
  --comp drift
```

## Command line

`python -m main` has three subcommands. The `scripts/` wrappers call them.

| Subcommand | What it does |
|---|---|
| `run` | Compress one joint checkpoint under its run name and evaluate PPL (and zero-shot). Used for every paper result. |
| `compress` | Write the four comparison checkpoints: dense, sparse, quant and joint (`scripts/compress.sh`). |
| `benchmark` | Accuracy and efficiency of those four checkpoints (`scripts/benchmark.sh`). |

The flags that matter most:

| Flag | Meaning |
|---|---|
| `--comp {none,obr,drift}` | Compensation objective. `drift` is the QDrift mixture. |
| `--mix-rule {auto,grid}` | `auto` (default for `drift`) sets each layer group's α by one Gauss–Newton step of the held-out KL to the full-precision model; run names end in `qdrift-auto`. `grid` uses one global α, named by it, e.g. `qdrift-a0.25` (grid search and ablations). |
| `--calib-data {wt2-alpaca,wikitext2}` | Calibration set: MGAA's WikiText-2 + Alpaca mix (default) or WikiText-2 only (ablation). |
| `--mix-asym α` | Constant drift weight (`--mix-rule grid`). `0` is OBR and `1` the pure asymmetric target. |
| `--mix-blocks A-B`, `--mix-modules {attn,mlp_in,mlp_out}` | With `--mix-rule grid`: apply the drift correction only to some layers, with OBR elsewhere (localization ablation). |
| `--structure {unstructured,2:4,4:8}`, `--sparsity` | Sparsity pattern and level. |
| `--pairwise-fraction f` | Share of 2:4 / 4:8 layers using the hardware pairwise layout. `1.0` = every layer, the only INT4-deployable choice. |
| `--mask-select {score,obs}` | N:M mask from the criterion score, or the exact block-sequential selection. |
| `--criterion {magnitude,wanda,sparsegpt}` | Pruning score. |
| `--w-bits`, `--a-bits`, `--kv-bits`, `--w-gran`, `--w-group-size`, `--grid` | Quantizer bit widths, granularity and grid (`midtread` / `midrise`). |
| `--quant {rtn,gptq}`, `--range {full,clip}` | Weight quantizer and range search. |
| `--comp-stages {1,2}` | `2` (default) is OBR's two-stage compensation. `1` keeps only the first stage (quantization-backend ablation). |
| `--nsamples`, `--seqlen`, `--seed` | WikiText-2 calibration set. |
| `--offload` | Compress block by block from host memory, e.g. LLaMA-2-13B on a 24 GB GPU. Bit-identical. |
| `--zeroshot`, `--eval-shard` | lm-eval zero-shot tasks, and sharding the evaluation model across GPUs. |

Run `python -m main <subcommand> --help` for the rest.

### Sparse layouts

| `--structure` | Mask | W4A4 kernel |
|---|---|---|
| `unstructured` | Global top-k per output row | Dense INT4 |
| `2:4`, `4:8` | Element-wise N:M in a `1 − f` share of layers, pairwise N:M in the least sensitive `f` share | Dense INT4, plus CUTLASS INT4 sparse for the pairwise layers |

INT4 sparse tensor cores execute only **pairwise 4:8**: in every 8 input channels, keep 2 of the
4 aligned channel pairs. Use `--structure 4:8 --pairwise-fraction 1.0` for a fully deployable
INT4 sparse model.

## Reproducing the paper

Everything the paper shows is generated from the result records. [`EXPPLAN.md`](EXPPLAN.md) lists
every run the paper needs and the command for each.

```bash
python visualize/tables/paper_tables.py    # tables/tex/*.tex · tables/pdf/*.pdf · tables/png/*.png
python visualize/tables/paper_numbers.py   # tables/tex/numbers.tex: \qd{<key>} for every number in the text
python visualize/plots/paper_figures.py    # figs/png/*.png · figs/pdf/*.pdf
```

- **Protocol.** WikiText-2 only: calibrate on train and report test at sequence length 2048. The
  grid search selects $\alpha$ on validation. The depth schedule was chosen on three
  LLaMA-2-7B settings (seed 42) with test results visible.
- **Determinism.** `figs/` and `tables/` are committed. An unchanged rebuild can change the bytes
  of a figure PDF without changing the figure; compare the PNGs.
- **Text numbers.** `numbers.tex` uses the same selection code as the tables, so the text and the
  tables cannot disagree. An unknown key is a LaTeX compile error.

## Checkpoints and benchmarks

`compress` writes four checkpoints per recipe, each named by its full recipe:

| Regime | Weights | Meaning |
|---|---|---|
| `dense` | fp16 | No pruning, no quantization |
| `sparse` | fp16 + mask | Pruning only |
| `quant` | intN | Quantization only |
| `joint` | intN + mask | Pruning + quantization |

`benchmark` loads each checkpoint once. It merges everything into
`results/benchmarks/<checkpoint>__<tasks>.json`:
- accuracy: WikiText-2 perplexity and zero-shot;
- efficiency: real-kernel prefill and decode latency, throughput and peak memory.

```bash
scripts/compress.sh --model llama2-7b --structure 4:8 --pairwise-fraction 1.0 --single
scripts/benchmark.sh --model llama2-7b --structure 4:8 --pairwise-fraction 1.0 --tasks all
```

`--engine inference` measures the graph-friendly runtime instead. It runs cuBLAS for dense, CUTLASS
sparse for sparse fp16, and Marlin / Sparse-Marlin for INT4 W4A16, and it requires
`--rotation none`. If structured sparse acceleration is unavailable, the sparse e2e measurements
are skipped and accuracy falls back to dense kernels (`--no-sparse-accel` forces this).

## Repository layout

```text
main.py                    single entry point: run / compress / benchmark
qdrift/
  compress/                recipes, run names, the layer-wise compression pipeline
  obr/                     OBR compensation, calibration streams, the QDrift mixture (drift.py)
  prune/                   pruning criteria, N:M and pairwise masks, exact mask selection
  quant/                   quantizers, scale search, GPTQ, packing
  quarot/, models/         Hadamard rotation and model loading
benchmark/                 evaluation, inference runtime, INT4 / Marlin / CUTLASS kernels
minitests/                 focused diagnostics (e.g. drift accumulation)
visualize/                 paper tables, text numbers and figures
tables/, figs/             generated paper artefacts (committed)
tests/                     unit tests (mixture, OBR identity, mask selection, activation quantizer)
scripts/                   shell launchers of main.py: compress.sh, benchmark.sh, reproduce.sh
tools/                     Python utilities on finished checkpoints and records: re-evaluation
                           (eval_checkpoint, kv_reeval, c4_backfill), model check, alpha schedules
```

## Tests

```bash
pytest tests/
```

The tests need PyTorch. `test_obr_identity.py` checks that $(0,0)$ reproduces OBR
exactly. `test_mixture.py` checks the mixture algebra and the localized mixture.

## Acknowledgements

Parts of this code are adapted from the following projects, under their Apache-2.0 licenses. The
source and commit are noted at the top of each adapted file.
- [OBR](https://github.com/csguoh/OBR): compensation.
- [QuaRot](https://github.com/spcl/QuaRot): rotation, Hadamard transforms, packing and the dense
  INT4 CUTLASS GEMM.
- [Sparse-Marlin](https://github.com/IST-DASLab/Sparse-Marlin): the Marlin and Sparse-Marlin
  kernels in `benchmark/kernels/marlin`, with their own
  [LICENSE](benchmark/kernels/marlin/LICENSE).

## License

QDrift is released under the [Apache License 2.0](LICENSE).
