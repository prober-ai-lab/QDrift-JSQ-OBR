# Experiment plan

This file lists every result the paper needs and the command that produces it. Run everything from
the repository root on branch `feat/auto-mgaa`. Each `python -m main run` compresses one model,
evaluates it, and writes `results/v2/<run name>.json`. The paper's tables, numbers and figures are
then generated from those records (see the end of [Main Results](#2-main-results)).

**Protocol, fixed for every run unless a row says otherwise**
- **Calibration:** QDrift calibrates on MGAA's mixed set (Li et al., arXiv 2507.03294): WikiText-2
  train and Alpaca, 128 sequences of 512 tokens from each, as in MGAA (`--calib-data wt2-alpaca
  --nsamples 256 --seqlen 512`, the default set; run names carry `c256x512wa`). The OBR baseline
  keeps its protocol, WikiText-2 alone, 128 sequences of 1024 tokens (`--calib-data wikitext2
  --nsamples 128 --seqlen 1024`, run names `c128x1024`). OBR on the mixed
  set and QDrift on WikiText-2 are the calibration ablation, which separates the calibration's
  effect from the objective's.
- **Pipeline:** SparseGPT mask, OBR's two-stage compensation, GPTQ on the late half, damping 0.01.
- **Evaluation:** WikiText-2 test perplexity (reported) and validation perplexity (for selection), at
  sequence length 2048. Zero-shot is the six-task average of PIQA, HellaSwag, ARC-e, ARC-c,
  WinoGrande and LAMBADA (lm-eval, batch 8).
- **Methods:** OBR is `--comp obr`, run name `seq`. QDrift is `--comp drift`, which uses
  `--mix-rule auto` by default, run name `qdrift-auto`. A constant weight is
  `--comp drift --mix-rule grid --mix-asym A`, run name `qdrift-aA`; `A = 0` is OBR, and the default
  `A = 1` (run name `qdrift`) is the pure asymmetric target.
- **Seeds:** 42 for every table; seeds 0, 1 and 42 only for LLaMA-2-7B at W4A4KV4 50 % (the seed
  study and the seed rows of the calibration ablation). The calibration seed alone
  moves OBR's zero-shot average by 0.2–1.7 points. Runs on the same calibration set are compared
  seed by seed, then averaged; QDrift (mixed set) against OBR (WikiText-2) compares the two seed
  means, with the standard error of both, since one seed draws different samples from each set.

## 1. Checkpoints

### Assets

| Asset | Where | Check |
|---|---|---|
| LLaMA-2-7B, LLaMA-3.1-8B, LLaMA-2-13B | `modelzoo/<model>` (see `modelzoo/manifest.yaml`) | loads with `transformers` |
| Alpaca, all 52002 rows of `tatsu-lab/alpaca`, the `text` field, one `{"text": ...}` per line | `data/calib/alpaca-train.jsonl` | sha256 `015b64348be9000e0352c528de14678f902e4a41601fddfc343dfd849a3b8d5c` |
| C4 slice, the first 2000 documents of `allenai/c4` `en` train (`auto`'s held-out text) | `data/calib/c4-en-slice.jsonl` | sha256 `8b50021ff6ab9b011514b19f03fc580db525c32c47e953db677d7fb9f0b89393` |
| WikiText-2, lm-eval task data | Hugging Face cache | `HF_DATASETS_OFFLINE=1` works |

The loaders refuse an Alpaca or C4 file whose sha256 differs.

### Settings

Every compression command is

```bash
python -m main run --model MODEL $SETTING \
  $CALIB --batch-size 16 --seed SEED --damping 0.01 \
  --comp {obr|drift} --devices cuda:0 [--offload] [--zeroshot]
```

with `$CALIB` = `--calib-data wt2-alpaca --nsamples 256 --seqlen 512` (mixed set) or
`--calib-data wikitext2 --nsamples 128 --seqlen 1024` (WikiText-2), and `$SETTING` one of

| Setting | `$SETTING` |
|---|---|
| W4A4KV4 50 % | `--w-bits 4 --w-gran channel --grid midtread --a-grid midtread --kv-grid midtread --range clip --quant gptq --a-bits 4 --a-gran token --kv-bits 4 --kv-gran token --sparsity 0.5 --structure unstructured --criterion sparsegpt --pairwise-fraction 0.4` |
| W4A4KV4 60 %, 70 % | the same with `--sparsity 0.6` or `0.7` |
| W4A4KV4 pairwise 4:8 | the same with `--sparsity 0.5 --structure 4:8 --pairwise-fraction 1 --mask-select obs` |
| W4A16 50 %, 70 % | the W4A4KV4 flags with `--a-bits 16 --kv-bits 16`, `--sparsity 0.5` or `0.7` |
| W2A16 g128 50 % | `--w-bits 2 --w-gran group --w-group-size 128 --grid midrise --a-grid midrise --kv-grid midrise --range clip --quant gptq --a-bits 16 --a-gran token --kv-bits 16 --kv-gran token --sparsity 0.5 --structure unstructured --criterion sparsegpt --pairwise-fraction 0.4` |

- **Large models:** LLaMA-3.1-8B and LLaMA-2-13B need `--offload` on a 24 GB GPU (bit-identical).
  For LLaMA-2-13B, add `--eval-shard` to evaluate on several GPUs, or compress with `--no-ppl` on one
  GPU and evaluate later, sharded: `python -m benchmark.eval.zeroshot_records records '<run name glob>'
  --ppl --shard` (perplexity and zero-shot, the same evaluation as `main run`).
- **`auto`:** runs on one device.
- **Keeping checkpoints:** the deployment benchmark reads the checkpoints in `checkpoints/v2/`, so
  do not pass `--drop-checkpoint` to the runs it needs.
- **W4A4KV4 vs W4A16:** at the same sparsity they compress to identical weights; activation and KV
  quantization act only at evaluation. Both are still run, as a consistency check.

### Checkpoints to produce

| Group | Models | Settings | Methods | Seeds | Runs |
|---|---|---|---|---|---|
| Main | LLaMA-2-7B, LLaMA-3.1-8B, LLaMA-2-13B | all seven | OBR (WikiText-2), QDrift (mixed set) | 42 | 42 |
| Seeds | LLaMA-2-7B | W4A4KV4 50 % | OBR (WikiText-2), QDrift (mixed set) | 0, 1 | 4 |

The ablation groups in Section 3 add their own runs.

## 2. Main Results

| Result | Paper item | Runs and command |
|---|---|---|
| WikiText-2 perplexity, OBR vs QDrift, 21 rows | main results table | the Main group of Section 1, seed 42 |
| Zero-shot, six tasks and average, 21 rows | zero-shot tables | add `--zeroshot` to the Main runs (batch 8, `--eval-shard` for LLaMA-2-13B), or later: `python -m benchmark.eval.zeroshot_records records '<run name glob>'` (add `--shard` for LLaMA-2-13B) |
| FP16 zero-shot reference, one per model | zero-shot tables (`results/fp16/<model>__zeroshot.json`) | `python -m benchmark.eval.zeroshot_records fp16 --model MODEL` (add `--shard` for LLaMA-2-13B) |
| Seed study, OBR vs QDrift, seeds 0/1/42, LLaMA-2-7B W4A4KV4 50 % | seed table | the Seeds group of Section 1 plus the seed-42 Main run; the two seed means and their standard errors |
| Compression time | compression-time table | one OBR and one QDrift run, at the same time on two idle GPUs of one server, for each of 7B/8B/13B at W4A4KV4 70 %, with `--results-dir results/v2_timing --no-ppl --drop-checkpoint`; the time is the record's `compress_s` |
| Deployment formats: memory, prefill and decode latency, throughput | deployment table and figure | `python -m benchmark.inference.formats --checkpoint checkpoints/v2/<run>.safetensors --format F --batch B --prefill 2048 --decode 24` for `F` in `fp16`, `w4a16-s50`, `w4a4-s50`, `w4a4-4to8p` and `B` in 1, 16, one model at a time on an idle GPU; known out of memory on 24 GB: FP16 LLaMA-2-13B, and W4A16 LLaMA-2-13B at batch 16 |
| Pairwise 4:8 INT4 GEMM vs dense INT4, LLaMA-2-7B shapes | GEMM table | `CUTLASS_INCLUDE=<cutlass>/include python -m benchmark.kernels.checks.w4a4_check --llama2-7b` on an idle GPU: q/o, gate/up and down-proj shapes at prefill R = 2048 and decode R = 32 rows, written to `results/benchmarks/gemm__llama2-7b.json` |

**Generate the paper artefacts** from the records:

```bash
python visualize/tables/paper_tables.py    # tables/tex, tables/pdf, tables/png
python visualize/tables/paper_numbers.py   # tables/tex/numbers.tex, the \qd{} macros of the text
python visualize/plots/paper_figures.py    # figs/png, figs/pdf
```

The main tables read OBR by its WikiText-2 names (`c128x1024`) and QDrift by its mixed-set names
(`c256x512wa`); the other two cells of the calibration ablation (OBR on the mixed set, QDrift on
WikiText-2) appear only in its table. A result
that is not measured yet prints as `--`. The one remaining typed-in number is `SPARSE_ONLY_PPL` in
`visualize/plots/regime_tradeoff.py`, the sparse-only perplexity of the regime figure.

## 3. Ablation

All ablations use LLaMA-2-7B, seed 42 unless stated, and the Section 1 command with the changes
below.

| Ablation | Paper item | Runs |
|---|---|---|
| Calibration set: MGAA vs WikiText-2 | calibration ablation, a method × calibration grid | OBR on the mixed set (`c256x512wa`) at the 21 Main rows, seed 42, and at LLaMA-2-7B W4A4KV4 50 %, seeds 0 and 1; QDrift with the WikiText-2 `$CALIB` (`c128x1024`) at the six LLaMA-2-7B settings of the Seeds study's model (W4A4KV4 50/60/70 %, pairwise 4:8, W4A16 50 %, W2A16 50 %), seed 42, and at W4A4KV4 50 %, seeds 0 and 1. Each method is compared with itself across calibration sets, and the two methods on each set |
| Constant α against `auto` | grid-search table, α-profile figure, ppl-vs-sparsity figure | `--comp drift --mix-rule grid --mix-asym A` for A in {0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75}, the seven LLaMA-2-7B settings; with OBR (α = 0) and the pure target (α = 1), each curve has nine points (0.2, 0.3, 0.4, 0.75 run last, after the main results and the other ablations); the grid point is chosen on validation perplexity |
| α sweep at W4A4KV4 70 % | α-sweep table | the grid at W4A4KV4 70 %: α ∈ {0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1} |
| Pure asymmetric target (α = 1) | first table of the paper, grid figures | `--comp drift --mix-rule grid` (run name `qdrift`): LLaMA-2-7B at all seven settings, LLaMA-3.1-8B and LLaMA-2-13B at W4A4KV4 70 % and W2A16 50 % |
| Localization of the pure target | localization table and figure | W4A4KV4 70 %, `--comp drift --mix-rule grid` with `--mix-blocks 0-3`, `0-7`, `0-11`, `0-15`, `8-31`, or `--mix-modules attn`, `mlp_in`, `mlp_out` (OBR elsewhere); OBR and α = 1 everywhere are the end points |
| Mask selection for pairwise 4:8 | mask-selection table | OBR with the score mask (pairwise 4:8 without `--mask-select obs`, run pattern `4to8p`), and OBR and QDrift with `--mask-select obs` (`4to8p-obs`, the Main runs) |
| Mask sources | mask-sources table | OBR and QDrift at W4A4KV4 70 % with `--criterion magnitude` or `--criterion wanda`, `--results-dir results/v2_tables`; the SparseGPT row is the Main run |
| Quantization backends | quantization-backend table | OBR and QDrift at W4A4KV4 70 % with `--comp-stages 1 --quant rtn` (`rtn_stage1`) or `--comp-stages 1` (`stage1`), `--results-dir results/v2_tables`; the two-stage row is the Main run |

## 4. Minitests

The minitests measure how drift behaves inside the model. They write to `results/minitests/`, and
`visualize/plots/paper_figures.py` draws the figures from those records. They calibrate on WikiText-2
(`make_calibration_chunks`' default), unlike the main runs.

| Minitest | Paper item | Command |
|---|---|---|
| Drift accumulation: input drift, inherited and injected error, and the share a linear update can cancel, on calibration and held-out tokens, for no compensation, OBR and the pure asymmetric target (QDrift at α = 1, the minitest's default; its `--alpha` is OBR's early/late column split, not the drift weight) | drift figures | `python minitests/drift_accumulation.py --comps none,obr,drift` (LLaMA-2-7B, W2A16 g128, 50 % sparsity); options in the script's docstring |
| Feasible drift correction: how much of the dense correction the mask's support keeps, and its optimal step on calibration and held-out tokens | feasible-correction appendix | `python minitests/feasible_correction.py --sparsity S` for S in 0.5, 0.6, 0.7, and `python minitests/feasible_correction.py --structure 4:8` |
| Unit tests | none (a correctness gate before any campaign) | `python -m pytest -q tests --ignore=tests/test_obr_identity.py` (the OBR-identity hashes depend on the machine) |
