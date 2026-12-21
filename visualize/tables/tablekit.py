# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared loading and LaTeX/PDF saving for the paper tables.

Every table is written twice under one name: ``tables/tex/<name>.tex`` -- a booktabs
``tabular`` fragment that the paper ``\\input``s inside its own ``table`` float --
and ``tables/pdf/<name>.pdf`` -- the same fragment compiled standalone with
``pdflatex`` for preview and direct inclusion.  This mirrors the figure pipeline
in ``visualize/plots/style.py`` (``figs/png/<name>.png`` + ``figs/pdf/<name>.pdf``).

Numbers are pulled live from the v2 result records so a table never drifts from
the campaign.  QDrift is the ``--mix-rule auto`` run
(``qdrift-auto``, ``qdrift_of``).  The fixed-weight grid
(LLaMA-2-7B) is compared with it through ``select``, which picks the grid point
with the lowest WikiText-2 *validation* perplexity.  Every ``vs OBR`` delta is
computed on the reported *test* perplexity.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "tables"
# Cached result records.  QDRIFT_RESULTS points the generators at another copy of
# ``results/`` (e.g. the worktree that ran a campaign) without moving any record.
RESULTS = Path(os.environ.get("QDRIFT_RESULTS", ROOT / "results"))
RESULTS_V2 = RESULTS / "v2"
# Runs of the mask-source and quantization-backend tables.  They differ from the main
# runs in fields that load_runs does not key on, so they live in their own folder.
RESULTS_TABLES = RESULTS / "v2_tables"
# Paired OBR/QDrift compressions on otherwise idle GPUs, for compression time only.  Records
# are added after their logs have been checked for other load.  They have no perplexity
# and the same names as the main runs, so they live in their own folder.
RESULTS_TIMING = RESULTS / "v2_timing"

# Printed for a result that has not been measured yet.
PENDING = "???"
# Calibration of each side of the paper's comparison (``calib_key`` spelling): OBR keeps its
# own protocol, WikiText-2 alone at 128 x 1024; QDrift and every objective ablation (OBR's
# alpha = 0 point included) use MGAA's WikiText-2 + Alpaca set, 128 x 512 from each.
OBR_CALIB = "128x1024"
QD_CALIB = "256x512wa"
# Calibration seeds of the seed study; a mean is shown only when all of them are in.
SEEDS = (0, 1, 42)

TAG_RE = re.compile(r"^qdrift-a(?P<alpha>[0-9.]+)$")
# QDrift, with the per-layer mixture of --mix-rule auto (the default).
AUTO_TAG = "qdrift-auto"

# Display names for the bit-width tag of a setting.
BITS_LABEL = {"W4A4": "W4A4KV4", "W4A16": "W4A16", "W2A16": "W2A16 g128",
              "W4A4-mxfp4": "MXFP4 W4A4", "W4A4-nvfp4": "NVFP4 W4A4"}

_STANDALONE = r"""\documentclass[border=6pt]{standalone}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage[T1]{fontenc}
\begin{document}
%s
\end{document}
"""


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def alpha_of(tag: str | None) -> float | None:
    """The constant ``alpha`` of a calibration tag, or ``None`` if not a grid tag."""
    if tag == "seq":
        return 0.0
    if tag == "qdrift":
        return 1.0
    match = TAG_RE.match(tag or "")
    if match:
        return float(match["alpha"])
    return None


def calib_key(record: dict) -> str | None:
    """The calibration part of a record's key, spelled as in its run name:
    ``256x512wa`` for MGAA's WikiText-2 + Alpaca set, ``128x1024`` for WikiText-2 alone."""
    size = record.get("calib_size")
    dataset = ((record.get("config") or {}).get("calibration") or {}).get("dataset", "wikitext2")
    return f"{size}wa" if size and dataset == "wt2-alpaca" else size


def bits_key(record: dict) -> str:
    """``W4A4`` etc.; FP4 formats append theirs (``W4A4-nvfp4``) so they never mix
    with the integer rows of the same bit widths."""
    grid = (((record.get("config") or {}).get("weight") or {}).get("grid"))
    fmt = f"-{grid}" if grid in ("mxfp4", "nvfp4") else ""
    return f"W{record['wbits']}A{record['abits']}{fmt}"


# C4 validation PPL of runs evaluated before C4 joined the eval (tools/c4_backfill.py):
# results/c4/<run name>.json, merged into the record's ``ppl`` as ``c4``.
RESULTS_C4 = RESULTS / "c4"


def with_c4(record: dict) -> dict:
    """``record`` with ``ppl["c4"]`` from its backfill file when the record lacks it."""
    ppl = record.get("ppl") or {}
    if "c4" not in ppl and record.get("name"):
        path = RESULTS_C4 / f"{record['name']}.json"
        if path.exists():
            ppl["c4"] = json.loads(path.read_text(encoding="utf-8"))["ppl"]["c4"]
            record["ppl"] = ppl
    return record


def fp16_c4(model: str) -> float | None:
    """C4 PPL of the uncompressed model, or ``None``."""
    path = RESULTS_C4 / f"fp16_{model}.json"
    return json.loads(path.read_text(encoding="utf-8"))["ppl"]["c4"] if path.exists() else None


def c4_cell(record: dict | None, bold: bool = False) -> str:
    """C4 PPL or ``PENDING``."""
    if record is None or "c4" not in (record.get("ppl") or {}):
        return PENDING
    text = f"{record['ppl']['c4']:.2f}"
    return r"\textbf{%s}" % text if bold else text


def load_runs(folder: Path | str = RESULTS_V2) -> dict[tuple, dict[str, dict]]:
    """Group v2 records by ``(model, bits, pattern, calib)`` -> ``{tag: record}``,
    with ``calib`` from :func:`calib_key`.

    Only QDrift (``qdrift-auto``) and records on the constant-alpha grid (``seq``,
    ``qdrift``, ``qdrift-a*``) are kept; localization and diagnostic tags are
    dropped.  When several
    seeds of the same point exist they are stored under ``tag`` with a seed
    suffix (``tag@seed``) so callers can still find a single representative
    (seed 42) while seed studies see them all.
    """
    runs: dict[tuple, dict[str, dict]] = {}
    for path in sorted(Path(folder).glob("*.json")):
        record = with_c4(json.loads(path.read_text(encoding="utf-8")))
        ppl = record.get("ppl")
        tag = record.get("calibration")
        if not ppl or "wikitext2" not in ppl or (alpha_of(tag) is None and tag != AUTO_TAG):
            continue
        key = (
            record.get("model"),
            bits_key(record),
            record["pattern"],
            calib_key(record),
        )
        seed = record.get("seed", 42)
        store_tag = tag if seed == 42 else f"{tag}@{seed}"
        runs.setdefault(key, {})[store_tag] = record
    return runs


def compress_times(model: str, bits: str, pattern: str) -> tuple[float, float] | None:
    """``(OBR, QDrift)`` compression seconds of a timing pair, or ``None`` if one is missing."""
    times = {}
    for path in sorted(RESULTS_TIMING.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        key = (record["model"], f"W{record['wbits']}A{record['abits']}", record["pattern"])
        if key == (model, bits, pattern):
            times[record["calibration"]] = record["compress_s"]
    return (times["seq"], times[AUTO_TAG]) if {"seq", AUTO_TAG} <= times.keys() else None


def _val(record: dict) -> float:
    """Validation PPL, falling back to test when validation is absent."""
    ppl = record["ppl"]
    return ppl["wikitext2_val"] if ppl.get("wikitext2_val") is not None else ppl["wikitext2"]


def head_pair(runs: dict, model: str, bits: str, pattern: str) -> tuple[dict | None, dict | None]:
    """The paper's comparison at one setting, seed 42: OBR on its own calibration
    (``OBR_CALIB``) and QDrift on the mixed set (``QD_CALIB``); ``None`` where missing."""
    obr = runs.get((model, bits, pattern, OBR_CALIB), {}).get("seq")
    return obr, runs.get((model, bits, pattern, QD_CALIB), {}).get(AUTO_TAG)


def qdrift_of(tags: dict[str, dict]) -> dict | None:
    """QDrift's record (``auto``, seed 42), or ``None``."""
    return tags.get(AUTO_TAG)


def mean_alpha(record: dict) -> float | None:
    """Mean ``alpha`` over the compressed layers of a QDrift run, or ``None``
    when the record carries no per-layer weight."""
    mixes = [m["mix"] for m in (record.get("layers") or {}).values() if "mix" in m]
    if not mixes:
        return None
    return statistics.mean(m["alpha"] for m in mixes)


# Layer groups that share an input, and so one alpha_g (``--mix-rule auto``).
ALPHA_GROUPS = (("qkv", "q/k/v"), ("o", "attn. out"), ("gateup", "gate/up"), ("down", "down"))
_PROJ_GROUP = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
               "gate_proj": "gateup", "up_proj": "gateup", "down_proj": "down"}
_LAYER_RE = re.compile(r"layers\.(?P<block>\d+)\..*\.(?P<proj>\w+_proj)$")


def group_alphas(record: dict) -> dict[tuple[int, str], float] | None:
    """``{(block, group): alpha_g}`` of a QDrift run, one entry per layer group (the
    layers of a group share their weight), or ``None`` without per-layer weights."""
    out: dict[tuple[int, str], float] = {}
    for name, layer in (record.get("layers") or {}).items():
        match = _LAYER_RE.search(name)
        if match is None or "mix" not in layer:
            continue
        out.setdefault((int(match["block"]), _PROJ_GROUP[match["proj"]]), layer["mix"]["alpha"])
    return out or None


def grid_size(tags: dict[str, dict]) -> int:
    """Number of constant-alpha grid points (OBR included) evaluated at seed 42."""
    return sum(1 for t in tags if "@" not in t and t != AUTO_TAG)


def select(tags: dict[str, dict]) -> tuple[dict | None, dict | None, dict | None]:
    """Return ``(obr, pure, selected)`` records for one constant-alpha grid (seed 42
    only; QDrift's run is not a grid point).

    ``selected`` is the lowest-validation point; ties break toward the smaller
    alpha, so OBR wins a true tie.  This keeps the choice reproducible and never
    worse than OBR on the criterion.  ``pure`` is ``alpha = 1`` or ``None``.
    """
    seed42 = {t: r for t, r in tags.items() if "@" not in t and t != AUTO_TAG}
    obr = seed42.get("seq") or seed42.get("qdrift-a0")
    if obr is None:
        return None, None, None

    def rank(record: dict) -> tuple:
        alpha = alpha_of(record["calibration"]) or 0.0
        return (round(_val(record), 6), alpha)

    selected = min(seed42.values(), key=rank)
    return obr, seed42.get("qdrift"), selected


def seeds_of(tags: dict[str, dict], base_tag: str) -> list[float]:
    """Test PPLs of one calibration tag across every available seed."""
    out = []
    for tag, record in tags.items():
        if tag == base_tag or tag.startswith(f"{base_tag}@"):
            out.append(record["ppl"]["wikitext2"])
    return sorted(out)


# --------------------------------------------------------------------------- #
# Cell formatting
# --------------------------------------------------------------------------- #
def ppl_cell(record: dict | None) -> str:
    """``test (val)`` or ``PENDING``."""
    if record is None:
        return PENDING
    ppl = record["ppl"]
    val = ppl.get("wikitext2_val")
    return f"{ppl['wikitext2']:.2f} ({val:.2f})" if val is not None else f"{ppl['wikitext2']:.2f}"


def delta_vs_obr(record: dict, obr: dict) -> float:
    """Relative **test**-PPL change of ``record`` against OBR, in percent.

    Test-relative so the subscript is consistent with the headline test PPL in
    the cell; selection still happens on validation (noted in the caption).
    """
    return 100.0 * (record["ppl"]["wikitext2"] - obr["ppl"]["wikitext2"]) / obr["ppl"]["wikitext2"]


def qdrift_cell(record: dict, obr: dict, bold: bool = True) -> str:
    """``test (val)`` (bold when ``bold``) with the test-relative delta as a subscript.

    The delta is written in parentheses so it reads ``7.37 (7.47)`` with a
    small ``(-4.8%)`` subscript, and never looks detached from the number.
    """
    text = r"\textbf{%s}" % ppl_cell(record) if bold else ppl_cell(record)
    return r"%s$_{(%+.1f\%%)}$" % (text, delta_vs_obr(record, obr))


def mean_sd(values: list[float]) -> tuple[float, float]:
    """Mean and population standard deviation."""
    mean = statistics.mean(values)
    sd = statistics.pstdev(values) if len(values) > 1 else 0.0
    return mean, sd


# --------------------------------------------------------------------------- #
# LaTeX assembly and compilation
# --------------------------------------------------------------------------- #
def tabular(colspec: str, header: str, rows: list[str], groups: list[str] | None = None) -> str:
    """Assemble a booktabs ``tabular``.

    ``header`` and each ``rows`` entry are LaTeX row bodies without the trailing
    ``\\\\``.  ``groups`` inserts a ``\\midrule`` before each listed row body (by
    exact match) to separate blocks.
    """
    lines = [r"\begin{tabular}{%s}" % colspec, r"\toprule", header + r" \\", r"\midrule"]
    for row in rows:
        if groups and row in groups:
            lines.append(r"\midrule")
        lines.append(row + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def save_table(name: str, body: str) -> None:
    """Write the table three ways, like the figure pipeline plus the LaTeX source.

    ``tables/tex/<name>.tex`` -- booktabs fragment the paper ``\\input``s;
    ``tables/pdf/<name>.pdf`` -- standalone compile (vector, for inclusion);
    ``tables/png/<name>.png`` -- 300 dpi raster of that PDF, for preview.
    """
    TABLES.mkdir(parents=True, exist_ok=True)
    for sub in ("tex", "pdf", "png"):
        (TABLES / sub).mkdir(parents=True, exist_ok=True)
    tex = TABLES / "tex" / f"{name}.tex"
    tex.write_text(body.rstrip() + "\n", encoding="utf-8")
    pdf = TABLES / "pdf" / f"{name}.pdf"
    png = TABLES / "png" / f"{name}.png"

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / f"{name}.tex").write_text(_STANDALONE % body, encoding="utf-8")
        proc = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"],
            cwd=tmp,
            capture_output=True,
            text=True,
            # Fixed dates and IDs, so an unchanged table rebuilds to identical bytes.
            env={**os.environ, "SOURCE_DATE_EPOCH": "0", "FORCE_SOURCE_DATE": "1"},
        )
        built = tmp / f"{name}.pdf"
        if not built.exists():
            log = tmp / f"{name}.log"
            tail = (log.read_text(encoding="utf-8", errors="replace")[-1600:]
                    if log.exists() else proc.stdout[-1600:])
            raise SystemExit(f"pdflatex failed for {name}:\n{tail}")
        shutil.copy(built, pdf)

    _rasterize(pdf, png)
    outputs = f"{tex.relative_to(ROOT)}, {pdf.relative_to(ROOT)}"
    if png.exists():
        outputs += f" and {png.relative_to(ROOT)}"
    print(f"wrote {outputs}")


def _rasterize(pdf: Path, png: Path) -> None:
    """Render a single-page PDF to ``png`` at 300 dpi with pdftoppm.

    No-op with a warning if pdftoppm is not installed, so the .tex/.pdf still land.
    """
    if shutil.which("pdftoppm") is None:
        print(f"  (no pdftoppm; skipped {png.name})")
        return
    subprocess.run(
        ["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf), str(png.with_suffix(""))],
        check=True,
        capture_output=True,
    )
