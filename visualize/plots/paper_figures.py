# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate every figure the paper uses, into ``figs/png/`` and ``figs/pdf/``.

A thin driver over the figure modules in this directory so the whole figure set
can be rebuilt with one command (the table counterpart is
``visualize/tables/paper_tables.py``).  Each figure is written twice,
``figs/png/<name>.png`` and ``figs/pdf/<name>.pdf``, by ``style.save``.

    python visualize/plots/paper_figures.py           # build all
    python visualize/plots/paper_figures.py --only drift

Figure -> paper: teaser (Fig. 1) · pipeline (Fig. 2) · correction_map (Fig. 3)
· drift (App. A) · feasible (App. C) · pairwise · alpha_profiles · alpha_specificity
· drift_formats · quality_at_cost · moe_drift (App. P).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import style as S  # noqa: E402
import drift_accumulation as drift  # noqa: E402
import feasible_correction as feasible  # noqa: E402
import mixture_grid as grid  # noqa: E402
import pairwise_layout as pairwise  # noqa: E402
import qdrift_pipeline as pipeline  # noqa: E402
import deploy_formats as deploy  # noqa: E402
import alpha_specificity as specificity  # noqa: E402
import drift_formats  # noqa: E402
import moe_drift_estimation as moe_drift  # noqa: E402


def build_drift() -> None:
    """Figures 2-4: the drift-accumulation figures (LLaMA-2-7B)."""
    argv = sys.argv
    sys.argv = ["paper_figures", "--model", "llama2-7b"]
    try:
        drift.main()
    except SystemExit as err:  # no drift minitest JSON yet
        print(f"skip drift figure: {err}")
    finally:
        sys.argv = argv


BUILDERS = {
    "teaser": grid.teaser,
    "pipeline": pipeline.main,
    "correction_map": grid.correction_map,
    "drift": build_drift,
    "feasible": lambda: feasible.feasible_figure("llama2-7b"),
    "pairwise": pairwise.main,
    "alpha_profiles": grid.alpha_profiles,
    "alpha_specificity": specificity.groups_figure,
    "drift_formats": drift_formats.formats_figure,
    "quality_at_cost": deploy.quality_at_cost,
    "moe_drift": moe_drift.heldout_figure,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="*", choices=list(BUILDERS), help="build a subset")
    args = parser.parse_args()
    S.setup()
    for name in args.only or list(BUILDERS):
        print(f"== {name} ==")
        BUILDERS[name]()


if __name__ == "__main__":
    main()
