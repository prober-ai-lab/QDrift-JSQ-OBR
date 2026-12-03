# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QDrift's objective: its drift term.

For one linear layer with weight ``W``, full-precision input ``x`` and the
input ``z`` of the partially compressed model, QDrift minimizes

    alpha E||W_hat z - W x||^2 + (1 - alpha) E||W_hat z - W z||^2

over the compressed weights.  Each row is the quadratic
``(w_hat - w*) H (w_hat - w*)^T + const`` with

    H  = E[z z^T],
    w* = w - alpha w D H^-1,   D = E[(z - x) z^T],

so OBR's solver applies unchanged with its own system ``H`` (damped) and the drift
term ``alpha W D``.  With ``alpha = 0`` there is no drift term at all, so the
solver runs OBR's own path (a zero drift term would reach the same optimum
through different floating-point arithmetic).  ``alpha = 0`` is OBR;
``alpha = 1`` is the pure asymmetric target.  See docs/qdrift.md.
"""

from __future__ import annotations

import torch

__all__ = [
    "correction",
    "drift_moments",
    "drift_weight",
    "weighted_drift",
]

# Working precision of ``auto``'s moments (float64 in tests).
MOMENT_DTYPE = torch.float32


def drift_weight(weight: torch.Tensor, hessian_diff: torch.Tensor) -> torch.Tensor:
    """Project a weight matrix through the (weighted) drift matrix."""
    return weight @ hessian_diff


def weighted_drift(hessian_diff: torch.Tensor | None, alpha: float) -> torch.Tensor | None:
    """The drift matrix weighted by the objective, ``alpha D``; None when
    ``alpha = 0`` (OBR, whose path then runs unchanged)."""
    if alpha <= 0.0:
        return None
    if hessian_diff is None:
        raise ValueError("the asymmetric term needs the drift matrix")
    return alpha * hessian_diff


@torch.no_grad()
def drift_moments(
    fp_input: torch.Tensor,
    compressed_input: torch.Tensor,
    device: str | torch.device,
    rows: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``H = E[z z^T]`` and the solver's drift ``D = E[(z - x) z^T]``, in
    ``MOMENT_DTYPE``."""
    total = int(fp_input.shape[0])
    width = int(fp_input.shape[-1])
    hessian = torch.zeros(width, width, device=device, dtype=MOMENT_DTYPE)
    drift = torch.zeros_like(hessian)
    for start in range(0, total, rows):
        end = min(start + rows, total)
        z = compressed_input[start:end].to(device=device, dtype=MOMENT_DTYPE)
        x = fp_input[start:end].to(device=device, dtype=MOMENT_DTYPE)
        hessian.add_(z.t() @ z)
        drift.add_((z - x).t() @ z)
        del z, x
    scale = max(total, 1)
    return hessian.div_(scale), drift.div_(scale)


def _solve_right(system: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """``matrix @ system^-1`` for a symmetric positive definite ``system``."""
    factor = torch.linalg.cholesky(system)
    return torch.cholesky_solve(matrix.t().contiguous(), factor).t()


def correction(weight: torch.Tensor, drift: torch.Tensor, system: torch.Tensor) -> torch.Tensor:
    """The dense drift correction ``delta = -W D H_mu^-1``: the
    solver's target is ``w + alpha delta`` row by row."""
    return -_solve_right(system, weight @ drift)
