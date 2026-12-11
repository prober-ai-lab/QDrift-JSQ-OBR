# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Quantization primitives: integer grids and the 4-bit floating-point block
formats MXFP4 and NVFP4.

Integer grids (``midtread``, ``midrise``) store a signed code ``c`` and
reconstruct ``(c + offset) * scale``.  The FP4 grids store each element as
FP4 E2M1 (magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6) times a per-block scale:

* ``mxfp4`` (OCP Microscaling): blocks of 32, the scale is a power of two
  (E8M0).
* ``nvfp4`` (NVIDIA): blocks of 16, the scale is an FP8 E4M3 number times one
  FP32 scale per tensor.

An FP4 code is the sign times the index of the E2M1 magnitude, an integer in
[-7, 7], so it packs into the same signed 4-bit container as INT4 codes.
"""

from __future__ import annotations

import torch

FP4_GRIDS = ("mxfp4", "nvfp4")
INT_GRIDS = ("midrise", "midtread")
GRIDS = INT_GRIDS + FP4_GRIDS
FP4_BLOCK = {"mxfp4": 32, "nvfp4": 16}
FP4_MAX = 6.0  # largest E2M1 magnitude
E4M3_MAX = 448.0  # largest FP8 E4M3 value
E4M3_MIN = 2.0**-9  # smallest positive (subnormal) FP8 E4M3 value
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Decision boundaries between neighbouring E2M1 magnitudes (round to nearest).
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def is_fp4(grid: str) -> bool:
    """True for the FP4 block formats."""
    return grid in FP4_GRIDS


def grid_limit(qparams: tuple[int, int, float], grid: str) -> float:
    """The largest reconstruction level in units of the scale."""
    if is_fp4(grid):
        return FP4_MAX
    _, qmax, offset = qparams
    return float(qmax + offset)


def e4m3_round(x: torch.Tensor) -> torch.Tensor:
    """Round positive values to FP8 E4M3 (round to nearest even), saturating
    at 448 and flushing to at least the smallest subnormal."""
    x = x.float().clamp(E4M3_MIN, E4M3_MAX)
    return x.to(torch.float8_e4m3fn).float().clamp_min(E4M3_MIN)


def fp4_scale(
    amax: torch.Tensor,
    grid: str,
    global_amax: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Block scale of an FP4 format for blocks with absolute maximum ``amax``.

    ``mxfp4``: the power of two ``2^ceil(log2(amax / 6))``, the smallest E8M0
    scale that represents the block maximum without clipping.  ``nvfp4``: the
    E4M3-rounded ``amax / 6`` relative to the FP32 second-level scale
    ``global_amax / (6 * 448)``, which maps the largest block scale of the
    tensor to the top of the E4M3 range.
    """
    amax = amax.float().clamp_min(1e-12)
    if grid == "mxfp4":
        return torch.exp2(torch.ceil(torch.log2(amax / FP4_MAX)))
    if grid == "nvfp4":
        if global_amax is None:
            raise ValueError("nvfp4 needs the tensor's absolute maximum")
        if not torch.is_tensor(global_amax):
            global_amax = torch.tensor(float(global_amax), device=amax.device)
        second = global_amax.float().clamp_min(1e-12) / (FP4_MAX * E4M3_MAX)
        return e4m3_round(amax / FP4_MAX / second) * second
    raise ValueError(f"{grid} is not an FP4 grid")


def _fp4_lut(device: torch.device) -> torch.Tensor:
    return torch.tensor(_E2M1, device=device, dtype=torch.float32)


def qrange(bits: int, grid: str) -> tuple[int, int, float]:
    """Return the signed code range and reconstruction-level offset."""
    if bits < 1:
        raise ValueError(f"bits must be positive, got {bits}")
    if is_fp4(grid):
        if bits != 4:
            raise ValueError(f"{grid} has 4-bit elements, got {bits} bits")
        return -7, 7, 0.0
    if grid not in INT_GRIDS:
        raise ValueError(f"unknown quantization grid {grid}")
    if grid == "midtread" and bits < 2:
        raise ValueError("mid-tread grid requires at least 2 bits")
    half = 2 ** (bits - 1)
    offset = 0.5 if grid == "midrise" else 0.0
    return -half, half - 1, offset


def quantize(
    x: torch.Tensor,
    scale: torch.Tensor,
    qparams: tuple[int, int, float],
    grid: str,
) -> torch.Tensor:
    """Quantize values to integer codes (FP4: signed E2M1 magnitude indices)."""
    qmin, qmax, _ = qparams
    if is_fp4(grid):
        bounds = torch.tensor(_E2M1_BOUNDS, device=x.device, dtype=torch.float32)
        index = torch.bucketize((x.float() / scale.float()).abs(), bounds)
        return (torch.sign(x).to(torch.int8) * index.to(torch.int8)).to(torch.int8)
    if grid == "midtread":
        return torch.round(x / scale).clamp(qmin, qmax).to(torch.int8)
    if grid == "midrise":
        level = torch.floor(x.abs() / scale)
        code = torch.sign(x) * level
        code = code - (x < 0).to(code.dtype)
        return code.clamp(qmin, qmax).to(torch.int8)
    raise ValueError(f"unknown quantization grid {grid}")


def dequantize(
    codes: torch.Tensor,
    scale: torch.Tensor,
    qparams: tuple[int, int, float],
    grid: str | None = None,
) -> torch.Tensor:
    """Reconstruct floating-point values from integer codes."""
    if grid is not None and is_fp4(grid):
        magnitude = _fp4_lut(codes.device)[codes.abs().long()]
        return torch.sign(codes).float() * magnitude * scale
    _, _, offset = qparams
    return (codes.float() + offset) * scale


def fake_quantize(
    x: torch.Tensor,
    scale: torch.Tensor,
    qparams: tuple[int, int, float],
    grid: str,
) -> torch.Tensor:
    """Quantize and immediately dequantize."""
    return dequantize(quantize(x, scale, qparams, grid), scale, qparams, grid)


def fp4_fake_quantize_rows(x: torch.Tensor, grid: str) -> torch.Tensor:
    """Dynamic FP4 quantize-dequantize of activations along the last axis.

    Each row (token) is cut into blocks of the format's size.  NVFP4's FP32
    second-level scale is taken per row, so the result does not depend on
    which other tokens share the batch.
    """
    block = FP4_BLOCK[grid]
    shape = x.shape
    width = shape[-1]
    if width % block:
        raise ValueError(f"{grid} needs a width divisible by {block}, got {width}")
    rows = x.float().reshape(-1, width // block, block)
    amax = rows.abs().amax(dim=-1, keepdim=True)
    row_amax = amax.amax(dim=1, keepdim=True) if grid == "nvfp4" else None
    scale = fp4_scale(amax, grid, row_amax)
    out = fake_quantize(rows, scale, qrange(4, grid), grid)
    return out.reshape(shape).to(x.dtype)
