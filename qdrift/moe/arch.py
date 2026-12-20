# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model-specific entry points of the MoE path: loading and wrapping.

Everything else (Hadamards, activation quantization, targets, offloading) is shared by
Qwen4-35B-A3B (:mod:`qdrift.moe.qwen4`) and the standard decoders of
:mod:`qdrift.moe.standard` (OLMoE-1B-7B, DeepSeek-MoE-16B).
"""

from __future__ import annotations

from pathlib import Path

from torch import nn

from qdrift.moe import qwen4, standard

__all__ = ["load_moe", "wrap_model"]


def load_moe(model_name: str, manifest_path: str | Path = "modelzoo/manifest.yaml") -> nn.Module:
    if model_name in standard.STANDARD_MODELS:
        return standard.load_moe(model_name, manifest_path)
    return qwen4.load_moe(model_name, manifest_path)


def wrap_model(model: nn.Module) -> None:
    if hasattr(model.model, "hyper_connection_mixer"):
        qwen4.wrap_model(model)
    else:
        standard.wrap_model(model)
