# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""QDrift on the Mixture-of-Experts model Qwen4-35B-A3B (docs/moe-derivation.md)."""

MOE_MODELS = ("qwen4-35b-a3b",)


def is_moe(model: str) -> bool:
    """True for a model compressed and evaluated by ``qdrift.moe``."""
    return model in MOE_MODELS
