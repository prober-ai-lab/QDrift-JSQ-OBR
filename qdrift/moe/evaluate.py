# Copyright (c) 2026 QDrift Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluate MoE checkpoints: the dense models' PPL and zero-shot protocol.

The checkpoint's packed codes are dequantized with the dense evaluation's own reader
(``make_layer_case`` + ``dequantize_checkpoint_weight``) into the rotated-basis weights;
activations are quantized at every compressed input with the deployed per-token
quantizer (``qdrift.moe.qwen4.fake_quant``).  The model is spread over several GPUs.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from benchmark.eval.runtime import _unpack_mask, make_layer_case
from benchmark.kernels.lib.int8_linear import dequantize_checkpoint_weight
from qdrift.compress.recipe import CompressionRecipe
from qdrift.data.tokenizer import load_tokenizer
from qdrift.moe.qwen4 import (
    block_targets,
    mark_rotated,
    move_block,
    place_on_devices,
    rotate_block_,
    set_activation_bits,

)
from qdrift.moe.arch import load_moe, wrap_model

__all__ = ["dequantized_weight", "load_compressed_moe", "load_dense_moe"]


def dequantized_weight(config: dict, tensors: dict, name: str, device: str) -> torch.Tensor:
    """The weight the checkpoint stores for ``name`` (rotated basis, masked)."""
    recipe = CompressionRecipe.from_config(config)
    case = make_layer_case(config, tensors, name, device)
    granularity = recipe.weight.granularity
    group = int(granularity.group_size or case.in_features) if granularity.kind == "group" else case.in_features
    mask = _unpack_mask(case.mask, case.in_features) if case.mask is not None else None
    if case.scale_group_size == 1:  # compacted layouts expand to element-wise scales
        group, kind = 1, "group"
    else:
        kind = granularity.kind
    return dequantize_checkpoint_weight(
        recipe.weight.bits, recipe.weight.grid, case.packed, case.scales,
        (case.out_features, case.in_features), group, kind, mask,
    )


@torch.no_grad()
def load_compressed_moe(checkpoint: str | Path, devices: list[str], manifest_path: str = "modelzoo/manifest.yaml"):
    """Model, tokenizer and recipe of a compressed checkpoint, placed on ``devices``."""
    checkpoint = Path(checkpoint)
    config = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    recipe = CompressionRecipe.from_config(config)
    tensors = load_file(str(checkpoint))
    model = load_moe(recipe.model, manifest_path)
    wrap_model(model)
    loaded = 0
    for index, layer in enumerate(model.model.layers):
        groups = block_targets(index, layer)
        if groups["attn_in"][0].name not in config["layers"]:
            # A smoke checkpoint (QDRIFT_MOE_MAX_BLOCKS) leaves this block full precision.
            move_block(layer, devices[0])
            rotate_block_(layer)
            move_block(layer, "cpu")
            continue
        for targets in groups.values():
            for target in targets:
                target.set(dequantized_weight(config, tensors, target.name, devices[0]))
                loaded += 1
        mark_rotated(layer)
    if loaded != len(config["layers"]):
        raise ValueError(f"checkpoint has {len(config['layers'])} layers, the model {loaded}")
    del tensors
    set_activation_bits(model, recipe.activation.bits, recipe.activation.grid)
    for layer in model.model.layers:
        layer.mlp.grouped = True
    place_on_devices(model, devices)
    model.config.use_cache = False
    return model, load_tokenizer(recipe.model, manifest_path), recipe


@torch.no_grad()
def load_dense_moe(model_name: str, devices: list[str], manifest_path: str = "modelzoo/manifest.yaml"):
    """The uncompressed BF16 model on ``devices`` (the FP reference row)."""
    model = load_moe(model_name, manifest_path)
    if not hasattr(model.model, "hyper_connection_mixer"):
        # qdrift.moe.standard's DeepSeek-MoE block has no BF16 forward of its own: the
        # wrapped model, unrotated and without activation quantization, computes W x.
        wrap_model(model)
        for layer in model.model.layers:
            layer.mlp.grouped = True
    place_on_devices(model, devices)
    model.config.use_cache = False
    return model, load_tokenizer(model_name, manifest_path)
