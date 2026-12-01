# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Calibrated ModelOpt NVFP4 expert shards for Inkling2."""

import torch


def _expert_scale_vectors(sources, prefixes):
    vectors = ([], [], [], [])
    for prefix in prefixes:
        scales = {}
        for projection in ("up_proj", "gate_proj", "down_proj"):
            for suffix in ("weight_scale_2", "input_scale"):
                name = f"{prefix}.{projection}.{suffix}"
                if name not in sources:
                    raise ValueError(f"{name} is required for calibrated NVFP4 activations")
                value = sources[name]
                if (value.device.type != "cpu" or value.dtype != torch.float32
                        or value.numel() != 1 or not bool((torch.isfinite(value) & (value > 0)).all())):
                    raise ValueError(f"{name} requires a positive finite CPU FP32 scalar")
                scales[projection, suffix] = value.item()
        for suffix in ("weight_scale_2", "input_scale"):
            if scales["up_proj", suffix] != scales["gate_proj", suffix]:
                raise ValueError(f"{prefix}: fused gate/up {suffix} must be identical")
        for values, key in zip(vectors, (("up_proj", "weight_scale_2"), ("down_proj", "weight_scale_2"),
                                        ("up_proj", "input_scale"), ("down_proj", "input_scale")), strict=True):
            values.append(scales[key])
    result = tuple(torch.tensor(values, dtype=torch.float32) for values in vectors)
    if not bool((result[2] == result[2][0]).all()):
        raise ValueError("Inkling2 routed experts require one shared input activation scale per layer")
    result = (*result[:2], result[2].reciprocal(), result[3].reciprocal())
    if any(not bool(torch.isfinite(value).all()) for value in result):
        raise ValueError("Inkling2 expert activation reciprocal scales must remain finite in FP32")
    return result


DEFAULT_PREFILL_A16_MAX_TOKENS = 64
# On SM121 (NVIDIA GB10 / DGX Spark), Inkling 2 Small prefill capacities up to 2048 tokens
# average at most 42.7 tokens per expert (384 routed experts, top_k=8, under one M=64 tile)
# and remain weight-bandwidth bound, so running W4A16 avoids static-calibrated W4A4 activation
# quantization error and A4 atomic reduction variance while keeping the W4A16 workspace (186 MiB)
# inside the existing W4A4 8192-token workspace (224 MiB) with zero additional device memory.
SM121_PREFILL_A16_MAX_TOKENS = 2048
PREFILL_A16_MAX_TOKENS = SM121_PREFILL_A16_MAX_TOKENS


def default_prefill_a16_max_tokens(device=None) -> int:
    """Return the default prefill W4A16 token cutoff for the target CUDA device.

    SM121 (GB10) defaults to 2048 tokens; compute-bound architectures (e.g., SM120 / GB202)
    and non-CUDA callers retain the existing 64-token default unchanged.
    """
    if device is not None and torch.cuda.is_available():
        target = torch.device(device)
        if target.type == "cuda" and torch.cuda.get_device_capability(target) == (12, 1):
            return SM121_PREFILL_A16_MAX_TOKENS
    return DEFAULT_PREFILL_A16_MAX_TOKENS


def load_experts(loader, layer_index, *, shard, a16_max_tokens=None, scale_compression=None, scale_scratch=None):
    """Load one layer's routed experts in its checkpoint precision and layout."""
    if f"model.llm.layers.{layer_index}.mlp.experts.w13_weight" in loader._sources:
        from .mini_experts import load_experts as load_mini_experts
        return load_mini_experts(loader, layer_index, shard=shard)
    if type(layer_index) is not int or not 0 <= layer_index < 48:
        raise ValueError("Inkling2 expert layer index must be in [0, 48)")
    if a16_max_tokens is None:
        a16_max_tokens = default_prefill_a16_max_tokens(getattr(loader, "device", None))
    prefixes = tuple(f"model.language_model.layers.{layer_index}.mlp.experts.{expert}" for expert in range(384))
    return loader.load_fp4_experts(
        prefixes, hidden_size=4608, intermediate_size=2304,
        intermediate_range=shard.partition(2304, alignment=64),
        format="nvfp4", activation_mode="a4", activation="situ", w13_layout="w13",
        a16_max_tokens=a16_max_tokens,
        scale_compression=scale_compression,
        scale_scratch=scale_scratch,
        scale_vectors=_expert_scale_vectors(loader._sources, prefixes),
        input_scale_name="input_scale",
    )
