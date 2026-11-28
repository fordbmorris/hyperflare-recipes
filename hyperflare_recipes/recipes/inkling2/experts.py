# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-driven NVFP4 and MXFP8 routed expert shards for Inkling2."""

import torch


def _layer_expert_format(sources, prefixes):
    """Detect whether one layer's routed experts store NVFP4 or MXFP8 weights."""
    weight_names = tuple(
        f"{prefix}.{projection}.weight"
        for prefix in prefixes for projection in ("up_proj", "gate_proj", "down_proj")
    )
    present = [name for name in weight_names if name in sources]
    if not present:
        return "nvfp4"
    if len(present) != len(weight_names):
        missing = next(name for name in weight_names if name not in sources)
        raise ValueError(f"{missing} is required for Inkling2 routed experts")
    formats = set()
    for name in weight_names:
        dtype = sources[name].dtype
        if dtype == torch.uint8:
            formats.add("nvfp4")
        elif dtype == torch.float8_e4m3fn:
            formats.add("mxfp8")
        else:
            raise ValueError(f"{name} has unsupported Inkling2 expert weight dtype {dtype}")
    if len(formats) != 1:
        raise ValueError("Inkling2 routed experts within one layer must share one weight format")
    return next(iter(formats))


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


# Maximum prefill token capacity that executes routed experts in W4A16 (BF16 activations)
# rather than static-calibrated W4A4 (FP4 activations). With 384 routed experts and top_k=8,
# capacities up to 2048 average at most 42.7 tokens per expert (under one M=64 tile), staying
# weight-bandwidth bound on SM121.
PREFILL_A16_MAX_TOKENS = 2048


def allocate_expert_scale_scratch(device, *, expert_count=384, shard):
    """Allocate shared E4M3 scale-expansion buffers for serial online-CSF routed layers."""
    from ignition.preparation.persistent import persistent_empty

    if type(expert_count) is not int or not 1 <= expert_count <= 384:
        raise ValueError("expert_count must be an integer in [1, 384]")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("expert scale scratch requires a CUDA device")
    first, last = shard.partition(2304, alignment=64)
    local = last - first
    return (
        persistent_empty(
            (expert_count, (2 * local + 127) // 128 * 128, (4608 // 16 + 3) // 4 * 4),
            dtype=torch.float8_e4m3fn, device=device,
        ),
        persistent_empty(
            (expert_count, (4608 + 127) // 128 * 128, (local // 16 + 3) // 4 * 4),
            dtype=torch.float8_e4m3fn, device=device,
        ),
    )


def load_experts(loader, layer_index, *, shard, a16_max_tokens=PREFILL_A16_MAX_TOKENS,
                 scale_compression=None, scale_scratch=None):
    """Load one layer's routed experts in its checkpoint precision and layout."""
    del a16_max_tokens
    if f"model.llm.layers.{layer_index}.mlp.experts.w13_weight" in loader._sources:
        from .mini_experts import load_experts as load_mini_experts
        return load_mini_experts(loader, layer_index, shard=shard)
    if type(layer_index) is not int or not 0 <= layer_index < 48:
        raise ValueError("Inkling2 expert layer index must be in [0, 48)")
    prefixes = tuple(f"model.language_model.layers.{layer_index}.mlp.experts.{expert}" for expert in range(384))
    extent = shard.partition(2304, alignment=64)
    if _layer_expert_format(loader._sources, prefixes) == "mxfp8":
        return loader.load_mxfp8_experts(
            prefixes, hidden_size=4608, intermediate_size=2304,
            intermediate_range=extent, activation="situ",
        )
    if scale_compression not in (None, "csf"):
        raise ValueError(f"Inkling2 expert scale compression must be None or 'csf', got {scale_compression!r}")
    scale_options = {}
    config = getattr(loader, "config", None)
    if config is not None:
        encoding = config.quantization.get("weight_scale_encoding")
        if encoding not in (None, "csf_32x2_v1", "csf"):
            raise ValueError(f"Inkling2 does not support expert scale encoding {encoding!r}")
        if encoding is not None and f"{prefixes[0]}.up_proj.weight_scale" not in loader._sources:
            scale_options["scale_encoding"] = encoding
    if scale_compression is not None:
        scale_options["scale_compression"] = scale_compression
        scale_options["scale_scratch"] = scale_scratch
    return loader.load_fp4_experts(
        prefixes, hidden_size=4608, intermediate_size=2304,
        intermediate_range=extent,
        format="nvfp4", activation_mode="a16", activation="situ", w13_layout="w13",
        a4_prefill=True, a16_max_tokens=0,
        scale_vectors=_expert_scale_vectors(loader._sources, prefixes),
        input_scale_name="input_scale",
        **scale_options,
    )
