# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inkling2 static expert calibration and tensor-parallel loading geometry."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.inkling2.decoder import expert_activation_mode
from hyperflare_recipes.recipes.inkling2.experts import PREFILL_A16_MAX_TOKENS, _expert_scale_vectors, load_experts


def _sources(prefixes):
    return {
        f"{prefix}.{projection}.{suffix}": torch.tensor(value)
        for prefix in prefixes for projection in ("up_proj", "gate_proj", "down_proj")
        for suffix, value in (("weight_scale_2", .25), ("input_scale", .5))
    }


@pytest.mark.parametrize("rank", range(4))
def test_expert_loading_declares_shared_a4_a16_owner_and_exact_tp_partition(rank):
    prefixes = tuple(f"model.language_model.layers.47.mlp.experts.{expert}" for expert in range(384))
    loader = SimpleNamespace(_sources=_sources(prefixes), load_fp4_experts=lambda names, **options: (names, options))
    names, options = load_experts(loader, 47, shard=TensorParallelShard(rank, 4))
    assert names == prefixes
    assert options["intermediate_range"] == (rank * 576, (rank + 1) * 576)
    assert options["hidden_size"] == 4608 and options["intermediate_size"] == 2304
    assert options["activation_mode"] == "a16" and options["activation"] == "situ"
    assert options["a4_prefill"] is True and options["a16_max_tokens"] == 0
    assert [vector.tolist() for vector in options["scale_vectors"]] == [[.25] * 384] * 2 + [[2.] * 384] * 2
    _, csf_options = load_experts(loader, 47, shard=TensorParallelShard(rank, 4),
                                  scale_compression="csf", scale_scratch=("s13", "s2"))
    assert csf_options["scale_compression"] == "csf"
    assert csf_options["scale_scratch"] == ("s13", "s2")
    with pytest.raises(ValueError, match="scale compression"):
        load_experts(loader, 47, shard=TensorParallelShard(rank, 4), scale_compression="zip")


@pytest.mark.parametrize("invalid", ("gate_weight", "gate_input", "shared_input", "zero", "nan", "dtype", "overflow"))
def test_expert_calibration_rejects_incompatible_static_scales(invalid):
    prefixes = ("expert0", "expert1")
    sources = _sources(prefixes)
    if invalid == "gate_weight":
        sources["expert0.gate_proj.weight_scale_2"] = torch.tensor(.125)
    elif invalid == "gate_input":
        sources["expert0.gate_proj.input_scale"] = torch.tensor(.25)
    elif invalid == "shared_input":
        for projection in ("gate_proj", "up_proj"):
            sources[f"expert1.{projection}.input_scale"] = torch.tensor(.25)
    elif invalid == "dtype":
        sources["expert0.down_proj.input_scale"] = torch.tensor(.5, dtype=torch.bfloat16)
    else:
        sources["expert0.down_proj.input_scale"] = torch.tensor({"zero": 0., "nan": float("nan"), "overflow": 1.e-40}[invalid])
    with pytest.raises(ValueError):
        _expert_scale_vectors(sources, prefixes)


@pytest.mark.parametrize("mode,tokens,cutoff,expected", [
    ("decode", 1, 2048, "a16"),
    ("decode", 8, 0, "a16"),
    ("verify", 128, 0, "a16"),
    ("prefill", 128, 2048, "a16"),
    ("prefill", 512, 2048, "a16"),
    ("prefill", 1024, 2048, "a16"),
    ("prefill", 2048, 2048, "a16"),
    ("prefill", 3072, 2048, "a4"),
    ("prefill", 8192, 2048, "a4"),
    ("prefill", 128, 0, "a4"),
])
def test_expert_activation_mode_honors_prefill_a16_cutoff(mode, tokens, cutoff, expected):
    assert expert_activation_mode(mode=mode, tokens=tokens, prefill_a16_max_tokens=cutoff) == expected


@pytest.mark.parametrize("bad", (-1, True, 128.0, "2048"))
def test_prefill_a16_cutoff_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="prefill_a16_max_tokens"):
        expert_activation_mode(mode="prefill", tokens=128, prefill_a16_max_tokens=bad)
    with pytest.raises(ValueError, match="prefill W4A16 token cutoff"):
        PreparationConfig(prefill_a16_max_tokens=bad)


@pytest.mark.parametrize("rank", range(4))
def test_expert_loading_autodetects_mxfp8_layers_from_checkpoint_dtypes(rank):
    prefixes = tuple(f"model.language_model.layers.40.mlp.experts.{expert}" for expert in range(384))
    sources = {
        f"{prefix}.{projection}.weight": torch.empty((1, 1), dtype=torch.float8_e4m3fn)
        for prefix in prefixes for projection in ("up_proj", "gate_proj", "down_proj")
    }
    loader = SimpleNamespace(
        _sources=sources,
        load_mxfp8_experts=lambda names, **options: ("mxfp8", names, options),
        load_fp4_experts=lambda names, **options: ("nvfp4", names, options),
    )
    kind, names, options = load_experts(loader, 40, shard=TensorParallelShard(rank, 4))
    assert kind == "mxfp8"
    assert names == prefixes
    assert options == dict(
        hidden_size=4608,
        intermediate_size=2304,
        intermediate_range=(rank * 576, (rank + 1) * 576),
        activation="situ",
    )


@pytest.mark.parametrize("bad_case", ("mixed_dtype", "unsupported_dtype", "missing_projection"))
def test_expert_format_detection_rejects_inconsistent_layers(bad_case):
    prefixes = tuple(f"model.language_model.layers.40.mlp.experts.{expert}" for expert in range(384))
    sources = {
        f"{prefix}.{projection}.weight": torch.empty((1, 1), dtype=torch.float8_e4m3fn)
        for prefix in prefixes for projection in ("up_proj", "gate_proj", "down_proj")
    }
    if bad_case == "mixed_dtype":
        sources[f"{prefixes[-1]}.down_proj.weight"] = torch.empty((1, 1), dtype=torch.uint8)
    elif bad_case == "unsupported_dtype":
        sources[f"{prefixes[0]}.up_proj.weight"] = torch.empty((1, 1), dtype=torch.bfloat16)
    else:
        del sources[f"{prefixes[-1]}.down_proj.weight"]
    loader = SimpleNamespace(_sources=sources)
    with pytest.raises(ValueError):
        load_experts(loader, 40, shard=TensorParallelShard(0, 4))

