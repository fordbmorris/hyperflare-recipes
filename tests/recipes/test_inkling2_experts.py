# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inkling2 static expert calibration and tensor-parallel loading geometry."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig
from hyperflare_recipes.recipes.inkling2.decoder import expert_activation_mode
from hyperflare_recipes.recipes.inkling2.experts import (
    DEFAULT_PREFILL_A16_MAX_TOKENS,
    SM121_PREFILL_A16_MAX_TOKENS,
    _expert_scale_vectors,
    default_prefill_a16_max_tokens,
    load_experts,
)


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
    assert options["activation_mode"] == "a4" and options["activation"] == "situ"
    assert options["a16_max_tokens"] == DEFAULT_PREFILL_A16_MAX_TOKENS == 64
    assert [vector.tolist() for vector in options["scale_vectors"]] == [[.25] * 384] * 2 + [[2.] * 384] * 2


@pytest.mark.parametrize("capability,expected", [
    ((12, 1), SM121_PREFILL_A16_MAX_TOKENS),
    ((12, 0), DEFAULT_PREFILL_A16_MAX_TOKENS),
    ((10, 0), DEFAULT_PREFILL_A16_MAX_TOKENS),
    ((10, 3), DEFAULT_PREFILL_A16_MAX_TOKENS),
])
def test_default_prefill_a16_max_tokens_gates_2048_to_sm121(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert default_prefill_a16_max_tokens(torch.device("cuda:0")) == expected
    prefixes = tuple(f"model.language_model.layers.0.mlp.experts.{expert}" for expert in range(384))
    loader = SimpleNamespace(
        device=torch.device("cuda:0"),
        _sources=_sources(prefixes),
        load_fp4_experts=lambda names, **options: (names, options),
    )
    _, options = load_experts(loader, 0, shard=TensorParallelShard(0, 4))
    assert options["a16_max_tokens"] == expected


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
    ("decode", 8, 64, "a16"),
    ("verify", 128, 64, "a16"),
    ("prefill", 128, 2048, "a16"),
    ("prefill", 512, 2048, "a16"),
    ("prefill", 1024, 2048, "a16"),
    ("prefill", 2048, 2048, "a16"),
    ("prefill", 3072, 2048, "a4"),
    ("prefill", 8192, 2048, "a4"),
    ("prefill", 128, 64, "a4"),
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


def test_model_weights_load_forwards_a16_max_tokens(monkeypatch):
    from hyperflare_recipes.recipes.inkling2 import weights as inkling_weights

    seen = {}

    class _StubLoader(inkling_weights.InklingWeightLoader):
        def __init__(self, manifest, device, shard, **kwargs):
            seen["loader_kwargs"] = kwargs
            self.device = device
            self.shard = shard
            self.scale_scratch = ()
            self.config = SimpleNamespace(
                text=SimpleNamespace(layers=0, hidden=64, valid_vocabulary=64, loop=None),
                draft=None,
                vision=None,
            )

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load(self, name, **kwargs):
            return torch.zeros(64)

        def load_linear(self, *args, **kwargs):
            return torch.zeros(64, 64)

        def load_rows(self, *args, **kwargs):
            return torch.zeros(16, 64)

        def layer(self, index):
            return None

    monkeypatch.setattr(inkling_weights, "InklingWeightLoader", _StubLoader)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    manifest = SimpleNamespace(tensors={})
    with pytest.raises(ValueError, match="decoder layer count"):
        inkling_weights.ModelWeights.load(
            manifest, torch.device("cpu"), shard=TensorParallelShard(0, 4),
            layers=0, drafting=False, vision=False, a16_max_tokens=2048,
        )
    assert seen["loader_kwargs"]["a16_max_tokens"] == 2048
