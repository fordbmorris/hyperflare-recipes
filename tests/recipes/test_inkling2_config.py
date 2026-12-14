# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Small's preparation identity and strict checkpoint validation."""

import hashlib
import json
from pathlib import Path

import pytest

from hyperflare_recipes.recipes.inkling2.bootstrap import (
    preparation_identity,
    preparation_identity_payload,
)
from hyperflare_recipes.recipes.inkling2.config import ModelConfig, TextConfig


@pytest.fixture
def small():
    return json.loads((Path(__file__).parent / "fixtures/inkling2_small_nvfp4_config.json").read_text())


def test_small_preparation_identity(small):
    model = ModelConfig.from_dict(small)
    assert type(model.text) is TextConfig
    assert model.text.cache_config is model.text
    headers = ["00" * 32]
    payload = preparation_identity_payload(model, headers, world_size=4, decoder_layers=48)
    assert payload["contract"] == "inkling2.paged-text.v2"
    base_digest = preparation_identity(model, headers, world_size=4, decoder_layers=48)
    assert base_digest == hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()

    # Every preparation option that changes weights or execution graphs must mutate the identity.
    variants = (
        dict(draft_head_quantization="nvfp4"),
        dict(draft_body_quantization="mxfp8"),
        dict(markov_head_quantization="fp8"),
        dict(online_mxfp8=True, online_mxfp8_scope="all"),
        dict(online_mxfp8=True, online_mxfp8_scope="with-vocabulary-head"),
        dict(expert_scale_compression="csf"),
        dict(row_shard_prefill=True),
    )
    digests = {base_digest}
    for kwargs in variants:
        digest = preparation_identity(model, headers, world_size=4, decoder_layers=48, **kwargs)
        assert digest not in digests, f"identity collision for {kwargs}"
        digests.add(digest)


@pytest.mark.parametrize("flag", ["pre_norm_pre_affine", "final_norm_pre_affine"])
def test_small_requires_explicit_affine_flags(small, flag):
    del small["text_config"][flag]
    with pytest.raises(ValueError, match=flag):
        ModelConfig.from_dict(small)


def test_small_rejects_parameter_groups_without_nvfp4(small):
    small["quantization_config"] = {"model": {"parameter_groups": [{"tensors": ["weight"]}]}}
    with pytest.raises(ValueError, match="NVFP4"):
        ModelConfig.from_dict(small)


def test_small_does_not_load_mini_precision_sidecar(small, tmp_path):
    del small["quantization_config"]
    (tmp_path / "config.json").write_text(json.dumps(small))
    (tmp_path / "hf_quant_config.json").write_text('{"quant_algo": "NVFP4"}')
    with pytest.raises(ValueError, match="NVFP4"):
        ModelConfig.load(tmp_path)


def test_small_rejects_loop_geometry(small):
    small["text_config"]["loop_config"] = dict(core_start=6, core_end=18, num_passes=3, gate_rank=64)
    with pytest.raises(ValueError, match="unsupported fields: loop_config"):
        ModelConfig.from_dict(small)


def test_small_rejects_mini_expert_geometry(small):
    small["text_config"].update(hidden_size=2304, intermediate_size=1152, n_routed_experts=128)
    with pytest.raises(ValueError, match="geometry"):
        ModelConfig.from_dict(small)


@pytest.mark.parametrize(
    "qcfg",
    [
        {"quant_algo": "NVFP4"},
        {"quant_algo": "MXFP8"},
        {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.0.mlp.experts": {"quant_algo": "NVFP4"},
                "model.language_model.layers.40.mlp.experts": {"quant_algo": "MXFP8"},
            },
        },
        {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
    ],
)
def test_small_accepts_nvfp4_mxfp8_and_mixed_precision(small, qcfg):
    small["quantization_config"] = qcfg
    model = ModelConfig.from_dict(small)
    assert model.quantization["quant_algo"] == qcfg["quant_algo"]


@pytest.mark.parametrize(
    "qcfg,match",
    [
        ({"quant_algo": "FP8"}, "NVFP4, MXFP8, or MIXED_PRECISION"),
        ({"quant_algo": "MIXED_PRECISION", "quantized_layers": []}, "mapping"),
    ],
)
def test_small_rejects_unsupported_or_malformed_quant_algo(small, qcfg, match):
    small["quantization_config"] = qcfg
    with pytest.raises(ValueError, match=match):
        ModelConfig.from_dict(small)


def test_small_inspect_replacement_handles_csf_for_mxfp8_and_mixed(small, tmp_path):
    from hyperflare_recipes.parameters import ExpertScaleCompressionParameters, ParameterContext
    from hyperflare_recipes.recipes.inkling2.recipe import RECIPE, inspect_replacement
    from ignition.cli import UsageError

    base = RECIPE.checkpoints[0]
    assert "csf" in base.scale_compressed_device_bytes

    nvfp4_dir = tmp_path / "nvfp4"
    nvfp4_dir.mkdir()
    (nvfp4_dir / "config.json").write_text(json.dumps(small))
    assert inspect_replacement(nvfp4_dir, base) is None

    mxfp8_dir = tmp_path / "mxfp8"
    mxfp8_dir.mkdir()
    (mxfp8_dir / "config.json").write_text(json.dumps(dict(small, quantization_config={"quant_algo": "MXFP8"})))
    adjusted_mx = inspect_replacement(mxfp8_dir, base)
    assert adjusted_mx is not None
    assert dict(adjusted_mx.scale_compressed_device_bytes) == {}
    with pytest.raises(UsageError, match="does not prepare this scale encoding"):
        ExpertScaleCompressionParameters(encoding="csf").validate(
            ParameterContext(checkpoint=adjusted_mx, recipe=RECIPE, world_size=4)
        )

    mixed_dir = tmp_path / "mixed_precision"
    mixed_dir.mkdir()
    (mixed_dir / "config.json").write_text(
        json.dumps(dict(small, quantization_config={"quant_algo": "MIXED_PRECISION"}))
    )
    adjusted_mixed = inspect_replacement(mixed_dir, base)
    assert adjusted_mixed is not None
    assert dict(adjusted_mixed.scale_compressed_device_bytes) == {"csf": base.device_bytes}
    ExpertScaleCompressionParameters(encoding="csf").validate(
        ParameterContext(checkpoint=adjusted_mixed, recipe=RECIPE, world_size=4)
    )


@pytest.mark.parametrize("algo", ("MXFP8", "MIXED_PRECISION"))
def test_inkling2_parallax_rejects_non_nvfp4_checkpoints(small, tmp_path, algo):
    import torch
    from hyperflare_recipes.recipes.inkling2_parallax.weights import load_inkling2_parallax_weights

    cfg = dict(small, quantization_config={"quant_algo": algo})
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="Inkling-2 Parallax requires an NVFP4 checkpoint"):
        load_inkling2_parallax_weights(tmp_path, torch.device("cpu"), parallax=None, storage=None)
