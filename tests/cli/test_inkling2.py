# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling checkpoint resolution and declared preparation capacities."""

from dataclasses import replace
import json

import pytest

from ignition.cli import _parser, preparation
from hyperflare_recipes.recipes import ResolvedModel, resolve
from hyperflare_recipes.recipes.inkling2.recipe import RECIPE, MINI_RECIPE
from tests.cli.test_planning import derive, gpu


def test_mini_directory_resolves_loop_architecture(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop"}))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": MINI_RECIPE.checkpoints[0].stored_bytes}}))
    model = resolve(str(tmp_path))
    assert model.recipe is MINI_RECIPE
    assert model.recipe.tensor_parallel == (1,)
    assert model.recipe.speculation.draft_tokens == 7
    assert model.recipe.max_images == 4
    assert (model.recipe.max_concurrency, model.recipe.prefill_chunk,
            model.recipe.speculation.token_capacity) == (8, 8192, 64)


def test_small_directory_retains_its_recipe(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "architectures": ["Inkling2ForConditionalGeneration"], "model_type": "inkling2"}))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": RECIPE.checkpoints[0].stored_bytes}}))
    assert resolve(str(tmp_path)).recipe is RECIPE


def test_inkling_defaults_cover_tp4_seven_drafts_and_vision():
    assert RECIPE.tensor_parallel == (4,)
    assert (RECIPE.context, RECIPE.concurrency, RECIPE.prefill_chunk) == (1048576, 8, 4096)
    assert RECIPE.max_concurrency == 32
    assert (RECIPE.max_images, RECIPE.image_bytes) == (4, 32 << 20)
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    args = _parser().parse_args(["export", model.checkpoint.alias])
    speculation = preparation.speculation(args, model)
    assert (speculation.draft_tokens, speculation.token_capacity, speculation.graph_budget) == (7, 128, 64)
    assert speculation.packed_verification
    assert speculation.widths == tuple(range(1, 9))


def test_inkling_adapter_preserves_uncompiled_untuned_qualification(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    devices = tuple(gpu(i, 95) for i in range(4))
    plan = replace(derive(model=RECIPE, gpus=devices, selected=(0, 1, 2, 3), concurrency=8),
                   autotune_effort="off")
    captured = []
    configuration = bootstrap.PreparationConfig

    class ConfigurationCaptured(Exception):
        pass

    def capture_config(**kwargs):
        captured.append(configuration(**kwargs))
        raise ConfigurationCaptured

    monkeypatch.setattr(bootstrap, "PreparationConfig", capture_config)
    with pytest.raises(ConfigurationCaptured):
        RECIPE.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)
    config = captured.pop()
    assert config.devices == (0, 1, 2, 3)
    assert config.autotune_effort == "off"
    assert not config.compile_decoder
    assert config.context == 1048576
    assert config.max_active == 8
    assert config.drafting and config.vision
    assert config.speculative_widths == tuple(range(1, 9))
    assert config.speculative_token_capacity == 128
    assert config.speculative_graph_budget == 64


@pytest.mark.parametrize("draft_head", [None, "nvfp4", "mxfp8"])
@pytest.mark.parametrize("markov_head", [None, "nvfp4"])
def test_mini_proposal_head_quantization_plans_and_prepares(monkeypatch, tmp_path, draft_head, markov_head):
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    model = ResolvedModel(MINI_RECIPE, MINI_RECIPE.checkpoints[0])
    argv = ["export", model.checkpoint.alias]
    if draft_head is not None:
        argv += ["--draft-head-quantization", draft_head]
    if markov_head is not None:
        argv += ["--markov-head-quantization", markov_head]
    args = _parser().parse_args(argv)
    spec = preparation.speculation(args, model)
    plan = derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), concurrency=8, speculation=spec)
    assert plan.speculation.draft_head_quantization == draft_head
    assert plan.speculation.markov_head_quantization == markov_head

    captured = []
    configuration = bootstrap.PreparationConfig

    class ConfigurationCaptured(Exception):
        pass

    def capture_config(**kwargs):
        captured.append(configuration(**kwargs))
        raise ConfigurationCaptured

    monkeypatch.setattr(bootstrap, "PreparationConfig", capture_config)
    with pytest.raises(ConfigurationCaptured):
        MINI_RECIPE.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)
    config = captured.pop()
    assert config.draft_head_quantization == draft_head
    assert config.markov_head_quantization == markov_head


def test_mini_rejects_undeclared_proposal_head_quantization():
    from ignition.planning import UsageError
    from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig

    bad_markov = replace(MINI_RECIPE.speculation, markov_head_quantization="fp8")
    with pytest.raises(UsageError, match="markov-head-quantization"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), concurrency=8, speculation=bad_markov)
    small_bad_markov = replace(RECIPE.speculation, markov_head_quantization="nvfp4")
    with pytest.raises(UsageError, match="--markov-head-quantization nvfp4"):
        derive(model=RECIPE, gpus=tuple(gpu(i, 95) for i in range(4)), selected=(0, 1, 2, 3),
               concurrency=8, speculation=small_bad_markov)
    with pytest.raises(ValueError, match="requires drafting"):
        PreparationConfig(devices=(0,), drafting=False, draft_head_quantization="nvfp4")
    with pytest.raises(ValueError, match="requires drafting"):
        PreparationConfig(devices=(0,), drafting=False, markov_head_quantization="nvfp4")
    with pytest.raises(ValueError, match="positive draft depth"):
        PreparationConfig(devices=(0, 1, 2, 3), speculative_widths=(1,), markov_head_quantization="fp8")


def test_inkling_declares_quantized_proposal_heads_with_checkpoint_precision_as_default():
    assert RECIPE.draft_head_quantizations == ("nvfp4", "mxfp8")
    assert RECIPE.markov_head_quantizations == ("fp8",)
    assert RECIPE.speculation.draft_head_quantization is None
    assert RECIPE.speculation.markov_head_quantization is None
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    args = _parser().parse_args(["export", model.checkpoint.alias, "--draft-head-quantization", "nvfp4",
                                 "--markov-head-quantization", "fp8"])
    speculation = preparation.speculation(args, model)
    assert (speculation.draft_head_quantization, speculation.markov_head_quantization) == ("nvfp4", "fp8")
    assert speculation.draft_tokens == 7


@pytest.mark.parametrize("draft_head,markov_head", [(None, None), ("nvfp4", "fp8"), ("mxfp8", None), (None, "fp8")])
def test_inkling_adapter_passes_proposal_head_formats_to_preparation(monkeypatch, tmp_path, draft_head, markov_head):
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    devices = tuple(gpu(i, 95) for i in range(4))
    speculation = replace(RECIPE.speculation, draft_head_quantization=draft_head,
                          markov_head_quantization=markov_head)
    plan = derive(model=RECIPE, gpus=devices, selected=(0, 1, 2, 3), concurrency=8, speculation=speculation)
    captured = []
    configuration = bootstrap.PreparationConfig

    class ConfigurationCaptured(Exception):
        pass

    def capture_config(**kwargs):
        captured.append(configuration(**kwargs))
        raise ConfigurationCaptured

    monkeypatch.setattr(bootstrap, "PreparationConfig", capture_config)
    with pytest.raises(ConfigurationCaptured):
        RECIPE.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)
    config = captured.pop()
    assert (config.draft_head_quantization, config.markov_head_quantization) == (draft_head, markov_head)


@pytest.mark.parametrize("arguments,message", [
    (dict(draft_head_quantization="fp8"), "draft head quantization"),
    (dict(markov_head_quantization="mxfp8"), "Markov head quantization"),
    (dict(draft_head_quantization="nvfp4", drafting=False), "positive draft depth"),
    (dict(markov_head_quantization="fp8", speculative_widths=(1,)), "positive draft depth"),
    (dict(online_mxfp8="dspark"), "online MXFP8 conversion must be a boolean"),
    (dict(online_mxfp8_scope="dspark"), "requires online MXFP8"),
    (dict(online_mxfp8_scope="dspark-and-vocabulary-head"), "requires online MXFP8"),
    (dict(online_mxfp8_scope="with-vocabulary-head"), "requires online MXFP8"),
    (dict(online_mxfp8=True, online_mxfp8_scope="kda-input"), "dspark, dspark-and-vocabulary-head, all, or with-vocabulary-head"),
    (dict(online_mxfp8=True, online_mxfp8_scope="dspark", drafting=False), "positive draft depth"),
    (dict(online_mxfp8=True, online_mxfp8_scope="dspark", speculative_widths=(1,)), "positive draft depth"),
    (dict(vocabulary_parallel_sampling="yes"), "must be a boolean"),
    (dict(devices=(0,), vocabulary_parallel_sampling=True), "requires tensor parallelism"),
    (dict(vocabulary_parallel_sampling=True, drafting=False), "positive learned draft depth"),
    (dict(vocabulary_parallel_sampling=True, speculative_widths=(1,)), "positive learned draft depth"),
    (dict(vocabulary_parallel_sampling=True, markov_head_quantization="nvfp4"), "BF16 or row-scaled FP8"),
])
def test_inkling_preparation_config_validates_proposal_head_formats(arguments, message):
    from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig

    with pytest.raises(ValueError, match=message):
        PreparationConfig(**arguments)


@pytest.mark.parametrize("online,scope,expected_scope,expected_flags", [
    (False, None, "all", (False, False, False)),
    (True, None, "dspark", (True, False, False)),
    (True, "dspark", "dspark", (True, False, False)),
    (True, "dspark-and-vocabulary-head", "dspark-and-vocabulary-head", (True, False, True)),
    (True, "all", "all", (True, True, False)),
    (True, "with-vocabulary-head", "with-vocabulary-head", (True, True, True)),
])
def test_inkling_online_mxfp8_scopes_reach_plan_and_preparation(monkeypatch, tmp_path, online, scope, expected_scope, expected_flags):
    from types import SimpleNamespace
    from google.protobuf import json_format
    from ignition import planning
    from ignition.preparation import rebuild_manifest
    from ignition.preparation import runtime_core_pb2 as proto
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    assert RECIPE.online_mxfp8
    assert (RECIPE.online_mxfp8_scope, RECIPE.online_mxfp8_scopes) == (
        "dspark", ("dspark", "dspark-and-vocabulary-head", "all", "with-vocabulary-head"),
    )
    assert not MINI_RECIPE.online_mxfp8
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    argv = ["export", model.checkpoint.alias,
            *(["--online-mxfp8"] if online else []),
            *(["--online-mxfp8-scope", scope] if scope is not None else [])]
    args = _parser().parse_args(argv)
    devices = tuple(gpu(i, 95) for i in range(4))
    plan = planning.plan(RECIPE, model.checkpoint, devices, selected=(0, 1, 2, 3), concurrency=8, reserve_bytes=0,
                         speculation=RECIPE.speculation, online_mxfp8=args.online_mxfp8,
                         online_mxfp8_scope=args.online_mxfp8_scope)
    assert plan.online_mxfp8 is online
    assert plan.online_mxfp8_scope == expected_scope
    assert plan.to_dict()["online_mxfp8"] is online
    assert plan.to_dict()["online_mxfp8_scope"] == expected_scope
    encoded = proto.RebuildManifest()
    json_format.ParseDict(rebuild_manifest.from_plan(SimpleNamespace(directory=None), plan, compiled_forwards=True),
                          encoded)
    assert encoded.online_mxfp8 is online and encoded.online_mxfp8_scope == expected_scope

    captured = []
    configuration = bootstrap.PreparationConfig

    class ConfigurationCaptured(Exception):
        pass

    def capture_config(**kwargs):
        captured.append(configuration(**kwargs))
        raise ConfigurationCaptured

    monkeypatch.setattr(bootstrap, "PreparationConfig", capture_config)
    with pytest.raises(ConfigurationCaptured):
        RECIPE.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)
    config = captured.pop()
    assert config.online_mxfp8 is online
    assert config.online_mxfp8_scope == expected_scope
    assert (config.mxfp8_dspark, config.mxfp8_attention, config.mxfp8_vocabulary_head) == expected_flags


@pytest.mark.parametrize("chunk,expected", [
    (256, ()),
    (512, (512,)),
    (4096, (4096,)),
    (8192, (8192,)),
])
def test_inkling_terminal_prefill_catalog_split(chunk, expected):
    from hyperflare_recipes.recipes.inkling2.bootstrap import _terminal_prefill_capacities
    from ignition.components.capacity import prefill_capacities

    caps = prefill_capacities(chunk)
    assert _terminal_prefill_capacities(caps, has_terminal_op=False) == ()
    assert _terminal_prefill_capacities(caps, has_terminal_op=True) == expected


def test_inkling_vocabulary_parallel_sampling_plans_and_prepares(monkeypatch, tmp_path):
    from ignition.planning import UsageError
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    assert RECIPE.vocabulary_parallel_world_sizes == (4,)
    assert MINI_RECIPE.vocabulary_parallel_world_sizes == ()
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    args = _parser().parse_args([
        "export", model.checkpoint.alias,
        "--vocabulary-parallel-sampling",
        "--draft-head-quantization", "nvfp4",
        "--markov-head-quantization", "fp8",
    ])
    spec = preparation.speculation(args, model)
    assert spec.vocabulary_parallel_sampling
    devices = tuple(gpu(i, 95) for i in range(4))
    plan = derive(model=RECIPE, gpus=devices, selected=(0, 1, 2, 3), concurrency=32, speculation=spec)
    assert plan.speculation.vocabulary_parallel_sampling
    assert plan.to_dict()["speculation"]["vocabulary_parallel_sampling"] is True

    captured = []
    configuration = bootstrap.PreparationConfig

    class ConfigurationCaptured(Exception):
        pass

    def capture_config(**kwargs):
        captured.append(configuration(**kwargs))
        raise ConfigurationCaptured

    monkeypatch.setattr(bootstrap, "PreparationConfig", capture_config)
    with pytest.raises(ConfigurationCaptured):
        RECIPE.prepare(tmp_path, plan, compile_forwards=False, kernel_cache=None, progress=None)
    config = captured.pop()
    assert config.vocabulary_parallel_sampling is True

    mini_spec = replace(MINI_RECIPE.speculation, vocabulary_parallel_sampling=True)
    with pytest.raises(UsageError, match="--vocabulary-parallel-sampling is not supported"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), concurrency=8, speculation=mini_spec)
