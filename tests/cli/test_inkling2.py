# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling checkpoint resolution and declared preparation capacities."""

from dataclasses import replace
import json

import pytest

from ignition.cli import parse_args, preparation
from ignition.parameters import SpeculationParameters
from hyperflare_recipes.parameters import DraftQuantizationParameters, OnlineMXFP8Parameters
from hyperflare_recipes.recipes import ResolvedModel, recipes, resolve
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
    args = parse_args(["export", model.checkpoint.alias], recipes=recipes())
    speculation = preparation.resolve_parameters(model, args).speculation
    assert (speculation.draft_tokens, speculation.token_capacity, speculation.graph_budget) == (7, 128, 64)
    assert speculation.packed_verification
    assert speculation.widths == tuple(range(1, 9))


def test_inkling_adapter_preserves_uncompiled_untuned_qualification(monkeypatch, tmp_path):
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    devices = tuple(gpu(i, 95) for i in range(4))
    plan = derive(model=RECIPE, gpus=devices, selected=(0, 1, 2, 3),
                  parameters=replace(RECIPE.parameters, max_concurrency=8, autotune_effort="off"))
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
    args = parse_args(argv, recipes=recipes())
    params = replace(preparation.resolve_parameters(model, args), max_concurrency=8)
    plan = derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=params)
    assert plan.parameters.draft_quantization.draft_head_quantization == draft_head
    assert plan.parameters.draft_quantization.markov_head_quantization == markov_head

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
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig

    bad_markov = replace(
        MINI_RECIPE.parameters,
        max_concurrency=8,
        draft_quantization=replace(MINI_RECIPE.parameters.draft_quantization, markov_head_quantization="fp8"),
    )
    with pytest.raises(UsageError, match="markov-head-quantization"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=bad_markov)
    small_bad_markov = replace(
        RECIPE.parameters,
        max_concurrency=8,
        draft_quantization=replace(RECIPE.parameters.draft_quantization, markov_head_quantization="nvfp4"),
    )
    with pytest.raises(UsageError, match="--markov-head-quantization nvfp4"):
        derive(model=RECIPE, gpus=tuple(gpu(i, 95) for i in range(4)), selected=(0, 1, 2, 3),
               parameters=small_bad_markov)
    with pytest.raises(ValueError, match="requires drafting"):
        PreparationConfig(
            devices=(0,),
            parameters=replace(
                MINI_RECIPE.parameters,
                speculation=None,
                draft_quantization=DraftQuantizationParameters(
                    draft_head_quantization="nvfp4",
                    draft_head_choices=("nvfp4", "mxfp8"),
                    markov_head_choices=("nvfp4",),
                ),
            ),
        )
    with pytest.raises(ValueError, match="requires drafting"):
        PreparationConfig(
            devices=(0,),
            parameters=replace(
                MINI_RECIPE.parameters,
                speculation=None,
                draft_quantization=DraftQuantizationParameters(
                    markov_head_quantization="nvfp4",
                    draft_head_choices=("nvfp4", "mxfp8"),
                    markov_head_choices=("nvfp4",),
                ),
            ),
        )
    with pytest.raises(ValueError, match="positive draft depth"):
        PreparationConfig(
            devices=(0, 1, 2, 3),
            parameters=replace(
                RECIPE.parameters,
                speculation=SpeculationParameters(draft_tokens=0, max_draft_tokens=7, token_capacity=128),
                draft_quantization=replace(RECIPE.parameters.draft_quantization, markov_head_quantization="fp8"),
            ),
        )


def test_inkling_declares_quantized_proposal_heads_with_checkpoint_precision_as_default():
    assert RECIPE.parameters.draft_quantization.draft_head_choices == ("nvfp4", "mxfp8")
    assert RECIPE.parameters.draft_quantization.markov_head_choices == ("fp8",)
    assert RECIPE.parameters.draft_quantization.draft_head_quantization is None
    assert RECIPE.parameters.draft_quantization.markov_head_quantization is None
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    args = parse_args(["export", model.checkpoint.alias, "--draft-head-quantization", "nvfp4",
                       "--markov-head-quantization", "fp8"], recipes=recipes())
    params = preparation.resolve_parameters(model, args)
    assert (params.draft_quantization.draft_head_quantization,
            params.draft_quantization.markov_head_quantization) == ("nvfp4", "fp8")
    assert params.speculation.draft_tokens == 7


@pytest.mark.parametrize("draft_head,markov_head", [(None, None), ("nvfp4", "fp8"), ("mxfp8", None), (None, "fp8")])
def test_inkling_adapter_passes_proposal_head_formats_to_preparation(monkeypatch, tmp_path, draft_head, markov_head):
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    devices = tuple(gpu(i, 95) for i in range(4))
    params = replace(
        RECIPE.parameters,
        max_concurrency=8,
        draft_quantization=replace(
            RECIPE.parameters.draft_quantization,
            draft_head_quantization=draft_head,
            markov_head_quantization=markov_head,
        ),
    )
    plan = derive(model=RECIPE, gpus=devices, selected=(0, 1, 2, 3), parameters=params)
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


@pytest.mark.parametrize("patch_kwargs,config_kwargs,message", [
    (dict(draft_quantization=DraftQuantizationParameters(draft_head_quantization="fp8", draft_head_choices=("nvfp4", "mxfp8"), markov_head_choices=("fp8",))), {}, "draft head quantization"),
    (dict(draft_quantization=DraftQuantizationParameters(markov_head_quantization="mxfp8", draft_head_choices=("nvfp4", "mxfp8"), markov_head_choices=("fp8",))), {}, "Markov head quantization"),
    (dict(speculation=None, draft_quantization=DraftQuantizationParameters(draft_head_quantization="nvfp4", draft_head_choices=("nvfp4", "mxfp8"), markov_head_choices=("fp8",))), {}, "positive draft depth"),
    (dict(speculation=SpeculationParameters(draft_tokens=0, max_draft_tokens=7, token_capacity=128), draft_quantization=DraftQuantizationParameters(markov_head_quantization="fp8", draft_head_choices=("nvfp4", "mxfp8"), markov_head_choices=("fp8",))), {}, "positive draft depth"),
    (dict(online_mxfp8=OnlineMXFP8Parameters(enabled="dspark", default_scope="dspark", supported_scopes=("dspark", "dspark-and-vocabulary-head", "all", "with-vocabulary-head"))), {}, "online MXFP8 conversion must be a boolean"),
    (dict(online_mxfp8=OnlineMXFP8Parameters(enabled=False, scope="dspark", default_scope="dspark", supported_scopes=("dspark", "dspark-and-vocabulary-head", "all", "with-vocabulary-head"))), {}, "requires online MXFP8"),
    (dict(online_mxfp8=OnlineMXFP8Parameters(enabled=False, scope="dspark-and-vocabulary-head", default_scope="dspark", supported_scopes=("dspark", "dspark-and-vocabulary-head", "all", "with-vocabulary-head"))), {}, "requires online MXFP8"),
    (dict(online_mxfp8=OnlineMXFP8Parameters(enabled=False, scope="with-vocabulary-head", default_scope="dspark", supported_scopes=("dspark", "dspark-and-vocabulary-head", "all", "with-vocabulary-head"))), {}, "requires online MXFP8"),
    (dict(online_mxfp8=OnlineMXFP8Parameters(enabled=True, scope="kda-input", default_scope="dspark", supported_scopes=("dspark", "dspark-and-vocabulary-head", "all", "with-vocabulary-head"))), {}, "dspark, dspark-and-vocabulary-head, all, or with-vocabulary-head"),
    (dict(speculation=None, online_mxfp8=OnlineMXFP8Parameters(enabled=True, scope="dspark", default_scope="dspark", supported_scopes=("dspark", "dspark-and-vocabulary-head", "all", "with-vocabulary-head"))), {}, "positive draft depth"),
    (dict(speculation=SpeculationParameters(draft_tokens=0, max_draft_tokens=7, token_capacity=128), online_mxfp8=OnlineMXFP8Parameters(enabled=True, scope="dspark", default_scope="dspark", supported_scopes=("dspark", "dspark-and-vocabulary-head", "all", "with-vocabulary-head"))), {}, "positive draft depth"),
    (dict(vocabulary_parallel_sampling="yes"), {}, "must be a boolean"),
    (dict(vocabulary_parallel_sampling=True), dict(devices=(0,)), "requires tensor parallelism"),
    (dict(vocabulary_parallel_sampling=True, speculation=None), {}, "positive learned draft depth"),
    (dict(vocabulary_parallel_sampling=True, speculation=SpeculationParameters(draft_tokens=0, max_draft_tokens=7, token_capacity=128)), {}, "positive learned draft depth"),
    (dict(vocabulary_parallel_sampling=True, draft_quantization=DraftQuantizationParameters(markov_head_quantization="nvfp4", draft_head_choices=("nvfp4", "mxfp8"), markov_head_choices=("fp8",))), {}, "BF16 or row-scaled FP8"),
])
def test_inkling_preparation_config_validates_proposal_head_formats(patch_kwargs, config_kwargs, message):
    from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig

    with pytest.raises(ValueError, match=message):
        PreparationConfig(parameters=replace(RECIPE.parameters, **patch_kwargs), **config_kwargs)


@pytest.mark.parametrize("online,scope,expected_scope,expected_flags", [
    (False, None, "all", (False, False, False)),
    (True, None, "dspark", (True, False, False)),
    (True, "dspark", "dspark", (True, False, False)),
    (True, "dspark-and-vocabulary-head", "dspark-and-vocabulary-head", (True, False, True)),
    (True, "all", "all", (True, True, False)),
    (True, "with-vocabulary-head", "with-vocabulary-head", (True, True, True)),
])
def test_inkling_online_mxfp8_scopes_reach_plan_and_preparation(monkeypatch, tmp_path, online, scope, expected_scope, expected_flags):
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    assert RECIPE.parameters.online_mxfp8 is not None
    assert (RECIPE.parameters.online_mxfp8.default_scope, RECIPE.parameters.online_mxfp8.supported_scopes) == (
        "dspark", ("dspark", "dspark-and-vocabulary-head", "all", "with-vocabulary-head"),
    )
    assert MINI_RECIPE.parameters.online_mxfp8 is None
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    argv = ["export", model.checkpoint.alias,
            *(["--online-mxfp8"] if online else []),
            *(["--online-mxfp8-scope", scope] if scope is not None else [])]
    args = parse_args(argv, recipes=recipes())
    params = replace(preparation.resolve_parameters(model, args), max_concurrency=8)
    devices = tuple(gpu(i, 95) for i in range(4))
    plan = derive(model=RECIPE, gpus=devices, selected=(0, 1, 2, 3), parameters=params)
    assert plan.parameters.online_mxfp8.enabled is online
    assert plan.parameters.online_mxfp8.effective_scope == expected_scope
    assert plan.to_dict()["online_mxfp8"] is online
    assert plan.to_dict()["online_mxfp8_scope"] == expected_scope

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
    from ignition.errors import UsageError
    from hyperflare_recipes.recipes.inkling2 import bootstrap

    assert RECIPE.parameters.vocabulary_parallel_world_sizes == (4,)
    assert MINI_RECIPE.parameters.vocabulary_parallel_world_sizes == ()
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0])
    args = parse_args([
        "export", model.checkpoint.alias,
        "--vocabulary-parallel-sampling",
        "--draft-head-quantization", "nvfp4",
        "--markov-head-quantization", "fp8",
    ], recipes=recipes())
    params = replace(preparation.resolve_parameters(model, args), max_concurrency=32)
    assert params.vocabulary_parallel_sampling
    devices = tuple(gpu(i, 95) for i in range(4))
    plan = derive(model=RECIPE, gpus=devices, selected=(0, 1, 2, 3), parameters=params)
    assert plan.parameters.vocabulary_parallel_sampling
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

    mini_params = replace(MINI_RECIPE.parameters, max_concurrency=8, vocabulary_parallel_sampling=True)
    with pytest.raises(UsageError, match="--vocabulary-parallel-sampling is not supported"):
        derive(model=MINI_RECIPE, gpus=(gpu(0, 95),), selected=(0,), parameters=mini_params)
