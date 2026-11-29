# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GB10 CUDA verification for Inkling 2 online MXFP8 target attention, vocabulary head, and all 4 scopes."""

import os
from pathlib import Path

import pytest
import torch

from hyperflare_recipes.components.parallel import TensorParallelShard

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned SM120/SM121 GPU",
)


def _snapshot():
    snapshot = os.environ.get("FLARE_INKLING2_SNAPSHOT")
    if not snapshot:
        pytest.skip("requires FLARE_INKLING2_SNAPSHOT")
    return Path(snapshot)


def _expanded(weight):
    """The BF16 matrix an MXFP8 weight stores, in FP64."""
    from b12x.gemm._shared.wo_mxfp8 import dequantize_mxfp8_rows_torch, materialize_mxfp8_scale_rows

    rows = weight.weight
    return dequantize_mxfp8_rows_torch(rows.values, materialize_mxfp8_scale_rows(rows))[:, :weight.in_features].double()


@pytest.mark.parametrize("layer", [0, 5])
@pytest.mark.parametrize(
    "mode,tokens,compiled",
    [("decode", 1, False), ("decode", 4, True), ("verify", 8, False), ("prefill", 128, True)],
)
@torch.no_grad()
def test_checkpoint_attention_projects_with_stored_mxfp8_weights(layer, mode, tokens, compiled):
    """Online MXFP8 target attention stores fused input and output projections and multiplies BF16 activations."""
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.recipes.inkling2.attention import Columns, LayerCache, PreparedAttention
    from hyperflare_recipes.recipes.inkling2.config import ModelConfig
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry
    from hyperflare_recipes.recipes.inkling2.weights import InklingWeightLoader
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    snapshot = _snapshot()
    device = torch.device("cuda", 0)
    manifest = inspect_indexed_checkpoint(snapshot)
    config = ModelConfig.load(snapshot)
    loaded = []
    for online in (False, True):
        with InklingWeightLoader(
            manifest, device, shard=TensorParallelShard(0, 4), vision=False, online_mxfp8=online
        ) as loader:
            loaded.append(loader.load_attention(layer))
    checkpoint, weights = loaded
    for stored, original in zip(
        (*weights.projections, weights.output),
        (*checkpoint.projections, checkpoint.output),
        strict=True,
    ):
        assert isinstance(stored, MXFP8LinearWeight) and stored.weight.scale_rows is None
        expanded = _expanded(stored)
        assert expanded.shape == original.shape
        assert ((expanded - original.double()).norm() / original.double().norm()).item() < 0.035
    for field in (
        "query_clip_scale",
        "relative_clip_scale",
        "relative_projection",
        "relative_rows",
        "key_convolution",
        "value_convolution",
    ):
        torch.testing.assert_close(getattr(weights, field), getattr(checkpoint, field), rtol=0, atol=0)

    text = config.text.prefix(6)
    pool = ContinuationPool.allocate(text, RankGeometry.of(text, 4), 3, 4, device)
    m = Metadata.allocate(tokens, 1, 4, device)
    with RecordedPreparationSession(
        device=device,
        checkpoint="inkling2-checkpoint-attention-mxfp8",
        workload_schema="inkling2-checkpoint-attention",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        operation = PreparedAttention(
            layer,
            weights,
            text,
            LayerCache.of(pool, layer),
            m,
            mode=mode,
            tokens=tokens,
            session=session,
            workspace=arena,
            name="attention",
            tuning_page_count=4,
        )
        session.tune(show_progress=False)
        torch.manual_seed(layer)
        streams = tuple(torch.randn(tokens, text.hidden, device=device).bfloat16() for _ in weights.projections)
        m.set(
            torch.tensor([0], device=device),
            torch.tensor([tokens], dtype=torch.int32, device=device),
            torch.tensor([1], device=device),
            torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device),
            torch.zeros(1, tokens, dtype=torch.int64, device=device),
            torch.tensor([1], device=device),
        )

        def forward():
            return operation.attend(streams, m)

        if compiled:
            from ignition.preparation.compilation import compile_forward

            forward = compile_forward(forward)
        attended, partial, values = forward()

    def within_accumulation(actual, source, weight):
        exact, magnitude = source.double() @ weight.T, source.double().abs() @ weight.abs().T
        terms = source.shape[1]
        gamma = terms * 2**-24 / (1 - terms * 2**-24)
        return (((actual.double() - exact).abs() - gamma * magnitude - 2**-8 * exact.abs()).max() <= 0).item()

    columns = Columns.of(text.local(layer), 12, 2, 128, text.convolution_width)
    raw = {
        "gate": values["gate"].flatten(1),
        "sink": values["sink"],
        "key": values["key_raw"],
        "value": values["value_raw"],
    }
    checked = set()
    for stream, source, stored in zip(columns.streams, streams, weights.projections, strict=True):
        expanded, offset = _expanded(stored), 0
        for name, width in stream:
            if name in raw:
                assert within_accumulation(raw[name], source, expanded[offset : offset + width]), name
                checked.add(name)
            offset += width
    assert checked == set(raw)
    assert partial.dtype == torch.bfloat16
    assert within_accumulation(partial, attended, _expanded(weights.output))


@pytest.fixture(scope="module", params=[0, 3])
def vocabulary_shards(request):
    """One rank's weights with BF16 and MXFP8 unembedding shards; rank 3 holds padded columns >= 200058."""
    from hyperflare_recipes.recipes.inkling2.weights import ModelWeights
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    snapshot = _snapshot()
    device = torch.device("cuda", 0)
    manifest = inspect_indexed_checkpoint(snapshot)

    def load(mxfp8_vocabulary_head):
        with torch.no_grad():
            return ModelWeights.load(
                manifest,
                device,
                shard=TensorParallelShard(request.param, 4),
                vision=False,
                layers=1,
                draft_head_quantization="mxfp8",
                online_mxfp8=False,
                dspark_online_mxfp8=True,
                mxfp8_vocabulary_head=mxfp8_vocabulary_head,
            )

    return load(False), load(True)


@torch.no_grad()
def test_checkpoint_unembedding_loads_as_mxfp8_and_proposals_share_it(vocabulary_shards):
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight

    checkpoint, weights = vocabulary_shards
    assert checkpoint.head.dtype == torch.bfloat16 and isinstance(checkpoint.draft.draft_head, MXFP8LinearWeight)
    assert isinstance(weights.head, MXFP8LinearWeight)
    assert (weights.head.out_features, weights.head.in_features) == tuple(checkpoint.head.shape)
    expanded, original = _expanded(weights.head), checkpoint.head.double()
    assert ((expanded - original).norm() / original.norm()).item() < 0.035
    # With draft_head_quantization="mxfp8", proposals reuse the target's MXFP8 unembedding shard.
    assert weights.draft.draft_head is None
    assert torch.equal(
        weights.head.weight.values.view(torch.uint8),
        checkpoint.draft.draft_head.weight.values.view(torch.uint8),
    )
    # Embedding, target attention (scope dspark-and-vocabulary-head), and folded Markov head stay bit-exact.
    assert torch.equal(weights.embedding, checkpoint.embedding)
    assert isinstance(weights.layers[0].attention.output, torch.Tensor)
    assert torch.equal(weights.layers[0].attention.output, checkpoint.layers[0].attention.output)
    assert torch.equal(weights.draft.recurrent.head, checkpoint.draft.recurrent.head)
    assert torch.equal(weights.draft.recurrent.head_bias, checkpoint.draft.recurrent.head_bias)


@pytest.mark.parametrize("tokens,compiled", [(1, False), (4, True), (8, False), (128, True)])
@torch.no_grad()
def test_checkpoint_mxfp8_unembedding_softcap_and_padded_mask(vocabulary_shards, tokens, compiled):
    """PreparedLogits widens MXFP8 BF16 outputs to FP32, applies softcap=30, and masks padded columns >= 200058."""
    from hyperflare_recipes.recipes.inkling2.vocabulary import PreparedLogits
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    checkpoint, weights = vocabulary_shards
    text, device = weights.config.text, weights.embedding.device
    torch.manual_seed(tokens)
    hidden = torch.randn(tokens, text.hidden, device=device)
    hidden = (hidden * hidden.square().mean(-1, keepdim=True).rsqrt() * weights.final_norm.float()).bfloat16()
    with RecordedPreparationSession(
        device=device,
        checkpoint="inkling2-checkpoint-unembedding-mxfp8",
        workload_schema="inkling2-checkpoint-unembedding",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        stored = PreparedLogits(
            weights.head, text, weights.rank, tokens=tokens, session=session, name="stored", workspace=arena
        )
        reference = PreparedLogits(
            checkpoint.head, text, checkpoint.rank, tokens=tokens, session=session, name="reference", workspace=arena
        )
        session.tune(show_progress=False)

        def forward():
            return stored.projection(hidden), stored(hidden), reference(hidden)

        if compiled:
            from ignition.preparation.compilation import compile_forward

            forward = compile_forward(forward)
        raw, logits, expected = forward()

    columns = checkpoint.head.shape[0]
    assert raw.dtype == logits.dtype == expected.dtype == torch.float32
    assert raw.shape == logits.shape == expected.shape == (tokens, columns)
    assert torch.equal(raw, raw.bfloat16().float())
    source, expanded = hidden.double(), _expanded(weights.head)
    exact, magnitude = source @ expanded.T, source.abs() @ expanded.abs().T
    gamma = text.hidden * 2**-24 / (1 - text.hidden * 2**-24)
    assert (((raw.double() - exact).abs() - gamma * magnitude - 2**-8 * exact.abs()).max() <= 0).item()
    valid = weights.rank * columns + torch.arange(columns, device=device) < text.valid_vocabulary
    assert valid.any() and bool(valid.all()) == (weights.rank < 3)
    assert torch.equal(logits[:, ~valid], torch.full_like(logits[:, ~valid], float("-inf")))
    assert torch.equal(torch.isneginf(logits), torch.isneginf(expected))
    capped = text.softcap * torch.tanh(raw / text.softcap)
    torch.testing.assert_close(logits[:, valid], capped[:, valid], rtol=1e-6, atol=1e-6)
    original = checkpoint.head.double()
    bound = (
        source.abs() @ (expanded - original).abs().T
        + gamma * (magnitude + source.abs() @ original.abs().T)
        + 2**-8 * exact.abs()
        + 8 * 2**-23 * text.softcap
    )
    assert (((logits.double() - expected.double()).abs() - bound)[:, valid].max() <= 0).item()
    assert (logits[:, valid] - expected[:, valid]).abs().max().item() > 0


@torch.no_grad()
def test_mxfp8_unembedding_resume_vocabulary_parallel_rank3_masked_and_graph_replays(monkeypatch, vocabulary_shards):
    """InklingResume with vocabulary_parallel=True and MXFP8 head masks padded columns and replays zero-alloc."""
    from types import SimpleNamespace
    from hyperflare_recipes.components import vocabulary_logprobs, vocabulary_sampling
    from hyperflare_recipes.components.paged_batch import BatchInputs
    from hyperflare_recipes.recipes.inkling2.bootstrap import InklingResume
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry
    from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
    from ignition.components.sampling import DeviceRequestState
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    class _NoOpGather:
        def __init__(self, source, output, *, runtime, coordinator, session, name, **kwargs):
            del runtime, coordinator, session, name, kwargs
            self.output = output

        def functional(self, *, session):
            del session
            return self

        def __call__(self, source, gate=None):
            del source, gate
            return self.output

    _, weights = vocabulary_shards
    if weights.rank != 3:
        pytest.skip("rank-3 shard exercises padded vocabulary columns >= 200058")
    monkeypatch.setattr(vocabulary_sampling, "PreparedAllGather", _NoOpGather)
    monkeypatch.setattr(vocabulary_logprobs, "PreparedAllGather", _NoOpGather)
    fake_tp4 = SimpleNamespace(world_size=4)
    device = weights.embedding.device
    text = weights.config.text.prefix(6)
    pool = ContinuationPool.allocate(text, RankGeometry.of(text, 4), 3, 4, device)
    requests = DeviceRequestState.allocate(device, vocab_size=text.valid_vocabulary, capacity=2)
    inputs = BatchInputs.allocate(8, 4, device, capacity=2)
    completion = CompletionOutputs.allocate((2, 2, VECTOR_TOKENS_FIELD + 8), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    torch.manual_seed(77)
    hidden = torch.randn(1, text.hidden, device=device, dtype=torch.bfloat16)
    with RecordedPreparationSession(
        device=device,
        checkpoint="inkling2-resume-mxfp8-vp",
        workload_schema="inkling2-resume-mxfp8-vp",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        resume = InklingResume(
            weights,
            requests,
            pool,
            inputs,
            completion,
            frame,
            sequence,
            rows=1,
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="resume1",
            workspace=arena,
            vocabulary_parallel=True,
            sampling_runtime=fake_tp4,
            logprob_runtime=fake_tp4,
        )
        session.tune(show_progress=False)
        logits = resume.projection(hidden)
        width = weights.embedding.shape[0]
        valid = weights.rank * width + torch.arange(width, device=device) < text.valid_vocabulary
        assert logits.dtype == torch.float32 and logits.shape == (1, width)
        assert torch.equal(logits[:, ~valid], torch.full_like(logits[:, ~valid], float("-inf")))
        assert bool(torch.isfinite(logits[:, valid]).all())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = resume.projection(hidden)
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        torch.testing.assert_close(replayed, logits, rtol=0, atol=0)


@pytest.mark.parametrize(
    "scope,expect_dspark,expect_attn,expect_head",
    [
        ("dspark", True, False, False),
        ("dspark-and-vocabulary-head", True, False, True),
        ("all", True, True, False),
        ("with-vocabulary-head", True, True, True),
    ],
)
@torch.no_grad()
def test_all_four_online_mxfp8_scopes_convert_exact_target_subsets(scope, expect_dspark, expect_attn, expect_head):
    """Every declared scope converts its exact subset of DSpark, target attention, and target unembedding."""
    from dataclasses import replace
    from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
    from b12x.gemm.blockscaled._a16 import NVFP4LinearWeight
    from hyperflare_recipes.recipes.inkling2.bootstrap import PreparationConfig
    from hyperflare_recipes.recipes.inkling2.recipe import RECIPE
    from hyperflare_recipes.recipes.inkling2.weights import ModelWeights
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    cfg = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=True, scope=scope),
            draft_quantization=replace(
                RECIPE.parameters.draft_quantization,
                draft_head_quantization="nvfp4",
                markov_head_quantization="fp8",
            ),
            vocabulary_parallel_sampling=True,
        ),
    )
    assert (cfg.mxfp8_dspark, cfg.mxfp8_attention, cfg.mxfp8_vocabulary_head) == (
        expect_dspark,
        expect_attn,
        expect_head,
    )
    snapshot = _snapshot()
    device = torch.device("cuda", 0)
    manifest = inspect_indexed_checkpoint(snapshot)
    weights = ModelWeights.load(
        manifest,
        device,
        shard=TensorParallelShard(0, 4),
        vision=False,
        layers=1,
        draft_head_quantization=cfg.draft_head_quantization,
        markov_head_quantization=cfg.markov_head_quantization,
        online_mxfp8=cfg.mxfp8_attention,
        dspark_online_mxfp8=cfg.mxfp8_dspark,
        mxfp8_vocabulary_head=cfg.mxfp8_vocabulary_head,
    )
    assert isinstance(weights.draft.layers[0].qkv, MXFP8LinearWeight) is expect_dspark
    assert isinstance(weights.draft.layers[0].output, MXFP8LinearWeight) is expect_dspark
    assert isinstance(weights.draft.recurrent.context_weight, MXFP8LinearWeight) is expect_dspark
    assert isinstance(weights.draft.draft_head, NVFP4LinearWeight)
    assert isinstance(weights.layers[0].attention.projections[0], MXFP8LinearWeight) is expect_attn
    assert isinstance(weights.layers[0].attention.output, MXFP8LinearWeight) is expect_attn
    assert isinstance(weights.head, MXFP8LinearWeight) is expect_head
    # Router and embedding always retain checkpoint precision across all 4 scopes.
    assert isinstance(weights.layers[0].router, torch.Tensor) and weights.layers[0].router.dtype == torch.bfloat16
    assert isinstance(weights.embedding, torch.Tensor) and weights.embedding.dtype == torch.bfloat16
