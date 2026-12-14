# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA parity and graph-replay tests for SM121 MXFP8 attention prefill projections."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.getenv("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


@pytest.mark.parametrize(
    "label,tokens,in_features,out_features",
    [
        # Inkling 2 Small TP4 projections (16-aligned widths)
        ("small_local_qkv", 4096, 4608, 3792),
        ("small_global_proj0", 4096, 4608, 3280),
        ("small_output_proj", 4096, 1536, 4608),
        ("small_global_kv_lags", 4096, 4608, 264),
        # Inkling 2 Mini TP1 projections (including 8-mod-16 local/global widths)
        ("mini_local_qkv", 4096, 2304, 8600),
        ("mini_global_proj0", 4096, 2304, 6552),
        ("mini_output_proj", 4096, 3072, 2304),
        ("mini_global_kv_lags", 4096, 2304, 1056),
    ],
)
@torch.no_grad()
def test_mxfp8_attention_projection_bf16_reference_and_graph_replay_cuda(
    label, tokens, in_features, out_features
):
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.linear import prepare_projection
    from hyperflare_recipes.components.weights import quantize_bf16_linear_as_mxfp8
    from hyperflare_recipes.recipes.inkling2.attention import attention_projection_activation_mode

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    is_sm121 = tuple(torch.cuda.get_device_capability(device)) == (12, 1)

    act_mode = attention_projection_activation_mode(
        mode="prefill", tokens=tokens, out_features=out_features, device=device,
    )
    expected_mode = "quantized" if (is_sm121 and tokens >= 2048 and out_features >= 1536) else "a16"
    assert act_mode == expected_mode

    gen = torch.Generator(device="cpu").manual_seed(17 + out_features)
    src_cpu = (torch.randn(tokens, in_features, generator=gen) * 0.125).bfloat16()
    w_cpu = (torch.randn(out_features, in_features, generator=gen) * (in_features ** -0.5)).bfloat16()
    source = src_cpu.to(device)
    weight_bf16 = w_cpu.to(device)
    weight_mx = quantize_bf16_linear_as_mxfp8(weight_bf16)
    output = torch.empty((tokens, out_features), dtype=torch.bfloat16, device=device)

    ref = (source.float() @ weight_bf16.float().T).cpu()

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"inkling2-attn-proj-{label}",
        workload_schema="inkling2-attn-proj",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        proj = prepare_projection(
            source, weight_mx, output,
            session=session, name=f"attn.{label}", workspace=arena,
            activation_mode=act_mode,
        )
        assert proj.activation_mode == expected_mode
        fn = proj.functional(session=session)
        session.tune()
        assert proj.plan.selection.config.mode == expected_mode
        eager_out = fn(source).clone()

        g_out = torch.empty_like(output)
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            g_out.copy_(fn(source))
        session.freeze()
        g_out.fill_(float("nan"))
        alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before

    assert torch.isfinite(g_out).all()
    assert torch.equal(g_out, eager_out)
    actual = g_out.float().cpu()
    rel_l2 = (torch.linalg.vector_norm(actual - ref) / torch.linalg.vector_norm(ref)).item()
    cos = torch.nn.functional.cosine_similarity(actual, ref, dim=-1).mean().item()
    print(f"{label} mode={act_mode} rel_l2={rel_l2:.6f} cos={cos:.6f}")
    assert rel_l2 < 0.045, f"{label} rel_l2={rel_l2}"
    assert cos >= 0.998, f"{label} cos={cos}"


@pytest.mark.parametrize("layer", [0, 5])
@torch.no_grad()
def test_checkpoint_prepared_attention_online_mxfp8_prefill_4096_cuda(layer):
    import json
    from pathlib import Path

    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.inkling2.attention import LayerCache, PreparedAttention
    from hyperflare_recipes.recipes.inkling2.config import ModelConfig
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry
    from hyperflare_recipes.recipes.inkling2.weights import InklingWeightLoader

    snapshot = Path(os.environ.get("FLARE_INKLING2_SNAPSHOT", "/data/models/Inkling-2-Small-NVFP4"))
    if not (snapshot / "config.json").is_file():
        pytest.skip("requires FLARE_INKLING2_SNAPSHOT")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    is_sm121 = tuple(torch.cuda.get_device_capability(device)) == (12, 1)
    config = ModelConfig.from_dict(json.loads((snapshot / "config.json").read_text()))
    shard = TensorParallelShard(0, 4)
    manifest = inspect_indexed_checkpoint(snapshot)
    with InklingWeightLoader(manifest, device, shard=shard, vision=False, online_mxfp8=False) as loader:
        bf16_weights = loader.load_layer(layer).attention
    with InklingWeightLoader(manifest, device, shard=shard, vision=False, online_mxfp8=True) as loader:
        mx_weights = loader.load_layer(layer).attention

    tokens = 4096
    live = 4096
    pages = tokens // 128
    text = config.text.prefix(6)
    pool = ContinuationPool.allocate(text, RankGeometry.of(text, 4), 2, pages + 2, device)
    m = Metadata.allocate(tokens, 1, pages, device)
    m.set(
        torch.tensor([0], device=device),
        torch.tensor([live], dtype=torch.int32, device=device),
        torch.tensor([1], device=device),
        torch.arange(pages, dtype=torch.int32, device=device).view(1, pages),
        torch.zeros(1, tokens, dtype=torch.int64, device=device),
        torch.tensor([1], device=device),
    )

    gen = torch.Generator(device="cpu").manual_seed(4096 + layer)
    streams = tuple(
        (torch.randn(tokens, text.hidden, generator=gen) * 0.125).bfloat16().to(device)
        for _ in bf16_weights.projections
    )

    def _run_attention(weights, label, *, check_graph=False):
        pool.clear_for_preparation()
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"inkling2-attn-mxfp8-{label}",
            workload_schema="inkling2-attn-mxfp8",
            numerical_policy="default",
            autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            op = PreparedAttention(
                layer, weights, text, LayerCache.of(pool, layer), m,
                mode="prefill", tokens=tokens, session=session, workspace=arena,
                name=f"layer{layer}.attention", tuning_page_count=pages,
            )
            session.tune()
            if check_graph:
                for proj, width in zip(op.projections, op.columns.widths(), strict=True):
                    expected = "quantized" if (is_sm121 and width >= 1536) else "a16"
                    assert proj.activation_mode == expected
                    assert proj.plan.selection.config.mode == expected
                expected_out = "quantized" if is_sm121 else "a16"
                assert op.output_projection.activation_mode == expected_out
                assert op.output_projection.plan.selection.config.mode == expected_out
            _, eager_partial, _ = op.attend(streams, m)
            eager_partial = eager_partial.clone()
            if not check_graph:
                return eager_partial
            g_out = torch.empty_like(eager_partial)
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                _, p_g, _ = op.attend(streams, m)
                g_out.copy_(p_g)
            session.freeze()
            g_out.fill_(float("nan"))
            alloc_before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == alloc_before
            assert torch.isfinite(g_out).all()
            assert torch.equal(g_out, eager_partial)
            return g_out

    ref_partial = _run_attention(bf16_weights, f"bf16-l{layer}", check_graph=False).float().cpu()
    mx_partial = _run_attention(mx_weights, f"mxfp8-l{layer}", check_graph=True).float().cpu()
    rel_l2 = (torch.linalg.vector_norm(mx_partial - ref_partial) / torch.linalg.vector_norm(ref_partial)).item()
    cos = torch.nn.functional.cosine_similarity(mx_partial, ref_partial, dim=-1).mean().item()
    print(f"layer={layer} sm121={is_sm121} tokens={tokens} rel_l2={rel_l2:.6f} cos={cos:.6f}")
    assert rel_l2 < 0.08, f"layer={layer} rel_l2={rel_l2}"
    assert cos >= 0.996, f"layer={layer} cos={cos}"
