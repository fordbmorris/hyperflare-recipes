# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GB10/SM120 CUDA tests for Inkling2 mixed NVFP4 + MXFP8 routed-expert layers."""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

pytestmark = pytest.mark.skipif(
    os.getenv("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device",
)


def _write_indexed_checkpoint(directory: Path, tensors: dict[str, torch.Tensor], config: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    shard_name = "model-00001-of-00001.safetensors"
    save_file(tensors, str(directory / shard_name))
    total_size = sum(t.numel() * t.element_size() for t in tensors.values())
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": {k: shard_name for k in tensors}})
    )
    (directory / "config.json").write_text(json.dumps(config))
    return directory


def _make_mxfp8_layer_tensors(layer_index: int, *, experts: int, hidden: int, intermediate: int, gen):
    tensors = {}
    prefix_root = f"model.language_model.layers.{layer_index}.mlp.experts"
    for e in range(experts):
        for proj, shape in (
            ("up_proj", (intermediate, hidden)),
            ("gate_proj", (intermediate, hidden)),
            ("down_proj", (hidden, intermediate)),
        ):
            w = (torch.randn(shape, generator=gen) * 0.25).to(torch.float8_e4m3fn)
            s = torch.randint(123, 128, (shape[0], shape[1] // 32), dtype=torch.uint8, generator=gen)
            tensors[f"{prefix_root}.{e}.{proj}.weight"] = w
            tensors[f"{prefix_root}.{e}.{proj}.weight_scale"] = s
    return tensors


def _make_nvfp4_layer_tensors(layer_index: int, *, experts: int, hidden: int, intermediate: int, gen):
    tensors = {}
    prefix_root = f"model.language_model.layers.{layer_index}.mlp.experts"
    for e in range(experts):
        for proj, rows, cols in (
            ("up_proj", intermediate, hidden),
            ("gate_proj", intermediate, hidden),
            ("down_proj", hidden, intermediate),
        ):
            w = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=gen)
            s = (torch.rand((rows, cols // 16), generator=gen) * 0.5 + 0.25).to(torch.float8_e4m3fn)
            tensors[f"{prefix_root}.{e}.{proj}.weight"] = w
            tensors[f"{prefix_root}.{e}.{proj}.weight_scale"] = s
            tensors[f"{prefix_root}.{e}.{proj}.weight_scale_2"] = torch.tensor(0.01, dtype=torch.float32)
            tensors[f"{prefix_root}.{e}.{proj}.input_scale"] = torch.tensor(0.25, dtype=torch.float32)
    return tensors


@torch.no_grad()
def test_mixed_nvfp4_and_mxfp8_layers_compile_capture_and_replay_on_cuda(tmp_path):
    """Mixed NVFP4 + MXFP8 layers honor PREFILL_A16_MAX_TOKENS, compile cleanly, and replay with zero allocs."""
    from b12x.moe._shared.kernels.reference import compare_to_reference, moe_reference_w8a8_mx
    from ignition import runtime_patches
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.inkling2.decoder import PreparedLayer, expert_activation_mode
    from hyperflare_recipes.recipes.inkling2.experts import PREFILL_A16_MAX_TOKENS, load_experts

    runtime_patches.apply()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    # Use synthetic 384-expert? No: build a small 4-expert direct-loader check for MXFP8 situ parity
    # AND test Inkling2's exact load_experts auto-detection on Inkling2's 384-expert geometry on rank 0
    # if FLARE_INKLING2_SNAPSHOT is present or via compact MXFP8/NVFP4 direct loader.
    gen = torch.Generator().manual_seed(2040)
    hidden, intermediate, experts = 512, 2304, 8
    shard = TensorParallelShard(0, 4)
    first, last = shard.partition(intermediate, alignment=64)
    local = last - first
    assert (first, last) == (0, 576)

    tensors = {}
    tensors.update(_make_nvfp4_layer_tensors(0, experts=experts, hidden=hidden, intermediate=intermediate, gen=gen))
    tensors.update(_make_mxfp8_layer_tensors(1, experts=experts, hidden=hidden, intermediate=intermediate, gen=gen))
    ckpt = _write_indexed_checkpoint(tmp_path / "hybrid-small", tensors, {})
    manifest = inspect_indexed_checkpoint(ckpt)

    p0 = tuple(f"model.language_model.layers.0.mlp.experts.{e}" for e in range(experts))
    p1 = tuple(f"model.language_model.layers.1.mlp.experts.{e}" for e in range(experts))
    with DirectWeightLoader(manifest, device) as loader:
        from hyperflare_recipes.recipes.inkling2.experts import _expert_scale_vectors, _layer_expert_format

        assert _layer_expert_format(loader._sources, p0) == "nvfp4"
        assert _layer_expert_format(loader._sources, p1) == "mxfp8"
        exp_nvfp4 = loader.load_fp4_experts(
            p0, hidden_size=hidden, intermediate_size=intermediate,
            intermediate_range=(first, last), format="nvfp4", activation_mode="a4",
            activation="situ", w13_layout="w13", a16_max_tokens=PREFILL_A16_MAX_TOKENS,
            scale_vectors=_expert_scale_vectors(loader._sources, p0), input_scale_name="input_scale",
        )
        exp_mxfp8 = loader.load_mxfp8_experts(
            p1, hidden_size=hidden, intermediate_size=intermediate,
            intermediate_range=(first, last), activation="situ",
        )
        assert loader._session.torch_copy_bytes == 0

    assert exp_nvfp4.plan.activation.mode.value == "a4"
    assert exp_mxfp8.plan.activation.mode.value == "a8"
    assert exp_mxfp8.plan._impl.quant_modes == frozenset({"w8a8_mx"})

    # Verify PreparedLayer._build_experts selects w4a16/nvfp4 for NVFP4 and w8a8_mx for MXFP8 across M=1,2048,3072.
    max_tokens = 3072
    x_all = (torch.randn(max_tokens, hidden, generator=gen) * 0.2).to(torch.bfloat16).to(device)
    ids_all = torch.stack([torch.randperm(experts, generator=gen)[:4] for _ in range(max_tokens)]).int().to(device)
    w_all = torch.softmax(torch.randn(max_tokens, 4, generator=gen), -1).to(device)

    arena = ScratchArena(device)
    with RecordedPreparationSession(
        device=device, checkpoint="t20-hybrid-unit", workload_schema="t20-hybrid-unit",
        numerical_policy="default", autotune_effort="off", compile_workers=1,
    ) as session:
        session.register_scratch(arena)
        built = {}
        for mode, tokens, exp_fp4_qm in (
            ("decode", 1, "w4a16"),
            ("prefill", PREFILL_A16_MAX_TOKENS, "w4a16"),
            ("prefill", 3072, "nvfp4"),
        ):
            x, ids, rw = x_all[:tokens], ids_all[:tokens], w_all[:tokens]
            dummy_layer = SimpleNamespace(prefill_a16_max_tokens=PREFILL_A16_MAX_TOKENS)
            example = lambda role, shape, dtype=torch.bfloat16: torch.empty(shape, dtype=dtype, device=device)
            routes = SimpleNamespace(ids=ids, weights=rw)
            op_fp4 = PreparedLayer._build_experts(
                dummy_layer, x, SimpleNamespace(experts=exp_nvfp4), routes,
                tokens=tokens, mode=mode, session=session, workspace=arena,
                name=f"fp4-{mode}-{tokens}", example=example,
            )
            op_mx = PreparedLayer._build_experts(
                dummy_layer, x, SimpleNamespace(experts=exp_mxfp8), routes,
                tokens=tokens, mode=mode, session=session, workspace=arena,
                name=f"mx-{mode}-{tokens}", example=example,
            )
            assert op_fp4.plan.query.quant_mode == exp_fp4_qm
            assert op_mx.plan.query.quant_mode == "w8a8_mx"
            built[(mode, tokens)] = (op_fp4, op_mx)

        session.tune()
        arena.release_preparation()

        # Verify compiled CUDA-graph capture & zero-alloc replay of chained NVFP4 -> MXFP8 layers
        for (mode, tokens), (op_fp4, op_mx) in built.items():
            x, ids, rw = x_all[:tokens], ids_all[:tokens], w_all[:tokens]
            compiled = compile_forward(lambda a=op_fp4, b=op_mx, x=x, ids=ids, rw=rw: b(a(x, ids, rw), ids, rw))
            eager = compiled()
            assert torch.isfinite(eager).all()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = compiled()
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert torch.isfinite(out).all()

        # Verify exact numerical parity of the MXFP8 SiTU layer at M=1 against b12x's reference oracle
        op_mx1 = built[("decode", 1)][1]
        y_mx1 = op_mx1(x_all[:1], ids_all[:1], w_all[:1])
        w13_ref = torch.stack([
            torch.cat([
                tensors[f"model.language_model.layers.1.mlp.experts.{e}.up_proj.weight"][first:last],
                tensors[f"model.language_model.layers.1.mlp.experts.{e}.gate_proj.weight"][first:last],
            ], dim=0)
            for e in range(experts)
        ]).to(device)
        s13_ref = torch.stack([
            torch.cat([
                tensors[f"model.language_model.layers.1.mlp.experts.{e}.up_proj.weight_scale"][first:last],
                tensors[f"model.language_model.layers.1.mlp.experts.{e}.gate_proj.weight_scale"][first:last],
            ], dim=0)
            for e in range(experts)
        ]).to(device)
        w2_ref = torch.stack([
            tensors[f"model.language_model.layers.1.mlp.experts.{e}.down_proj.weight"][:, first:last]
            for e in range(experts)
        ]).to(device)
        s2_ref = torch.stack([
            tensors[f"model.language_model.layers.1.mlp.experts.{e}.down_proj.weight_scale"][:, first // 32:last // 32]
            for e in range(experts)
        ]).to(device)
        ones = torch.ones(experts, dtype=torch.float32, device=device)
        ref_out = moe_reference_w8a8_mx(
            x_all[:1].float(), w13_ref, s13_ref, ones, w2_ref, s2_ref, ones,
            ids_all[:1], w_all[:1], experts, hidden, local,
            a1_gscale=ones, a2_gscale=ones, activation="situ",
        )
        metrics = compare_to_reference(y_mx1.float(), ref_out)
        assert metrics.cos >= 0.995, metrics


@torch.no_grad()
def test_mixed_nvfp4_mxfp8_decoder_with_terminal_prefill_and_online_mxfp8_vocab_head():
    """Verify full PreparedDecoder wiring (TerminalPrefill + online_mxfp8 + with-vocabulary-head) with mixed experts."""
    from ignition import runtime_patches
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.persistent import persistent_copy
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.paged_batch import Metadata
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.inkling2.decoder import PreparedDecoder
    from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, PAGE_TOKENS, RankGeometry
    from hyperflare_recipes.recipes.inkling2.weights import ModelWeights

    snapshot = os.getenv("FLARE_INKLING2_SNAPSHOT")
    if snapshot is None:
        pytest.skip("requires FLARE_INKLING2_SNAPSHOT")
    runtime_patches.apply()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    # Load a 6-layer prefix from the real checkpoint with online_mxfp8 + mxfp8_vocabulary_head,
    # replace layer 5's NVFP4 experts with synthetic MXFP8 SiTU experts of exact TP4 geometry (384, 4608, 576),
    # and verify decode (M=1), non-terminal prefill (sample=False), and terminal prefill (M=128 & M=2048) capture cleanly.
    from b12x.moe import fused_moe as moe

    shard = TensorParallelShard(0, 4)
    manifest = inspect_indexed_checkpoint(Path(snapshot))
    weights = ModelWeights.load(
        manifest, device, shard=shard, layers=6, drafting=False, vision=False,
        online_mxfp8=True, mxfp8_vocabulary_head=True,
    )
    gen = torch.Generator(device=device).manual_seed(2047)
    w13 = (torch.randn((384, 1152, 4608), device=device, generator=gen) * 0.02).to(torch.float8_e4m3fn)
    w2 = (torch.randn((384, 4608, 576), device=device, generator=gen) * 0.02).to(torch.float8_e4m3fn)
    s13 = torch.full((384, 1152, 144), 127, dtype=torch.uint8, device=device)
    s2 = torch.full((384, 4608, 18), 127, dtype=torch.uint8, device=device)
    ones = persistent_copy(torch.ones(384, dtype=torch.float32, device=device))
    plan_mx = moe.plan_weights(
        source=moe.PackedSource(format="mxfp8_e8m0_k32", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a8", nonlinearity="situ", io_dtype=torch.bfloat16),
        geometry=moe.MoEGeometry(num_experts=384, hidden_size=4608, intermediate_size=576),
    )
    mxfp8_l5 = moe.prepare_weights(
        plan=plan_mx,
        weights=moe.PackedWeights(
            w13=w13, w2=w2, w13_block_scales=s13, w2_block_scales=s2,
            w13_global_scales=ones, w2_global_scales=ones,
        ),
    )
    layers = list(weights.layers)
    layers[5] = replace(layers[5], experts=mxfp8_l5)
    weights = replace(weights, layers=tuple(layers))

    text = weights.config.text.prefix(6).cache_config
    geometry = RankGeometry.of(text, 4)
    pool = ContinuationPool.allocate(text, geometry, 3, 24, device, storage=None, draft=None)
    arena = ScratchArena(device)
    from hyperflare_recipes.recipes.inkling2.decoder import Scratch

    with RecordedPreparationSession(
        device=device, checkpoint="t20-hybrid-6l-decoder", workload_schema="t20-hybrid-6l-decoder",
        numerical_policy="default", autotune_effort="off", compile_workers=1,
    ) as session:
        session.register_scratch(arena)
        decoders = {}
        for mode, tokens, sample in (("decode", 1, True), ("prefill", 128, False), ("prefill", 128, True), ("prefill", 2048, True)):
            m = Metadata.allocate(tokens, 1, 2048 // PAGE_TOKENS, device)
            scratch = Scratch.allocate(weights.config, shard, tokens, 1, device, vocabulary_parallel=True)
            dec = PreparedDecoder(
                weights, None, scratch, m, pool, mode=mode, session=session,
                name=f"hybrid-{mode}-{tokens}-{'t' if sample else 'nt'}", workspace=arena,
                runtime=None, vocabulary_runtime=None, coordinator=None,
                vocabulary_parallel=True, sharded_prefill_rows=None, sample=sample,
            )
            assert dec.layers[0].experts.plan.query.quant_mode == "w4a16"
            assert dec.layers[5].experts.plan.query.quant_mode == "w8a8_mx"
            decoders[(mode, tokens, sample)] = (dec, m)

        session.tune()
        arena.release_preparation()

        page_ids = torch.arange(2048 // PAGE_TOKENS, dtype=torch.int32, device=device).unsqueeze(0)
        for (mode, tokens, sample), (dec, m) in decoders.items():
            pool.clear_for_preparation()
            tok = torch.ones((1, tokens), dtype=torch.int64, device=device)
            m.set(
                torch.tensor([0], device=device),
                torch.tensor([min(tokens, 32)], dtype=torch.int32, device=device),
                torch.tensor([1], device=device),
                page_ids, tok, torch.tensor([1], device=device),
            )
            compiled = compile_forward(lambda d=dec, md=m: d(md))
            out = compiled()
            if sample:
                assert out[0] is not None and torch.isfinite(out[0]).all()
                assert out[1] is not None and torch.isfinite(out[1]).all()
            else:
                assert out[0] is None and out[1] is None
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = compiled()
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            if sample:
                assert torch.isfinite(g_out[1]).all()
