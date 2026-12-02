# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint-backed A4/A16 SiTU expert graph replay with one NVFP4 weight owner."""

import os
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(os.getenv("FLARE_RUN_CUDA_TESTS") != "1",
                               reason="requires an explicitly assigned CUDA device")


@torch.no_grad()
def test_checkpoint_tp4_experts_share_a4_a16_storage_and_replay():
    from b12x.preparation import PreparationSession
    from ignition import runtime_patches
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.recipes.inkling2.experts import load_experts
    from hyperflare_recipes.reference.qwen38_quant import CheckpointTensors, decode_nvfp4, quantize_nvfp4_activation

    snapshot = os.getenv("FLARE_INKLING2_SNAPSHOT")
    if snapshot is None:
        pytest.skip("requires FLARE_INKLING2_SNAPSHOT")
    runtime_patches.apply()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    manifest = inspect_indexed_checkpoint(Path(snapshot))
    root = "model.language_model.layers.0.mlp.experts"
    with DirectWeightLoader(manifest, device, prefixes=(root + ".",)) as loader:
        experts = load_experts(loader, 0, shard=TensorParallelShard(0, 4))
        assert loader._session.torch_copy_bytes == 0
    assert experts.plan.prepared_format.packing.value == "mma_packed"
    assert experts.plan.activation.mode.value == "a16"
    assert experts.plan.activation.a4_prefill is True
    assert experts.plan._impl.quant_modes == {"w4a16"}
    packed = experts._impl.representation_for("w4a16")
    for tensor, canonical in ((packed.w13, experts._impl.w1_fp4), (packed.w2, experts._impl.w2_fp4),
                              (packed.w13_scale, experts._impl.w1_blockscale),
                              (packed.w2_scale, experts._impl.w2_blockscale)):
        assert tensor.data_ptr() == canonical.data_ptr()
    selected = (0, 1, 17, 63, 127, 255, 382, 383)
    decoded = []
    with CheckpointTensors(manifest, byte_budget=192 << 20) as reader:
        for expert in selected:
            projections, input_scales = [], []
            for projection in ("up_proj", "gate_proj", "down_proj"):
                prefix = f"{root}.{expert}.{projection}"
                rows = None if projection == "down_proj" else (0, 576)
                raw_packed = reader.read(prefix + ".weight", rows=rows)
                scales = reader.read(prefix + ".weight_scale", rows=rows)
                if projection == "down_proj":
                    raw_packed, scales = raw_packed[:, :288], scales[:, :36]
                projections.append(decode_nvfp4(raw_packed, scales, reader.read(prefix + ".weight_scale_2")))
                input_scales.append(reader.read(prefix + ".input_scale"))
            decoded.append((projections, input_scales))
    generator = torch.Generator().manual_seed(791)
    cpu = (torch.randn(4096, 4608, generator=generator) * .125).bfloat16()
    source = cpu.to(device)
    ids_cpu = torch.stack([torch.randperm(384, generator=generator)[:8] for _ in range(4096)]).int()
    reference_rows = (tuple(range(8)), (0, 31, 63), (0, 2047, 4095))
    ids_cpu[sorted({row for rows in reference_rows for row in rows})] = torch.tensor(selected, dtype=torch.int32)
    ids = ids_cpu.to(device)
    weights_cpu = torch.softmax(torch.randn(4096, 8, generator=generator), -1)
    weights = weights_cpu.to(device)
    cases = {(8, "a16"): reference_rows[0], (64, "a16"): reference_rows[1], (4096, "a4"): reference_rows[2]}
    outputs = {case: torch.empty_like(source[:case[0]]) for case in cases}
    with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
        operations = {case: PreparedRoutedExperts(source[:case[0]], experts, ids[:case[0]], weights[:case[0]], output,
                      session=session, name=f"inkling2-{case[0]}-{case[1]}", a4_prefill=(case[1] == "a4"))
                      for case, output in outputs.items()}
        for (tokens, mode), operation in operations.items():
            assert operation.plan.query.quant_mode == "w4a16"
            assert operation.experts is experts
            print(f"tokens={tokens} {mode} backend={operation.plan.selection.config.backend}")
        graphs = {}
        for case, operation in operations.items():
            tokens, mode = case
            operation()
            operation.functional(session=session)
            operation(source[:tokens], ids[:tokens], weights[:tokens])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs[case] = operation(source[:tokens], ids[:tokens], weights[:tokens])
            assert outputs[case].dtype == torch.bfloat16
            graphs[case] = graph
        for factor in (1., -.5):
            live = (cpu * factor).bfloat16()
            source.copy_(live)
            for case, graph in graphs.items():
                tokens, mode = case
                outputs[case].fill_(float("nan"))
                allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
                rows = list(cases[case])
                expected = torch.zeros(len(rows), 4608)
                for route, (projections, scales) in enumerate(decoded):
                    up, gate, down = projections
                    operand = live[rows].float()
                    if mode == "a4":
                        operand = quantize_nvfp4_activation(operand, scales[0])
                    up_values, gate_values = operand @ up.T, operand @ gate.T
                    if mode == "a16":
                        up_values, gate_values = up_values.bfloat16().float(), gate_values.bfloat16().float()
                    intermediate = (4 * torch.tanh(gate_values / 4) * torch.sigmoid(gate_values)
                                    * (25 * torch.tanh(up_values / 25))).bfloat16().float()
                    if mode == "a4":
                        intermediate = quantize_nvfp4_activation(intermediate, scales[2])
                    expected += (intermediate @ down.T) * weights_cpu[rows, route, None]
                assert torch.isfinite(outputs[case]).all()
                actual = outputs[case][rows].float().cpu()
                relative = torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected)
                cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=-1).mean()
                print(f"tokens={tokens} {mode} factor={factor:g} relative_l2={float(relative):.8f} "
                      f"cosine={float(cosine):.8f} max_abs={float((actual - expected).abs().max()):.8f}")
                assert relative < (.035 if mode == "a4" else .015), (mode, factor, float(relative))
                assert cosine >= .9975, (mode, factor, float(cosine))


@torch.no_grad()
@pytest.mark.parametrize("scale_compression", [None, "csf"])
def test_prefill_a16_crossover_dispatch_determinism_and_decode_parity(scale_compression):
    from types import SimpleNamespace
    from ignition import runtime_patches
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.inkling2.decoder import PreparedLayer
    from hyperflare_recipes.recipes.inkling2.experts import (
        PREFILL_A16_MAX_TOKENS,
        allocate_expert_scale_scratch,
        load_experts,
    )

    snapshot = os.getenv("FLARE_INKLING2_SNAPSHOT")
    if snapshot is None:
        pytest.skip("requires FLARE_INKLING2_SNAPSHOT")
    runtime_patches.apply()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    shard = TensorParallelShard(0, 4)
    manifest = inspect_indexed_checkpoint(Path(snapshot))
    root = "model.language_model.layers.0.mlp.experts"
    scale_scratch = allocate_expert_scale_scratch(device, shard=shard) if scale_compression == "csf" else None
    with DirectWeightLoader(manifest, device, prefixes=(root + ".",)) as loader:
        experts = load_experts(
            loader, 0, shard=shard, scale_compression=scale_compression, scale_scratch=scale_scratch,
        )
    assert experts.plan.prepared_format.packing.value == "mma_packed"
    assert experts.plan.activation.a4_prefill is True
    assert experts.has_csf_blocks is (scale_compression == "csf")

    max_tokens = 3072
    generator = torch.Generator().manual_seed(1901)
    source = (torch.randn(max_tokens, 4608, generator=generator) * 0.125).bfloat16().to(device)
    ids = torch.stack([torch.randperm(384, generator=generator)[:8] for _ in range(max_tokens)]).int().to(device)
    weights = torch.softmax(torch.randn(max_tokens, 8, generator=generator), -1).to(device)

    specs = (
        ("decode", 1, False),
        ("prefill", 128, False),
        ("prefill", PREFILL_A16_MAX_TOKENS, False),
        ("prefill", 3072, True),
    )
    arena = ScratchArena(device)
    with RecordedPreparationSession(device=device, checkpoint=f"inkling2-t22-mma-packed-{scale_compression}",
            workload_schema="inkling2-t22-mma-packed", numerical_policy="default",
            autotune_effort="off", compile_workers=1) as session:
        session.register_scratch(arena)
        ops = {}
        dummy_layer = SimpleNamespace(prefill_a16_max_tokens=PREFILL_A16_MAX_TOKENS)
        example = lambda role, shape, dtype=torch.bfloat16: torch.empty(shape, dtype=dtype, device=device)
        for mode, tokens, expected_a4 in specs:
            routes = SimpleNamespace(ids=ids[:tokens], weights=weights[:tokens])
            op = PreparedLayer._build_experts(
                dummy_layer, source[:tokens], SimpleNamespace(experts=experts), routes,
                tokens=tokens, mode=mode, session=session, workspace=arena,
                name=f"inkling2-{mode}-{tokens}", example=example,
            )
            assert op.plan.query.quant_mode == "w4a16"
            assert op.precision.get("a4_prefill") is expected_a4
            ops[(mode, tokens)] = (op, expected_a4)
        session.tune()
        arena.release_preparation()

        outputs = {}
        for (mode, tokens), (op, expected_a4) in ops.items():
            assert op.plan.selection.config.backend == "w4a16"
            x, row_ids, row_weights = source[:tokens], ids[:tokens], weights[:tokens]
            compiled = compile_forward(lambda op=op, x=x, r=row_ids, w=row_weights: op(x, r, w))
            eager_out = op(x, row_ids, row_weights)
            compiled_out = compiled()
            if mode == "decode":
                assert torch.equal(compiled_out, eager_out), (scale_compression, mode, tokens)
            else:
                comp_rel = float(
                    torch.linalg.vector_norm(compiled_out.float() - eager_out.float())
                    / torch.linalg.vector_norm(eager_out.float())
                )
                assert comp_rel < (5e-3 if expected_a4 else 1e-3), (scale_compression, mode, tokens, comp_rel)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_out = compiled()
            before = torch.cuda.memory_stats()["allocation.all.allocated"]
            graph_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
            assert torch.isfinite(graph_out).all()
            first = graph_out.clone()
            graph_out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            if mode == "decode":
                assert torch.equal(graph_out, first), (scale_compression, mode, tokens, expected_a4)
            else:
                rep_rel = float(
                    torch.linalg.vector_norm(graph_out.float() - first.float())
                    / torch.linalg.vector_norm(first.float())
                )
                assert rep_rel < (5e-3 if expected_a4 else 1e-3), (scale_compression, mode, tokens, expected_a4, rep_rel)
            outputs[(mode, tokens)] = first

        # Prefill W4A16 (128 and 2048) matches decode W4A16 (1) on row 0.
        dec_row = outputs[("decode", 1)][0]
        for tokens in (128, PREFILL_A16_MAX_TOKENS):
            pre_row = outputs[("prefill", tokens)][0]
            rel = float(torch.linalg.vector_norm(pre_row.float() - dec_row.float())
                        / torch.linalg.vector_norm(dec_row.float()))
            cos = float(torch.nn.functional.cosine_similarity(pre_row.float(), dec_row.float(), dim=0))
            assert rel < 0.01, (tokens, rel)
            assert cos > 0.9999, (tokens, cos)
        row_rel = float(torch.linalg.vector_norm(
            outputs[("prefill", 128)][0].float() - outputs[("prefill", PREFILL_A16_MAX_TOKENS)][0].float()
        ) / torch.linalg.vector_norm(outputs[("prefill", 128)][0].float()))
        assert row_rel < 1e-4, row_rel

