# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 TerminalPrefill catalog split, contract, and non-terminal decoder parity."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import row_shards
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata
from hyperflare_recipes.recipes.inkling2 import bootstrap, contract, decoder as inkling_decoder
from hyperflare_recipes.recipes.inkling2.decoder import PreparedDecoder, PreparedStack, Scratch
from hyperflare_recipes.recipes.inkling2.mini_decoder import PreparedLoopDecoder
from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, RankGeometry
from ignition.components.capacity import prefill_capacities
from ignition.components.completion import CompletionOutputs
from ignition.components.sampling import AdmissionBuffers
from ignition.components.state_transfer import StateCommands
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


@pytest.mark.parametrize("capacities,has_op,expected", [
    (prefill_capacities(8192), True, (8192,)),
    (prefill_capacities(4096), True, (4096,)),
    (prefill_capacities(512), True, (512,)),
    ((128, 256), True, ()),
    (prefill_capacities(8192), False, ()),
    ((), True, ()),
])
def test_terminal_prefill_capacities_selection(capacities, has_op, expected):
    assert bootstrap._terminal_prefill_capacities(capacities, has_terminal_op=has_op) == expected


@pytest.mark.parametrize("cls", [PreparedDecoder, PreparedLoopDecoder])
@pytest.mark.parametrize("mode", ["decode", "verify"])
def test_non_sampling_decoder_rejects_decode_and_verify(cls, mode):
    with pytest.raises(ValueError, match="non-sampling decoders require prefill"):
        cls(None, None, None, None, None, mode=mode, session=None, name="bad", workspace=None,
            runtime=None, vocabulary_runtime=None, coordinator=None, sample=False)


def test_contract_emits_terminal_prefill_operation():
    if not hasattr(p, "TERMINAL_PREFILL"):
        pytest.skip("requires TERMINAL_PREFILL protobuf operation")
    text = SimpleNamespace(
        layers=6, heads=48, kv_heads=8, head_dim=128, hidden=4608, window=1024,
        convolution_width=4, local=lambda layer: layer != 5, global_layers=(5,),
    )
    geometry = RankGeometry.of(text, 4)
    capacity, prefill, vocab = 2, 128, 200058
    pool = ContinuationPool.allocate(text, geometry, capacity + 1, 2, "cpu")
    inputs = BatchInputs.allocate(prefill, 2, "cpu", capacity=capacity)
    admission = AdmissionBuffers.allocate("cpu", vocab_size=vocab, capacity=capacity)
    buffers = dict(
        inputs.buffers(),
        **StateCommands.allocate("cpu", capacity=capacity).buffers(),
        **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
        **CompletionOutputs.allocate((2, capacity, 24), device="cpu").buffers(),
        state_pool=pool.backing,
        memory_capacity=pool.memory_capacity,
        request_pending_token=torch.zeros(capacity, dtype=torch.int64),
        sampling_grammar_mask=torch.zeros((capacity, (vocab + 31) // 32), dtype=torch.int32),
    )
    fields = (*inputs.buffers(), "sampling_grammar_mask")
    signatures = {
        "prefill8192": GraphSignature("prefill", 1, 8192, fields, speculation_enabled=True),
        "terminal_prefill8192": GraphSignature("terminal_prefill", 1, 8192, fields, speculation_enabled=True),
    }
    doc = contract.prepare(signatures, buffers, pool, vocabulary=vocab, vision=False, drafting=False)
    by_name = {graph["graph"]: graph for graph in doc["graphs"]}
    assert by_name["prefill8192"]["kind"] == p.PREFILL
    assert by_name["terminal_prefill8192"]["kind"] == p.TERMINAL_PREFILL
    assert {entry["source"] for entry in by_name["terminal_prefill8192"]["inputs"]} == {
        entry["source"] for entry in by_name["prefill8192"]["inputs"]
    }
    assert by_name["terminal_prefill8192"]["pending_token"] is not None


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("drafting", [False, True])
@torch.no_grad()
def test_multi_chunk_non_terminal_plus_terminal_matches_full_prefill(sharded, drafting, monkeypatch):
    """Non-terminal chunk 0 + terminal chunk 1 equals two full chunks bit-for-bit, with and without drafting."""
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from tests.recipes.test_inkling2_row_shards_cuda import (
        Attention, EdgeGather, Experts, GLOBAL_LAYERS, GatherShards, Group, HALO, LAYERS,
        RESIDUAL_BLOCK, RankRuntime, ReduceScatter, TAPS, TOP_K, _stack_weights,
    )

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(inkling_decoder, "PreparedAttention", Attention)
    monkeypatch.setattr(inkling_decoder, "PreparedRoutedExperts", Experts)
    monkeypatch.setattr(inkling_decoder, "LayerCache", SimpleNamespace(of=lambda pool, layer: None))
    monkeypatch.setattr(row_shards, "PreparedReduceScatter", ReduceScatter)
    monkeypatch.setattr(row_shards, "PreparedGatherShards", GatherShards)
    monkeypatch.setattr(row_shards, "PreparedAllGather", EdgeGather)

    world, tokens, hidden, experts = 4, 256, 512, 64
    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(20261125)
    text = SimpleNamespace(
        hidden=hidden, experts=experts, experts_per_token=TOP_K, route_scale=2.5,
        residual_block=RESIDUAL_BLOCK, eps=1e-6, local=lambda layer: layer not in GLOBAL_LAYERS,
    )
    shared = _stack_weights(hidden, experts, device, generator)
    init_history = {
        (layer, name): torch.randn((3, HALO, hidden), generator=generator).to(device, torch.bfloat16)
        for layer in range(LAYERS) for name in ("attention_convolution", "mlp_convolution")
    }
    chunk0_rows = torch.randn((tokens, hidden), generator=generator).to(device, torch.bfloat16)
    chunk1_rows = torch.randn((tokens, hidden), generator=generator).to(device, torch.bfloat16)
    m = Metadata.allocate(tokens, 1, 1, device)
    group = Group(world)

    def build_pair(need_chunk0_output, session, arena, examples, tag):
        ranks = []
        for rank in range(world):
            runtime = RankRuntime(group, rank)
            marker = SimpleNamespace(rank=rank, seen=None)
            weights = SimpleNamespace(
                config=SimpleNamespace(text=text, draft=SimpleNamespace(taps=TAPS)),
                draft=marker if drafting else None,
                layers=[SimpleNamespace(attention=marker, experts=marker, **layer) for layer in shared["layers"]],
                output_query=shared["output_query"], final_norm=shared["final_norm"],
            )
            histories = {}
            pool = SimpleNamespace(
                memory_capacity=torch.tensor([2, 8]), ring_row_pages=1, geometry=SimpleNamespace(ring=128),
                history=lambda layer, name, h=histories: h.setdefault((layer, name), init_history[layer, name].clone()),
            )
            rows = route_gather = None
            if sharded:
                shards = row_shards.RowShards.of(rank, world, tokens, device, halo=HALO)
                collective = dict(runtime=runtime, session=session, coordinator=None, examples=examples)
                rows = row_shards.RowShardCollectives(shards, hidden, requests=1, name=f"{tag}.r{rank}.rows", **collective)
                route_gather = row_shards.PreparedRouteGather(shards, TOP_K, name=f"{tag}.r{rank}.routes", **collective)
            chunk0 = PreparedStack(
                weights, pool, m, runtime.all_reduce, torch.bfloat16, mode="prefill", tokens=tokens,
                session=session, workspace=arena, name=f"{tag}.r{rank}.c0", examples=examples,
                rows=rows, route_gather=route_gather, need_output=need_chunk0_output,
            )
            chunk1 = PreparedStack(
                weights, pool, m, runtime.all_reduce, torch.bfloat16, mode="prefill", tokens=tokens,
                session=session, workspace=arena, name=f"{tag}.r{rank}.c1", examples=examples,
                rows=rows, route_gather=route_gather, need_output=True,
            )
            ranks.append((chunk0, chunk1, histories))
        return ranks

    with RecordedPreparationSession(device=device, checkpoint="inkling2-terminal-prefill-test",
            workload_schema="inkling2-terminal-prefill", numerical_policy="default", autotune_effort="off") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        full_ranks = build_pair(True, session, arena, examples, "full")
        split_ranks = build_pair(False, session, arena, examples, "split")
        session.tune()

        # Verify output_mix construction contract on non-terminal chunk 0.
        for chunk0, chunk1, _ in split_ranks:
            if drafting:
                assert chunk0.need_output and chunk0.output_mix is not None
            else:
                assert not chunk0.need_output and chunk0.output_mix is None
            assert chunk1.need_output and chunk1.output_mix is not None

        def run_sequence(ranks):
            # Chunk 0: full 256-token non-terminal chunk starting at position 0.
            m.set(torch.tensor([0], device=device), torch.tensor([tokens], dtype=torch.int32, device=device),
                  torch.tensor([1], device=device), torch.zeros((1, 1), dtype=torch.int32, device=device),
                  torch.zeros((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))
            src0 = torch.where((m.positions >= 0)[:, None], chunk0_rows, 0)
            group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
            out0 = group.run([lambda s=c0: s(src0, m) for c0, _, _ in ranks])
            kinds0 = list(group.kinds[0])

            # Chunk 1: partial 190-token terminal chunk continuing at position 256.
            m.set(torch.tensor([tokens], device=device), torch.tensor([190], dtype=torch.int32, device=device),
                  torch.tensor([1], device=device), torch.zeros((1, 1), dtype=torch.int32, device=device),
                  torch.zeros((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))
            src1 = torch.where((m.positions >= 0)[:, None], chunk1_rows, 0)
            group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
            out1 = group.run([lambda s=c1: s(src1, m) for _, c1, _ in ranks])
            return out0, kinds0, out1

        full_out0, full_kinds0, full_out1 = run_sequence(full_ranks)
        split_out0, split_kinds0, split_out1 = run_sequence(split_ranks)

    # Check chunk 0 collective savings and non-terminal outputs.
    if sharded and not drafting:
        assert split_kinds0.count(f"gather_shards{hidden}") == full_kinds0.count(f"gather_shards{hidden}") - 1
    else:
        assert split_kinds0 == full_kinds0

    for rank in range(world):
        split_norm0, split_taps0, _ = split_out0[rank]
        full_norm0, full_taps0, _ = full_out0[rank]
        if drafting:
            assert torch.equal(split_norm0, full_norm0)
            assert len(split_taps0) == len(TAPS)
            for got, want in zip(split_taps0, full_taps0, strict=True):
                assert torch.equal(got, want)
        else:
            assert split_norm0 is None and split_taps0 == []

        # Terminal chunk 1 final hidden, taps, and all layer convolution histories must be bit-exact.
        split_norm1, split_taps1, _ = split_out1[rank]
        full_norm1, full_taps1, _ = full_out1[rank]
        assert torch.equal(split_norm1, full_norm1)
        for got, want in zip(split_taps1, full_taps1, strict=True):
            assert torch.equal(got, want)
        for key, value in split_ranks[rank][2].items():
            assert torch.equal(value, full_ranks[rank][2][key])


@pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1")
@pytest.mark.parametrize("drafting", [False, True])
@torch.no_grad()
def test_prepared_decoder_non_sampling_omits_head_and_gather(drafting, monkeypatch):
    """PreparedDecoder(sample=False) skips PreparedLogits and vocab gather while preserving DSpark taps."""
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from tests.recipes.test_inkling2_row_shards_cuda import (
        Attention, Experts, GLOBAL_LAYERS, HALO, LAYERS, RESIDUAL_BLOCK, TAPS, TOP_K, _stack_weights,
    )

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(inkling_decoder, "PreparedAttention", Attention)
    monkeypatch.setattr(inkling_decoder, "PreparedRoutedExperts", Experts)
    monkeypatch.setattr(inkling_decoder, "LayerCache", SimpleNamespace(of=lambda pool, layer: None))

    tokens, hidden, experts, vocab = 128, 512, 64, 256
    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(77)
    text = SimpleNamespace(
        hidden=hidden, experts=experts, experts_per_token=TOP_K, route_scale=2.5,
        residual_block=RESIDUAL_BLOCK, eps=1e-6, convolution_width=HALO + 1,
        vocabulary=vocab, valid_vocabulary=vocab - 8, softcap=30.0,
        local=lambda layer: layer not in GLOBAL_LAYERS,
    )
    shared = _stack_weights(hidden, experts, device, generator)
    marker = SimpleNamespace(rank=0, seen=None)
    weights = SimpleNamespace(
        rank=0, world=1,
        config=SimpleNamespace(text=text, draft=SimpleNamespace(taps=TAPS)),
        draft=marker if drafting else None,
        embedding=torch.randn((vocab, hidden), generator=generator).to(device, torch.bfloat16),
        embedding_norm=1 + torch.randn((hidden,), generator=generator).to(device, torch.bfloat16) * 0.1,
        head=torch.randn((vocab, hidden), generator=generator).to(device, torch.bfloat16),
        layers=[SimpleNamespace(attention=marker, experts=marker, **layer) for layer in shared["layers"]],
        output_query=shared["output_query"], final_norm=shared["final_norm"],
    )
    init_history = {
        (layer, name): torch.randn((3, HALO, hidden), generator=generator).to(device, torch.bfloat16)
        for layer in range(LAYERS) for name in ("attention_convolution", "mlp_convolution")
    }
    def make_pool():
        histories = {}
        return histories, SimpleNamespace(
            memory_capacity=torch.tensor([2, 8]), ring_row_pages=1, geometry=SimpleNamespace(ring=128),
            history=lambda layer, name, h=histories: h.setdefault((layer, name), init_history[layer, name].clone()),
        )

    m = Metadata.allocate(tokens, 1, 1, device)
    scratch = Scratch(
        torch.zeros((1, text.valid_vocabulary), dtype=torch.float32, device=device),
        torch.zeros((1, vocab), dtype=torch.float32, device=device),
        tokens,
    )
    with RecordedPreparationSession(device=device, checkpoint="inkling2-decoder-non-sample",
            workload_schema="inkling2-decoder-non-sample", numerical_policy="default", autotune_effort="off") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        full_hist, full_pool = make_pool()
        nosamp_hist, nosamp_pool = make_pool()
        full_dec = PreparedDecoder(weights, None, scratch, m, full_pool, mode="prefill", session=session,
            name="full", workspace=arena, runtime=None, vocabulary_runtime=None, coordinator=None,
            examples=examples, sample=True)
        nosamp_dec = PreparedDecoder(weights, None, scratch, m, nosamp_pool, mode="prefill", session=session,
            name="nosamp", workspace=arena, runtime=None, vocabulary_runtime=None, coordinator=None,
            examples=examples, sample=False)
        session.tune()

        assert full_dec.logits is not None and full_dec.gather is not None and full_dec.head is not None
        assert nosamp_dec.logits is None and nosamp_dec.gather is None and nosamp_dec.head is None
        assert (nosamp_dec.stack.output_mix is not None) is drafting

        tok = torch.randint(0, vocab - 8, (1, tokens), generator=generator, dtype=torch.int64).to(device)
        m.set(torch.tensor([0], device=device), torch.tensor([97], dtype=torch.int32, device=device),
              torch.tensor([1], device=device), torch.zeros((1, 1), dtype=torch.int32, device=device),
              tok, torch.tensor([1], device=device))
        full_hidden, full_logits, full_aux, _ = full_dec(m)
        ns_hidden, ns_logits, ns_aux, _ = nosamp_dec(m)

    assert full_hidden is not None and full_logits is not None
    assert ns_hidden is None and ns_logits is None
    if drafting:
        assert torch.equal(ns_aux, full_aux)
    else:
        assert ns_aux is None and full_aux is None
    for key, value in nosamp_hist.items():
        assert torch.equal(value, full_hist[key])
