# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 vocabulary-parallel sampling, softcapping, padding masks, and top-20 logprobs."""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import vocabulary_logprobs, vocabulary_sampling
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary_sampling import PreparedVocabularyParallelSampling
from hyperflare_recipes.recipes.inkling2 import bootstrap, decoder as inkling_decoder
from hyperflare_recipes.recipes.inkling2.decoder import PreparedDecoder, Scratch
from hyperflare_recipes.recipes.inkling2.vocabulary import PreparedLogits
from ignition.components.completion import CompletionOutputs, LOGPROB_PAIR_FIELDS, MAX_TOP_LOGPROBS, VECTOR_TOKENS_FIELD
from ignition.components.logprobs import PreparedLogprobs
from ignition.components.sampling import (
    DeviceRequestState,
    ERROR,
    FINISHED,
    INVALID_DISTRIBUTION,
    RUNNING,
    RequestAdmission,
)
from ignition.preparation.aot import aot_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession
from tests.components.test_markov_sampling_cuda import philox

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1",
)


class _InProcessGroup:
    """In-process 4-rank collective coordinator executing rank functions on one GPU."""

    def __init__(self, world: int):
        self.world = world
        self.barrier = threading.Barrier(world)
        self.slots: list[torch.Tensor | None] = [None] * world

    def all_gather(self, rank: int, source: torch.Tensor) -> torch.Tensor:
        self.slots[rank] = source.clone()
        self.barrier.wait()
        gathered = torch.cat(self.slots, dim=-1).contiguous()
        self.barrier.wait()
        return gathered

    def run(self, functions):
        outputs = [None] * self.world
        errors: list[BaseException] = []

        def worker(rank):
            try:
                outputs[rank] = functions[rank]()
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)
                self.barrier.abort()

        threads = [threading.Thread(target=worker, args=(rank,)) for rank in range(self.world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        return outputs


class _FakeAllGather:
    """Drop-in replacement for PreparedAllGather over `_InProcessGroup`."""

    def __init__(self, source, output, *, runtime, session, coordinator, name, dependencies=(), has_gate=False):
        del source, output, session, coordinator, name, dependencies
        self.runtime = runtime
        self.has_gate = has_gate

    def functional(self, *, session):
        del session
        return self

    def __call__(self, source, *, gate=None):
        if self.runtime is None:
            return source.clone()
        if self.has_gate and gate is not None and int(gate.item()) == 0:
            return torch.zeros(
                (source.shape[0], source.shape[1] * self.runtime.world_size),
                dtype=source.dtype,
                device=source.device,
            )
        return self.runtime.group.all_gather(self.runtime.rank, source)


class _RankRuntime:
    def __init__(self, group: _InProcessGroup, rank: int):
        self.group = group
        self.rank = rank
        self.world_size = group.world


def _fp64_gumbel_argmax(logits_1d: torch.Tensor, seed: int, offset: int) -> int:
    vocab = logits_1d.numel()
    bits = torch.tensor(
        [philox(seed, (token, offset & 0xFFFFFFFF, offset >> 32, 0x47554D42))[0] for token in range(vocab)],
        dtype=torch.float64,
    )
    uniform = ((bits + 0.5) * 2.0**-32).float().clamp(max=1.0 - 2.0**-24).double()
    noise = -(-torch.log1p(-uniform)).log()
    return int((logits_1d.double().cpu() + noise).argmax().item())


def _decode_top_logprobs(entry: torch.Tensor, count: int) -> list[tuple[int, float]]:
    pairs = []
    for idx in range(count):
        token = int(entry[idx * LOGPROB_PAIR_FIELDS].item())
        lp = float(entry[idx * LOGPROB_PAIR_FIELDS + 1].view(torch.float32).item())
        pairs.append((token, lp))
    return pairs


@pytest.mark.parametrize("batch", [1, 4])
@torch.no_grad()
def test_four_rank_softcapped_vocab_parallel_sampling_matches_reference_and_masks_padding(batch, monkeypatch):
    """4-rank Inkling 2 geometry (valid=200058, local=50304, softcap=30) matches gathered logprobs & exact RNG."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(vocabulary_sampling, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(vocabulary_logprobs, "PreparedAllGather", _FakeAllGather)

    device = torch.device("cuda", 0)
    world = 4
    padded_vocab, valid_vocab = 201024, 200058
    local = TensorParallelShard(0, world).padded_partition(padded_vocab, alignment=64)[1]
    assert local == 50304 and world * local == 201216

    generator = torch.Generator().manual_seed(20261125 + batch)
    hidden_dim = 128
    hidden = (torch.randn((batch, hidden_dim), generator=generator) / 4.0).to(device, torch.bfloat16)
    head_full = (torch.randn((world * local, hidden_dim), generator=generator) / 4.0).to(device, torch.bfloat16)
    # Put extreme weights on padded rows >= valid_vocab to prove they never enter sampling or logprobs.
    head_full[valid_vocab:].fill_(4.0)
    text = SimpleNamespace(hidden=hidden_dim, vocabulary=padded_vocab, valid_vocabulary=valid_vocab, softcap=30.0)

    # Full-vocabulary reference softcapped FP32 logits (exact formula).
    ref_raw = (hidden.float() @ head_full[:valid_vocab].float().T)
    ref_logits = (30.0 * torch.tanh(ref_raw / 30.0)).contiguous()

    # Run reference PreparedLogprobs on gathered logits for exact top-20 comparison.
    capacity = 4
    ref_completion = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + 1), device=device)
    ref_slots = torch.arange(batch, dtype=torch.int32, device=device)
    ref_epochs = torch.full((batch,), 11, dtype=torch.int64, device=device)
    ref_live = torch.tensor([batch], dtype=torch.int32, device=device)
    ref_frame = torch.tensor([0], dtype=torch.int32, device=device)
    ref_completion.requested[:batch] = 1
    if batch > 1:
        # Query explicit token IDs spanning all 4 ranks on row 1 (including boundary token 200057).
        queried = [0, 50303, 50304, 100607, 100608, 150911, 150912, 200057]
        ref_completion.token_id_counts[1] = len(queried)
        ref_completion.token_ids[1, :len(queried)] = torch.tensor(queried, dtype=torch.int32, device=device)
    else:
        queried = None

    group = _InProcessGroup(world)
    rank_states, rank_completions, rank_samplers, rank_logits_ops = [], [], [], []
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"inkling2-vps-4rank-b{batch}",
        workload_schema="inkling2-vps",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        for rank in range(world):
            rt = _RankRuntime(group, rank)
            w_shard = head_full[rank * local:(rank + 1) * local].contiguous()
            logit_op = PreparedLogits(w_shard, text, rank, tokens=batch, session=session, name=f"r{rank}.logits")
            state = DeviceRequestState.allocate(device, vocab_size=valid_vocab, capacity=capacity)
            for row in range(batch):
                adm = RequestAdmission(
                    generation=11,
                    seed=777 + row * 19,
                    max_new_tokens=16,
                    temperature=1.0,
                    top_k=-1,
                    top_p=1.0,
                    min_p=0.0,
                    repetition_penalty=1.15 if row == 0 else 1.0,
                    presence_penalty=0.2 if row == 0 else 0.0,
                    frequency_penalty=0.1 if row == 0 else 0.0,
                    eos_token_ids=(200006,),
                )
                prompt = [5, 50305, 150915, 200057] if row == 0 else [1, 2]
                state.admit(row, adm, prompt, consumed_tokens=len(prompt))
            comp = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + 1), device=device)
            comp.requested[:batch] = 1
            if queried is not None:
                comp.token_id_counts[1] = len(queried)
                comp.token_ids[1, :len(queried)] = torch.tensor(queried, dtype=torch.int32, device=device)
            seq = torch.tensor([1], dtype=torch.int64, device=device)
            local_example = torch.empty((batch, local), dtype=torch.float32, device=device)
            sampler = PreparedVocabularyParallelSampling(
                local_example,
                state,
                ref_slots,
                ref_epochs,
                ref_live,
                comp,
                ref_frame,
                seq,
                start=rank * local,
                runtime=rt,
                logprob_runtime=rt,
                session=session,
                coordinator=None,
                name=f"r{rank}.sampling",
            )
            sampler.prepare()
            sampler.functional(session=session)
            rank_states.append(state)
            rank_completions.append(comp)
            rank_samplers.append(sampler)
            rank_logits_ops.append(logit_op)
        session.tune(show_progress=False)

        # Compute sharded softcapped logits on all 4 ranks and verify exact equivalence with full reference.
        sharded_logits = [op(hidden) for op in rank_logits_ops]
        gathered = torch.cat(sharded_logits, dim=-1)
        torch.testing.assert_close(gathered[:, :valid_vocab], ref_logits, rtol=1e-5, atol=1e-5)
        assert torch.isneginf(gathered[:, valid_vocab:]).all()

        # Inject adversarial +1000 directly into rank 3's padded tail to verify sampler & logprobs also guard VOCAB.
        sharded_logits[3][:, valid_vocab - 3 * local:] = 1000.0

        # Execute all 4 ranks concurrently through PreparedVocabularyParallelSampling.
        group.run([
            (lambda r=rank: rank_samplers[r].run(sharded_logits[r]))
            for rank in range(world)
        ])
        torch.cuda.synchronize()

    # Verify all 4 ranks produced bit-identical request state, sampled tokens, and completion records.
    base_tokens = rank_states[0].pending_token[:batch].tolist()
    for rank in range(1, world):
        assert rank_states[rank].pending_token[:batch].tolist() == base_tokens
        assert torch.equal(rank_states[rank].generated_tokens, rank_states[0].generated_tokens)
        assert torch.equal(rank_states[rank].rng_counter, rank_states[0].rng_counter)
        assert torch.equal(rank_states[rank].status, rank_states[0].status)
        assert torch.equal(rank_completions[rank].records, rank_completions[0].records)
        assert torch.equal(rank_completions[rank].logprobs, rank_completions[0].logprobs)

    for row, token in enumerate(base_tokens):
        assert 0 <= token < valid_vocab
        assert int(rank_states[0].generated_tokens[row].item()) == 1
        assert int(rank_states[0].rng_counter[row].item()) == 1
        assert int(rank_states[0].status[row].item()) == RUNNING

    # Compare against gathered PreparedLogprobs using the exact same chosen tokens.
    for row, token in enumerate(base_tokens):
        ref_completion.records[0, row, 0] = 11
        ref_completion.records[0, row, 8] = 1
        ref_completion.records[0, row, 16] = token
    ref_lp = PreparedLogprobs(
        gathered[:, :valid_vocab].contiguous(), ref_completion, ref_slots, ref_epochs, ref_live, ref_frame
    )
    ref_lp.prepare()
    ref_lp()
    torch.cuda.synchronize()

    for row in range(batch):
        got_entry = rank_completions[0].logprobs[0, row, 0].cpu()
        want_entry = ref_completion.logprobs[0, row, 0].cpu()
        count = (1 + len(queried)) if (queried is not None and row == 1) else (1 + MAX_TOP_LOGPROBS)
        got_pairs = _decode_top_logprobs(got_entry, count)
        want_pairs = _decode_top_logprobs(want_entry, count)
        assert [t for t, _ in got_pairs] == [t for t, _ in want_pairs]
        assert all(0 <= t < valid_vocab for t, _ in got_pairs)
        for (_, glp), (_, wlp) in zip(got_pairs, want_pairs, strict=True):
            assert abs(glp - wlp) < 2e-5


@torch.no_grad()
def test_vocab_parallel_sampling_edge_cases_and_exact_gumbel_rng(monkeypatch):
    """Exact Philox Gumbel-max token match, sample_enabled=0, EOS stop, grammar, and filter rejection."""
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(vocabulary_sampling, "PreparedAllGather", _FakeAllGather)
    monkeypatch.setattr(vocabulary_logprobs, "PreparedAllGather", _FakeAllGather)

    device = torch.device("cuda", 0)
    world, valid_vocab, local, batch, capacity = 4, 505, 128, 4, 4
    group = _InProcessGroup(world)
    torch.manual_seed(99)
    full_logits = torch.randn((batch, valid_vocab), dtype=torch.float32, device=device)

    slots = torch.arange(batch, dtype=torch.int32, device=device)
    epochs = torch.full((batch,), 5, dtype=torch.int64, device=device)
    live = torch.tensor([batch], dtype=torch.int32, device=device)
    frame = torch.tensor([0], dtype=torch.int32, device=device)
    sample_enabled = torch.tensor([1, 0, 1, 1], dtype=torch.int32, device=device)

    # Row 0: normal sampling; Row 1: sample_enabled=0; Row 2: grammar forces EOS token 400; Row 3: invalid top_p=0.9.
    rank_states, rank_comps, rank_samplers = [], [], []
    with RecordedPreparationSession(
        device=device, checkpoint="vps-edges", workload_schema="vps-edges", numerical_policy="default", autotune_effort="off"
    ) as session:
        for rank in range(world):
            rt = _RankRuntime(group, rank)
            state = DeviceRequestState.allocate(device, vocab_size=valid_vocab, capacity=capacity)
            for row in range(batch):
                state.admit(
                    row,
                    RequestAdmission(
                        generation=5,
                        seed=1234 + row,
                        max_new_tokens=10,
                        temperature=1.0,
                        top_k=-1,
                        top_p=0.9 if row == 3 else 1.0,
                        min_p=0.0,
                        eos_token_ids=(400,),
                    ),
                    [1, 2],
                    consumed_tokens=2,
                )
            # Grammar on row 2 permits ONLY token 400 (which lives on rank 3: 3*128 + 16 = 400).
            state.grammar_enabled[2] = 1
            state.grammar_mask[2].zero_()
            state.grammar_mask[2, 400 // 32] = 1 << (400 % 32)
            comp = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + 1), device=device)
            comp.logprobs.fill_(-999)
            seq = torch.tensor([1], dtype=torch.int64, device=device)
            sampler = PreparedVocabularyParallelSampling(
                torch.empty((batch, local), dtype=torch.float32, device=device),
                state, slots, epochs, live, comp, frame, seq,
                start=rank * local, runtime=rt, logprob_runtime=rt,
                session=session, coordinator=None, name=f"r{rank}.edges",
                sample_enabled=sample_enabled,
            )
            sampler.prepare()
            sampler.functional(session=session)
            rank_states.append(state)
            rank_comps.append(comp)
            rank_samplers.append(sampler)

        shards = []
        for rank in range(world):
            shard = torch.full((batch, local), 999.0, dtype=torch.float32, device=device)
            start = rank * local
            covered = min(local, valid_vocab - start)
            shard[:, :covered].copy_(full_logits[:, start:start + covered])
            shards.append(shard)

        group.run([(lambda r=rank: rank_samplers[r].run(shards[r])) for rank in range(world)])
        torch.cuda.synchronize()

    state0 = rank_states[0]
    expected_row0 = _fp64_gumbel_argmax(full_logits[0], seed=1234, offset=0)
    assert int(state0.pending_token[0].item()) == expected_row0
    assert int(state0.status[0].item()) == RUNNING and int(state0.rng_counter[0].item()) == 1
    # Row 1: sample_enabled=0 -> untouched pending (-1), 0 generated, still RUNNING.
    assert int(state0.pending_token[1].item()) == -1 and int(state0.generated_tokens[1].item()) == 0
    assert int(state0.status[1].item()) == RUNNING
    # Row 2: grammar forced EOS token 400 -> FINISHED.
    assert int(state0.pending_token[2].item()) == 400 and int(state0.status[2].item()) == FINISHED
    # Row 3: top_p=0.9 rejected -> ERROR / INVALID_DISTRIBUTION.
    assert int(state0.status[3].item()) == ERROR and int(state0.error_code[3].item()) == INVALID_DISTRIBUTION
    # Gated logprobs (requested all 0) must not touch completion.logprobs.
    assert torch.all(rank_comps[0].logprobs == -999)
    for rank in range(1, world):
        assert torch.equal(rank_states[rank].pending_token, state0.pending_token)
        assert torch.equal(rank_states[rank].status, state0.status)
        assert torch.equal(rank_states[rank].error_code, state0.error_code)


@torch.no_grad()
def test_decoder_generation_and_resume_vocab_parallel_aot_graph_replay(monkeypatch):
    """PreparedDecoder, PreparedGeneration, and InklingResume AOT-compile and replay with zero allocations."""
    from tests.recipes.test_inkling2_row_shards_cuda import (
        Attention, Experts, GLOBAL_LAYERS, HALO, LAYERS, RESIDUAL_BLOCK, TAPS, TOP_K, _stack_weights,
    )

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(inkling_decoder, "PreparedAttention", Attention)
    monkeypatch.setattr(inkling_decoder, "PreparedRoutedExperts", Experts)
    monkeypatch.setattr(inkling_decoder, "LayerCache", SimpleNamespace(of=lambda pool, layer: None))

    device = torch.device("cuda", 0)
    tokens, hidden, experts, vocab, valid_vocab = 128, 512, 64, 256, 248
    generator = torch.Generator().manual_seed(1404)
    text = SimpleNamespace(
        hidden=hidden, experts=experts, experts_per_token=TOP_K, route_scale=2.5,
        residual_block=RESIDUAL_BLOCK, eps=1e-6, convolution_width=HALO + 1,
        vocabulary=vocab, valid_vocabulary=valid_vocab, softcap=30.0,
        local=lambda layer: layer not in GLOBAL_LAYERS,
    )
    shared = _stack_weights(hidden, experts, device, generator)
    marker = SimpleNamespace(rank=0, seen=None)
    weights = SimpleNamespace(
        rank=0, world=1, shard=TensorParallelShard(0, 1),
        config=SimpleNamespace(text=text, draft=SimpleNamespace(taps=TAPS)),
        draft=None,
        embedding=torch.randn((vocab, hidden), generator=generator).to(device, torch.bfloat16),
        embedding_norm=1 + torch.randn((hidden,), generator=generator).to(device, torch.bfloat16) * 0.1,
        head=torch.randn((vocab, hidden), generator=generator).to(device, torch.bfloat16),
        layers=[SimpleNamespace(attention=marker, experts=marker, **layer) for layer in shared["layers"]],
        output_query=shared["output_query"], final_norm=shared["final_norm"],
    )
    histories = {}
    pool = SimpleNamespace(
        backing=torch.zeros((4, 16), dtype=torch.bfloat16, device=device),
        last_hidden=torch.randn((4, hidden), generator=generator).to(device, torch.bfloat16),
        memory_capacity=torch.tensor([3, 8], device=device),
        ring_row_pages=1,
        geometry=SimpleNamespace(ring=128),
        history=lambda layer, name: histories.setdefault(
            (layer, name), torch.zeros((4, HALO, hidden), dtype=torch.bfloat16, device=device)
        ),
    )

    capacity = 4
    requests = DeviceRequestState.allocate(device, vocab_size=valid_vocab, capacity=capacity)
    inputs = BatchInputs.allocate(tokens, 2, device, capacity=capacity)
    completion = CompletionOutputs.allocate((2, capacity, VECTOR_TOKENS_FIELD + 1), device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    sequence = torch.ones(1, dtype=torch.int64, device=device)

    scratch = Scratch.allocate(SimpleNamespace(text=text), weights.shard, tokens, 1, device, vocabulary_parallel=True)
    assert scratch.logits.shape == (1, 0) and scratch.local_logits.shape == (1, vocab)

    with RecordedPreparationSession(
        device=device, checkpoint="inkling2-vps-aot", workload_schema="inkling2-vps-aot", numerical_policy="default", autotune_effort="off"
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        m_term = Metadata.allocate(tokens, 1, 2, device)
        dec_term = PreparedDecoder(
            weights, None, scratch.rows(tokens, 1), m_term, pool, mode="prefill", session=session,
            name="terminal_prefill128", workspace=arena, runtime=None, vocabulary_runtime=None,
            coordinator=None, examples=examples, vocabulary_parallel=True, sample=True,
        )
        assert dec_term.gather is None and dec_term.head is None and dec_term.logits is not None
        batch_term = PreparedBatch(inputs, requests, m_term, mode="prefill", shard=weights.shard, pool=pool)
        gen_term = PreparedGeneration(
            dec_term, batch_term, completion, frame, sequence, runtime=None, coordinator=None,
            session=session, name="terminal_prefill128.generation", workspace=arena,
            sample=True, vocabulary_parallel=True, sampling_runtime=None, logprob_runtime=None,
        )

        m_nonterm = Metadata.allocate(tokens, 1, 2, device)
        dec_nonterm = PreparedDecoder(
            weights, None, scratch.rows(tokens, 1), m_nonterm, pool, mode="prefill", session=session,
            name="prefill128", workspace=arena, runtime=None, vocabulary_runtime=None,
            coordinator=None, examples=examples, vocabulary_parallel=True, sample=False,
        )
        assert dec_nonterm.gather is None and dec_nonterm.logits is None
        batch_nonterm = PreparedBatch(inputs, requests, m_nonterm, mode="prefill", shard=weights.shard, pool=pool)
        gen_nonterm = PreparedGeneration(
            dec_nonterm, batch_nonterm, completion, frame, sequence, runtime=None, coordinator=None,
            session=session, name="prefill128.generation", workspace=arena,
            sample=False, vocabulary_parallel=True, sampling_runtime=None, logprob_runtime=None,
        )
        assert gen_nonterm.completion.gather is None and gen_nonterm.completion.logprobs is None

        resume_vps = bootstrap.InklingResume(
            weights, requests, pool, inputs, completion, frame, sequence, rows=2,
            runtime=None, vocabulary_runtime=None, coordinator=None, session=session,
            name="resume2.vps", workspace=arena, vocabulary_parallel=True,
            sampling_runtime=None, logprob_runtime=None,
        )
        assert gen_term.compilation_variant == "vocabulary_parallel_sample"
        assert gen_nonterm.compilation_variant == "record"
        assert resume_vps.compilation_variant == "vocabulary_parallel_sample"
        session.tune(show_progress=False)

        # AOT compile + capture + zero-allocation replay for both terminal_prefill and InklingResume.
        for label, forward in (("terminal", gen_term), ("nonterm", gen_nonterm), ("resume", resume_vps)):
            compiled = aot_forward(forward)
            requests.admit(0, RequestAdmission(generation=1, seed=42, max_new_tokens=8, temperature=1.0, top_k=-1, top_p=1.0), [1, 2])
            inputs.live_rows.fill_(1)
            inputs.row_slot_ids[0] = 0
            inputs.row_generations[0] = 1
            inputs.request_state_rows[0, 0] = 1
            inputs.page_tables[0].copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
            inputs.query_lengths[0] = 4
            inputs.sample_enabled.fill_(1)
            inputs.token_ids[:4].copy_(torch.tensor([1, 2, 3, 4], device=device))
            completion.requested[0] = 1
            compiled(forward)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with session.capture(), torch.cuda.graph(graph):
                compiled(forward)
            for step in range(2):
                requests.consumed_tokens[0] = 4 if label == "resume" else 0
                requests.pending_token[0] = -1
                requests.status[0] = RUNNING
                requests.generated_tokens[0] = 0
                before_alloc = torch.cuda.memory_stats()["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_stats()["allocation.all.allocated"] == before_alloc
                if label != "nonterm":
                    tok = int(requests.pending_token[0].item())
                    assert 0 <= tok < valid_vocab, f"{label} step={step} status={requests.status[0].item()} err={requests.error_code[0].item()}"
                else:
                    assert int(requests.pending_token[0].item()) == -1
            graph.reset()
