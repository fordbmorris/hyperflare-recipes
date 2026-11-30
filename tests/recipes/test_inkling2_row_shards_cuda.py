# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Row-sharded Inkling 2 prefill layers equal the replicated layers bit for bit, without a checkpoint.

One GPU runs every rank of a tensor-parallel group in turn, twice: with the row-local stages
replicated on every rank, and with them sharded by rows. The RoCEnante transport is replaced by a
group whose collectives exchange the ranks' actual operands: reductions sum them in FP32 in rank
order, gathers copy them. Attention and the routed experts, which are sharded by column and not by
row, are replaced by rank-dependent functions that read every row of their inputs, so a row that a
gather misplaced changes the following reduction. The layers, the stack, the row-shard collectives,
the mixtures, convolutions, router projection and router are the production ones with synthetic
weights. One case also compiles one rank's sharded forward, captures it in a CUDA graph and replays
it against the operands its peers exchanged.
"""

import os
import threading
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components import collectives
from hyperflare_recipes.components import row_shards
from hyperflare_recipes.components.paged_batch import Metadata

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                                reason="requires an explicitly assigned CUDA device and FLARE_RUN_CUDA_TESTS=1")

LAYERS, RESIDUAL_BLOCK, GLOBAL_LAYERS, TAPS, HALO, TOP_K = 5, 2, (1, 4), (2, 4, 5), 3, 8


class Group:
    """Ranks of one group taking turns on one GPU; a collective completes when every rank has entered it.

    Every exchange is logged. `replay` then runs one rank alone: each of its collectives combines
    its live operand with the operands its peers contributed to the logged exchange of that kind
    whose operand from this rank has the same bits. A compiled forward may order independent
    collectives differently from the eager forward, identically on every rank, so exchanges are
    matched by content and not by ordinal. `replay_order` repeats the matched order without reading
    operands, as CUDA graph capture requires.
    """

    def __init__(self, world):
        self.world = world
        self.turn = threading.Lock()
        self.barrier = threading.Barrier(world)
        self.operands = [None] * world
        self.kinds = [[] for _ in range(world)]
        self.log = [[] for _ in range(world)]
        self.replayed = self.ordered = None
        self.order = []

    def replay(self, rank):
        self.replayed, self.ordered, self.order = list(self.log[rank]), None, []

    def replay_order(self):
        self.replayed, self.ordered = None, iter(self.order)

    def exchange(self, rank, kind, operand):
        if self.ordered is not None:
            logged_kind, operands = next(self.ordered)
            assert logged_kind == kind
            return [operand if peer == rank else value for peer, value in enumerate(operands)]
        if self.replayed is not None:
            for index, (logged_kind, operands) in enumerate(self.replayed):
                if (logged_kind == kind and operands[rank].shape == operand.shape
                        and torch.equal(operands[rank].view(torch.int16), operand.view(torch.int16))):
                    self.order.append(self.replayed.pop(index))
                    return [operand if peer == rank else value for peer, value in enumerate(operands)]
            raise AssertionError(f"rank {rank} launched a {kind} whose operand no logged exchange holds")
        self.kinds[rank].append(kind)
        self.operands[rank] = operand
        self.turn.release()
        try:
            self.barrier.wait()
            operands = list(self.operands)
            self.barrier.wait()
        finally:
            self.turn.acquire()
        self.log[rank].append((kind, operands))
        return operands

    def reduce(self, rank, kind, source):
        total = None
        for operand in self.exchange(rank, kind, source):
            total = operand.float() if total is None else total + operand.float()
        return total.to(source.dtype)

    def run(self, forwards):
        results, errors = [None] * self.world, []

        def rank_main(rank):
            with self.turn:
                try:
                    with torch.no_grad():
                        results[rank] = forwards[rank]()
                    torch.cuda.synchronize()
                except BaseException as error:
                    errors.append(error)
                    self.barrier.abort()

        threads = [threading.Thread(target=rank_main, args=(rank,)) for rank in range(self.world)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        assert all(kinds == self.kinds[0] for kinds in self.kinds)
        return results


class RankRuntime:
    """One rank's transport: the operations the prepared collectives launch, over the group's exchange."""

    def __init__(self, group, rank):
        self.group, self.rank, self.world_size = group, rank, group.world

    def reduce_scatter(self, source, *, out, plan):
        rows = out.shape[0]
        out.copy_(self.group.reduce(self.rank, "reduce_scatter", source)[self.rank * rows:(self.rank + 1) * rows])

    def gather_shards(self, source, *, out, plan):
        out.copy_(torch.cat(self.group.exchange(self.rank, f"gather_shards{source.shape[1]}", source)))

    def all_gather(self, source, *, dim, out, plan):
        out.copy_(torch.cat(self.group.exchange(self.rank, "all_gather", source), dim=dim))

    def all_reduce(self, source):
        return self.group.reduce(self.rank, "all_reduce", source)


def _bind(component, runtime, output):
    component.runtime, component.output, component.single, component.dma, component.pcie, component.plan = runtime, output, False, False, False, None
    component.concurrent_input = None
    component.handle = next(collectives._HANDLES)
    collectives._OWNERS[component.handle] = component


class ReduceScatter(collectives.PreparedReduceScatter):
    def __init__(self, source, output, *, runtime, session, coordinator, name):
        assert source.dtype == torch.bfloat16 and output.is_contiguous()
        assert output.shape == (source.shape[0] // runtime.world_size, source.shape[1])
        _bind(self, runtime, output)


class GatherShards(collectives.PreparedGatherShards):
    def __init__(self, source, output, *, runtime, session, coordinator, name):
        assert source.dtype == torch.bfloat16 and source.shape[1] * 2 % 16 == 0 and output.is_contiguous()
        assert output.shape == (source.shape[0] * runtime.world_size, source.shape[1])
        _bind(self, runtime, output)


class EdgeGather(collectives.PreparedAllGather):
    def __init__(self, source, output, *, runtime, session, coordinator, name, dependencies=()):
        assert source.dtype == torch.bfloat16 and source.shape[1] * 2 % 16 == 0
        assert output.shape == (source.shape[0], source.shape[1] * runtime.world_size)
        _bind(self, runtime, output)
        self.roce, self.gated, self.dependencies = True, False, []


class Attention:
    """A rank's attention partial sums as a function of every row of every input stream."""

    def __init__(self, layer, weights, text, cache, metadata, **kwargs):
        self.layer, self.rank, self.marker = layer, weights.rank, weights

    def attend(self, streams, metadata):
        if self.marker.seen is not None:
            self.marker.seen[self.layer, "streams"] = streams
        mixed = sum(stream.float() for stream in streams)
        partial = mixed * (.25 + .125 * self.rank) + mixed.roll(1 + self.rank, 0) * .0625
        return None, partial.to(torch.bfloat16), None


@torch.library.custom_op("flare_test::row_shard_experts", mutates_args=())
def _synthetic_experts(source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, rank: int) -> torch.Tensor:
    value = source.float()
    partial = (value * weights.sum(1, keepdim=True) * (.5 + .25 * rank)
               + ids.float().sum(1, keepdim=True) * 2 ** -12 + value.roll(2, 0) * .03125)
    return partial.to(torch.bfloat16)


@_synthetic_experts.register_fake
def _fake_synthetic_experts(source, ids, weights, rank):
    return torch.empty_like(source, dtype=torch.bfloat16)


class Experts:
    """A rank's expert partial sums as a function of every row's input, expert IDs and weights."""

    def __init__(self, source, weights, ids, route_weights, partial, *, name, **kwargs):
        self.name, self.rank, self.marker = name.split(".", 2)[2], weights.rank, weights

    def functional(self, *, session):
        return self

    def __call__(self, source, ids, weights):
        if self.marker.seen is not None:
            self.marker.seen[self.name] = (source, ids, weights)
        return _synthetic_experts(source, ids, weights, self.rank)


def _stack_weights(hidden, experts, device, generator):
    def random(*shape, scale=1., dtype=torch.float32):
        return (torch.randn(shape, generator=generator) * scale).to(device=device, dtype=dtype)

    layers = []
    for layer in range(LAYERS):
        streams = 3 if layer in GLOBAL_LAYERS else 1
        layers.append(dict(router=random(experts, hidden, scale=hidden ** -.5, dtype=torch.bfloat16),
            correction=random(experts, scale=.1),
            attention_convolution=random(hidden, 1, HALO + 1, scale=.3),
            mlp_convolution=random(hidden, 1, HALO + 1, scale=.3),
            input_norms=tuple(1 + random(hidden, scale=.1, dtype=torch.bfloat16) for _ in range(streams)),
            mlp_norm=1 + random(hidden, scale=.1, dtype=torch.bfloat16),
            attention_query=None if layer == 0 else random(streams, hidden, scale=hidden ** -.5).contiguous(),
            mlp_query=random(1, hidden, scale=hidden ** -.5)))
    return dict(layers=layers, output_query=random(1, hidden, scale=hidden ** -.5),
                final_norm=1 + random(hidden, scale=.1, dtype=torch.bfloat16))


def _rank_stack(shared, text, history, metadata, rank, group, *, sharded, tokens, session, arena, examples, device):
    from hyperflare_recipes.recipes.inkling2.decoder import PreparedStack

    seen, runtime = {}, RankRuntime(group, rank)
    marker = SimpleNamespace(rank=rank, seen=seen)
    weights = SimpleNamespace(config=SimpleNamespace(text=text, draft=SimpleNamespace(taps=TAPS)), draft=marker,
        layers=[SimpleNamespace(attention=marker, experts=marker, **layer) for layer in shared["layers"]],
        output_query=shared["output_query"], final_norm=shared["final_norm"])
    histories = {}
    pool = SimpleNamespace(memory_capacity=torch.tensor([2, 8]), ring_row_pages=1, geometry=SimpleNamespace(ring=128),
        history=lambda layer, name: histories.setdefault((layer, name), history[layer, name].clone()))
    rows = route_gather = None
    if sharded:
        shards = row_shards.RowShards.of(rank, group.world, tokens, device, halo=HALO)
        collective = dict(runtime=runtime, session=session, coordinator=None, examples=examples)
        rows = row_shards.RowShardCollectives(shards, text.hidden, requests=1, name=f"rank{rank}.rows", **collective)
        route_gather = row_shards.PreparedRouteGather(shards, TOP_K, name=f"rank{rank}.routes", **collective)
    stack = PreparedStack(weights, pool, metadata, runtime.all_reduce, torch.bfloat16, mode="prefill", tokens=tokens,
        session=session, workspace=arena, name=f"rank{rank}.stack{int(sharded)}", examples=examples, rows=rows,
        route_gather=route_gather)
    stack.marker = marker
    return stack, seen, histories


def _compiled_replay(stack, histories, history, expected, expected_histories, source, m, group, rank, session):
    """One rank's sharded forward, compiled and captured, equals its eager result on every replay."""
    from ignition.preparation.compilation import compile_forward

    def restore():
        for key, value in histories.items():
            value.copy_(history[key])

    def check(result):
        normalized, taps, _ = result
        assert torch.equal(normalized, expected[0])
        assert all(torch.equal(got, want) for got, want in zip(taps, expected[1], strict=True))
        assert all(torch.equal(value, expected_histories[key]) for key, value in histories.items())

    stack.marker.seen = None
    restore()
    group.replay(rank)
    compiled = compile_forward(lambda: stack(source, m))
    restore()
    group.replay(rank)
    check(compiled())
    assert not group.replayed
    restore()
    group.replay_order()
    graph = torch.cuda.CUDAGraph()
    with session.capture(), torch.cuda.graph(graph):
        result = compiled()
    for _ in range(3):
        for value in (result[0], *result[1]):
            value.fill_(float("nan"))
        restore()
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
        check(result)
    graph.reset()


# World size, chunk capacity, hidden width, experts, live rows and the chunk's first position: the
# model's geometry with a full and a padded chunk at a nonzero start, then smaller chunks whose
# live rows end one row past a shard boundary, inside the first shard's first rows, and nowhere.
# The last argument selects a rank whose sharded forward is also compiled and replayed.
@pytest.mark.parametrize("world,tokens,hidden,experts,live,start,compiled_rank", [
    (4, 2048, 4608, 384, 2048, 0, None), (4, 2048, 4608, 384, 1500, 8192, None), (4, 256, 512, 64, 65, 3, 1),
    (2, 256, 512, 64, 2, 0, None), (4, 256, 512, 64, 130, 0, None), (4, 256, 512, 64, 0, 0, None)])
@torch.no_grad()
def test_row_sharded_layers_match_replicated_layers(world, tokens, hidden, experts, live, start, compiled_rank,
                                                    monkeypatch):
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession
    from hyperflare_recipes.recipes.inkling2 import decoder

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(decoder, "PreparedAttention", Attention)
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", Experts)
    monkeypatch.setattr(decoder, "LayerCache", SimpleNamespace(of=lambda pool, layer: None))
    monkeypatch.setattr(row_shards, "PreparedReduceScatter", ReduceScatter)
    monkeypatch.setattr(row_shards, "PreparedGatherShards", GatherShards)
    monkeypatch.setattr(row_shards, "PreparedAllGather", EdgeGather)
    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(1115)
    text = SimpleNamespace(hidden=hidden, experts=experts, experts_per_token=TOP_K, route_scale=2.5,
        residual_block=RESIDUAL_BLOCK, eps=1e-6, local=lambda layer: layer not in GLOBAL_LAYERS)
    shared = _stack_weights(hidden, experts, device, generator)
    history = {(layer, name): torch.randn((3, HALO, hidden), generator=generator).to(device, torch.bfloat16)
               for layer in range(LAYERS) for name in ("attention_convolution", "mlp_convolution")}
    m = Metadata.allocate(tokens, 1, 1, device)
    hidden_rows = torch.randn((tokens, hidden), generator=generator).to(device, torch.bfloat16)
    group = Group(world)
    with RecordedPreparationSession(device=device, checkpoint="inkling2-row-shards",
            workload_schema="inkling2-row-shards", numerical_policy="default", autotune_effort="off") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        variants = {sharded: [_rank_stack(shared, text, history, m, rank, group, sharded=sharded, tokens=tokens,
                                          session=session, arena=arena, examples=examples, device=device)
                              for rank in range(world)] for sharded in (False, True)}
        session.tune()
        m.set(torch.tensor([start], device=device), torch.tensor([live], dtype=torch.int32, device=device),
              torch.tensor([1], device=device), torch.zeros((1, 1), dtype=torch.int32, device=device),
              torch.zeros((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))
        source = torch.where((m.positions >= 0)[:, None], hidden_rows, 0)
        results = {}
        for sharded, ranks in variants.items():
            group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
            results[sharded] = group.run([lambda stack=stack: stack(source, m) for stack, _, _ in ranks])
            kinds = group.kinds[0]
            if sharded:
                # Per layer: one row gather per attention stream after the first layer, two
                # reduce-scatters each followed by an edge exchange, the route gather and the expert
                # input gather; then one gather per tap before a layer and the final gather.
                assert kinds.count("reduce_scatter") == kinds.count("all_gather") == 2 * LAYERS
                assert kinds.count(f"gather_shards{4 * TOP_K}") == LAYERS
                streams = sum(3 if layer in GLOBAL_LAYERS else 1 for layer in range(1, LAYERS))
                assert kinds.count(f"gather_shards{hidden}") == streams + LAYERS + len(TAPS)
                assert "all_reduce" not in kinds
            else:
                assert kinds == ["all_reduce"] * (2 * LAYERS)
        if compiled_rank is not None:
            stack, _, histories = variants[True][compiled_rank]
            expected_histories = {key: value.clone() for key, value in histories.items()}
            _compiled_replay(stack, histories, history, results[True][compiled_rank], expected_histories, source, m,
                             group, compiled_rank, session)

    reference, reference_seen, reference_histories = results[False][0], variants[False][0][1], variants[False][0][2]
    normalized, taps, _ = reference
    assert len(taps) == len(TAPS) and torch.isfinite(normalized).all()
    assert bool(normalized[:live].any()) == (live > 0) and not normalized[live:].any()
    for sharded, ranks in variants.items():
        for rank, (_, seen, histories) in enumerate(ranks):
            actual, actual_taps, _ = results[sharded][rank]
            assert torch.equal(actual, normalized), (sharded, rank)
            for index, (got, want) in enumerate(zip(actual_taps, taps, strict=True)):
                assert torch.equal(got, want), (sharded, rank, index)
            assert seen.keys() == reference_seen.keys()
            for key, values in seen.items():
                for got, want in zip(values, reference_seen[key], strict=True):
                    # NaN-free integers and floats: IDs, route weights, attention streams and expert inputs.
                    assert got.dtype == want.dtype and torch.equal(got, want), (sharded, rank, key)
            for key, value in histories.items():
                assert torch.equal(value, reference_histories[key]), (sharded, rank, key)
                assert torch.equal(value[0], history[key][0]) and torch.equal(value[2], history[key][2])
                assert (live > 0) or torch.equal(value, history[key])
    routes = reference_seen["layer0.experts"]
    assert bool((routes[1][:live] >= 0).all()) and bool((routes[1][live:] == -1).all())


@pytest.mark.parametrize("live", [256, 130, 65, 1, 0])
@torch.no_grad()
def test_sharded_dspark_context_matches_replicated_bit_exact(live, monkeypatch):
    """Per-shard DSpark mix_features + gather matches replicated taps bit-for-bit with 3 fewer shard gathers."""
    from hyperflare_recipes.recipes.inkling2 import dspark
    from hyperflare_recipes.recipes.inkling2.dspark_state import mix_features
    from ignition.preparation.compilation import compile_forward
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(row_shards, "PreparedReduceScatter", ReduceScatter)
    monkeypatch.setattr(row_shards, "PreparedGatherShards", GatherShards)
    monkeypatch.setattr(row_shards, "PreparedAllGather", EdgeGather)

    world, tokens, hidden, n_taps, n_draft = 4, 256, 512, 8, 5
    kv_heads_per_rank, head_dim, window, page_tokens = 2, 128, 1024, 128
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(20261127 + live)
    taps_full = [torch.randn((tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16) for _ in range(n_taps)]
    aux_full = torch.stack(taps_full, dim=1)
    alpha = torch.randn((n_draft + 1, n_taps), generator=gen, device=device, dtype=torch.float32) * 0.25
    context_norms = [1 + torch.randn((hidden,), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
                     for _ in range(n_draft)]
    recurrent_norm = 1 + torch.randn((hidden,), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
    context_kvs = [torch.randn((2 * kv_heads_per_rank * head_dim, hidden), generator=gen, device=device,
                               dtype=torch.bfloat16) * (hidden ** -0.5) for _ in range(n_draft)]
    key_norms = [1 + torch.randn((head_dim,), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
                 for _ in range(n_draft)]

    m = Metadata.allocate(tokens, 1, tokens // page_tokens + 1, device)
    m.set(torch.tensor([0], device=device), torch.tensor([live], dtype=torch.int32, device=device),
          torch.tensor([1], device=device), torch.arange(tokens // page_tokens + 1, dtype=torch.int32, device=device)[None],
          torch.zeros((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))

    group = Group(world)
    draft_cfg = SimpleNamespace(
        window=window, kv_heads=kv_heads_per_rank * world, head_dim=head_dim, theta=10000.0,
        local_layers=(0, 1, 3, 4), text={"rms_norm_eps": 1e-6},
    )
    draft_weights = SimpleNamespace(
        alpha=alpha,
        recurrent=SimpleNamespace(context_norm=recurrent_norm),
        layers=[SimpleNamespace(context_kv=context_kvs[i], context_key_norm=key_norms[i],
                                context_norm=context_norms[i]) for i in range(n_draft)],
    )

    def make_pool():
        local_k = {i: torch.zeros((3, window, kv_heads_per_rank, head_dim), dtype=torch.bfloat16, device=device)
                   for i in (0, 1, 3, 4)}
        local_v = {i: torch.zeros_like(local_k[i]) for i in (0, 1, 3, 4)}
        global_k = torch.zeros((4, page_tokens, kv_heads_per_rank, head_dim), dtype=torch.bfloat16, device=device)
        global_v = torch.zeros_like(global_k)
        rnn = torch.zeros((3, hidden), dtype=torch.bfloat16, device=device)
        def reserved(name):
            if name == "draft.rnn_context":
                return rnn
            idx, role = name.removeprefix("draft").split(".")
            return local_k[int(idx)] if role == "key" else local_v[int(idx)]
        return SimpleNamespace(
            reserved_region=reserved,
            key=lambda i, draft=False: global_k,
            value=lambda i, draft=False: global_v,
            local_k=local_k, local_v=local_v, global_k=global_k, global_v=global_v, rnn=rnn,
        )

    class _RowReduce:
        def __init__(self, runtime):
            self.runtime = runtime
        def __call__(self, x):
            return self.runtime.all_reduce(x)

    with RecordedPreparationSession(device=device, checkpoint="inkling2-d12-test",
            workload_schema="inkling2-d12", numerical_policy="default", autotune_effort="off") as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        ref_pools, sharded_pools = [], []
        ref_ctxs, sharded_ctxs = [], []
        for rank in range(world):
            runtime = RankRuntime(group, rank)
            weights = SimpleNamespace(
                config=SimpleNamespace(text={"hidden_size": hidden}, draft=draft_cfg),
                draft=draft_weights,
                shard=SimpleNamespace(world_size=world),
            )
            rp, sp = make_pool(), make_pool()
            ref_pools.append(rp)
            sharded_pools.append(sp)
            ref_ctxs.append(dspark.PreparedContext(
                weights, aux_full, m, rp, session=session, name=f"ref.r{rank}", workspace=arena, examples=examples
            ).functional())
            shards = row_shards.RowShards.of(rank, world, tokens, device, halo=HALO)
            rows = row_shards.RowShardCollectives(
                shards, hidden, requests=1, runtime=runtime, session=session, coordinator=None,
                name=f"sh.r{rank}.rows", examples=examples,
            )
            aux_shard = aux_full.index_select(0, shards.own_rows)
            sharded_ctxs.append((
                dspark.PreparedContext(
                    weights, aux_shard, m, sp, session=session, name=f"sh.r{rank}",
                    workspace=arena, examples=examples, row_shards=rows, row_reduce=_RowReduce(runtime),
                ).functional(),
                aux_shard,
            ))
        session.tune()

        # Run replicated reference (equivalent to 8 tap gathers + replicated context)
        for rank in range(world):
            ref_ctxs[rank](aux_full, m.lengths, m)
        torch.cuda.synchronize()

        # Run sharded D12 context across all 4 ranks
        group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
        group.run([lambda ctx=ctx, ax=ax: ctx(ax, m.lengths, m) for ctx, ax in sharded_ctxs])
        kinds = group.kinds[0]
        assert kinds.count(f"gather_shards{hidden}") == n_draft  # 5 instead of 8!
        assert kinds.count("all_reduce") == 1  # single 1-row rnn_context reduction

        for rank in range(world):
            rp, sp = ref_pools[rank], sharded_pools[rank]
            assert torch.equal(sp.global_k, rp.global_k), f"rank {rank} global_k mismatch"
            assert torch.equal(sp.global_v, rp.global_v), f"rank {rank} global_v mismatch"
            assert torch.equal(sp.rnn, rp.rnn), f"rank {rank} rnn_context mismatch"
            for i in (0, 1, 3, 4):
                assert torch.equal(sp.local_k[i], rp.local_k[i]), f"rank {rank} layer {i} local_k mismatch"
                assert torch.equal(sp.local_v[i], rp.local_v[i]), f"rank {rank} layer {i} local_v mismatch"


class CausalSyntheticAttention:
    """Rank-dependent causal attention over [0..t] so splitting into [0..half) + [half..M) is strictly checked."""

    def __init__(self, layer, weights, text, cache, metadata, *, tokens, **kwargs):
        self.layer, self.rank, self.marker, self.tokens = layer, weights.rank, weights, tokens

    def attend(self, streams, metadata):
        mixed = sum(stream.float() for stream in streams)
        live = (metadata.positions >= 0)[:, None]
        mixed = torch.where(live, mixed, 0.0)
        partial = mixed * (.25 + .125 * self.rank)
        return None, partial.to(torch.bfloat16), None


@torch.library.custom_op("flare_test::row_local_experts", mutates_args=())
def _row_local_experts(source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, rank: int) -> torch.Tensor:
    value = source.float()
    partial = value * weights.sum(1, keepdim=True) * (.5 + .25 * rank) + ids.float().sum(1, keepdim=True) * 2 ** -12
    return partial.to(torch.bfloat16)


@_row_local_experts.register_fake
def _fake_row_local_experts(source, ids, weights, rank):
    return torch.empty_like(source, dtype=torch.bfloat16)


class RowLocalExperts:
    """Row-independent expert partial sums so monolithic M and split M/2 + M/2 match bit-for-bit."""

    def __init__(self, source, weights, ids, route_weights, partial, *, name, **kwargs):
        self.name, self.rank, self.marker = name.split(".", 2)[2], weights.rank, weights

    def functional(self, *, session):
        return self

    def __call__(self, source, ids, weights):
        return _row_local_experts(source, ids, weights, self.rank)


@pytest.mark.parametrize("split_moe", [False, True])
@pytest.mark.parametrize("live,start,compiled_rank", [
    (256, 0, 1),
    (130, 0, None),
    (129, 5, None),
    (128, 3, None),
    (127, 0, None),
    (65, 3, None),
    (2, 0, None),
    (0, 0, None),
])
@torch.no_grad()
def test_pipelined_row_sharded_stack_matches_replicated_bit_exact(split_moe, live, start, compiled_rank, monkeypatch):
    """Two-way pipelined row-sharded PreparedStack (both monolithic and split MoE) matches replicated bit-for-bit."""
    from hyperflare_recipes.recipes.inkling2 import decoder
    from hyperflare_recipes.recipes.inkling2.prefill_pipeline import PipelinedPrefillConfig
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(decoder, "PreparedAttention", CausalSyntheticAttention)
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", RowLocalExperts)
    monkeypatch.setattr(decoder, "LayerCache", SimpleNamespace(of=lambda pool, layer: None))
    monkeypatch.setattr(row_shards, "PreparedReduceScatter", ReduceScatter)
    monkeypatch.setattr(row_shards, "PreparedGatherShards", GatherShards)
    monkeypatch.setattr(row_shards, "PreparedAllGather", EdgeGather)

    world, tokens, hidden, experts = 4, 256, 512, 64
    half = tokens // 2
    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(20261130 + int(split_moe) * 1000 + live)
    text = SimpleNamespace(
        hidden=hidden, experts=experts, experts_per_token=TOP_K, route_scale=2.5,
        residual_block=RESIDUAL_BLOCK, eps=1e-6, local=lambda layer: layer not in GLOBAL_LAYERS,
    )
    shared = _stack_weights(hidden, experts, device, generator)
    history = {(layer, name): torch.randn((3, HALO, hidden), generator=generator).to(device, torch.bfloat16)
               for layer in range(LAYERS) for name in ("attention_convolution", "mlp_convolution")}
    m = Metadata.allocate(tokens, 1, 1, device)
    hidden_rows = torch.randn((tokens, hidden), generator=generator).to(device, torch.bfloat16)
    group = Group(world)
    pipe_cfg = PipelinedPrefillConfig(split_moe=split_moe, moe_reserve_sms=0)

    def make_stack(rank, *, pipelined, session, arena, examples):
        runtime = RankRuntime(group, rank)
        marker = SimpleNamespace(rank=rank, seen=None)
        weights = SimpleNamespace(
            config=SimpleNamespace(text=text, draft=SimpleNamespace(taps=TAPS)), draft=marker,
            layers=[SimpleNamespace(attention=marker, experts=marker, **layer) for layer in shared["layers"]],
            output_query=shared["output_query"], final_norm=shared["final_norm"],
        )
        histories = {}
        pool = SimpleNamespace(
            memory_capacity=torch.tensor([2, 8]), ring_row_pages=1, geometry=SimpleNamespace(ring=128),
            history=lambda layer, name: histories.setdefault((layer, name), history[layer, name].clone()),
        )
        rows = route_gather = None
        if pipelined:
            shards = row_shards.RowShards.of(rank, group.world, half, device, halo=HALO)
            collective = dict(runtime=runtime, session=session, coordinator=None, examples=examples)
            rows = row_shards.RowShardCollectives(shards, text.hidden, requests=1, name=f"p.r{rank}.rows", **collective)
            route_gather = row_shards.PreparedRouteGather(shards, TOP_K, name=f"p.r{rank}.routes", **collective)
        stack = decoder.PreparedStack(
            weights, pool, m, runtime.all_reduce, torch.bfloat16, mode="prefill", tokens=tokens,
            session=session, workspace=arena, name=f"p.r{rank}.stack{int(pipelined)}",
            examples=examples, rows=rows, route_gather=route_gather,
            pipeline=pipe_cfg if pipelined else None,
        )
        stack.marker = marker
        return stack, histories

    with RecordedPreparationSession(
        device=device, checkpoint="inkling2-pipelined-row-shards",
        workload_schema="inkling2-pipelined-row-shards", numerical_policy="default", autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        ref_ranks = [make_stack(r, pipelined=False, session=session, arena=arena, examples=examples) for r in range(world)]
        pipe_ranks = [make_stack(r, pipelined=True, session=session, arena=arena, examples=examples) for r in range(world)]
        session.tune()
        m.set(
            torch.tensor([start], device=device),
            torch.tensor([live], dtype=torch.int32, device=device),
            torch.tensor([1], device=device),
            torch.zeros((1, 1), dtype=torch.int32, device=device),
            torch.zeros((1, tokens), dtype=torch.int64, device=device),
            torch.tensor([1], device=device),
        )
        source = torch.where((m.positions >= 0)[:, None], hidden_rows, 0)

        group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
        ref_results = group.run([lambda stack=s: stack(source, m) for s, _ in ref_ranks])

        group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
        pipe_results = group.run([lambda stack=s: stack(source, m) for s, _ in pipe_ranks])

        ref_norm, ref_taps, _ = ref_results[0]
        ref_histories = ref_ranks[0][1]
        for rank in range(world):
            got_norm, got_taps, _ = pipe_results[rank]
            assert torch.equal(got_norm, ref_norm), f"rank {rank} normalized mismatch (split_moe={split_moe}, live={live})"
            for tidx, (g, w) in enumerate(zip(got_taps, ref_taps, strict=True)):
                assert torch.equal(g, w), f"rank {rank} tap {tidx} mismatch (split_moe={split_moe}, live={live})"
            for key, val in pipe_ranks[rank][1].items():
                assert torch.equal(val, ref_histories[key]), f"rank {rank} history {key} mismatch"
                assert (live > 0) or torch.equal(val, history[key])

        if compiled_rank is not None:
            stack, histories = pipe_ranks[compiled_rank]
            expected_histories = {key: val.clone() for key, val in histories.items()}
            _compiled_replay(
                stack, histories, history, pipe_results[compiled_rank], expected_histories,
                source, m, group, compiled_rank, session,
            )


@pytest.mark.parametrize("live", [256, 130, 129, 128, 65, 1, 0])
@torch.no_grad()
def test_pipelined_sharded_dspark_context_matches_replicated_bit_exact(live, monkeypatch):
    """Pipelined half-shard DSpark PreparedContext with aux-stream overlap matches replicated bit-for-bit."""
    from hyperflare_recipes.recipes.inkling2 import dspark
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(row_shards, "PreparedReduceScatter", ReduceScatter)
    monkeypatch.setattr(row_shards, "PreparedGatherShards", GatherShards)
    monkeypatch.setattr(row_shards, "PreparedAllGather", EdgeGather)

    world, tokens, hidden, n_taps, n_draft = 4, 256, 512, 8, 5
    half = tokens // 2
    kv_heads_per_rank, head_dim, window, page_tokens = 2, 128, 1024, 128
    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(20261130 + live)
    taps_full = [torch.randn((tokens, hidden), generator=gen, device=device, dtype=torch.bfloat16) for _ in range(n_taps)]
    aux_full = torch.stack(taps_full, dim=1)
    alpha = torch.randn((n_draft + 1, n_taps), generator=gen, device=device, dtype=torch.float32) * 0.25
    context_norms = [1 + torch.randn((hidden,), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
                     for _ in range(n_draft)]
    recurrent_norm = 1 + torch.randn((hidden,), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
    context_kvs = [torch.randn((2 * kv_heads_per_rank * head_dim, hidden), generator=gen, device=device,
                               dtype=torch.bfloat16) * (hidden ** -0.5) for _ in range(n_draft)]
    key_norms = [1 + torch.randn((head_dim,), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
                 for _ in range(n_draft)]

    m = Metadata.allocate(tokens, 1, tokens // page_tokens + 1, device)
    m.set(torch.tensor([0], device=device), torch.tensor([live], dtype=torch.int32, device=device),
          torch.tensor([1], device=device), torch.arange(tokens // page_tokens + 1, dtype=torch.int32, device=device)[None],
          torch.zeros((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))

    group = Group(world)
    draft_cfg = SimpleNamespace(
        window=window, kv_heads=kv_heads_per_rank * world, head_dim=head_dim, theta=10000.0,
        local_layers=(0, 1, 3, 4), text={"rms_norm_eps": 1e-6},
    )
    draft_weights = SimpleNamespace(
        alpha=alpha,
        recurrent=SimpleNamespace(context_norm=recurrent_norm),
        layers=[SimpleNamespace(context_kv=context_kvs[i], context_key_norm=key_norms[i],
                                context_norm=context_norms[i]) for i in range(n_draft)],
    )

    def make_pool():
        local_k = {i: torch.zeros((3, window, kv_heads_per_rank, head_dim), dtype=torch.bfloat16, device=device)
                   for i in (0, 1, 3, 4)}
        local_v = {i: torch.zeros_like(local_k[i]) for i in (0, 1, 3, 4)}
        global_k = torch.zeros((4, page_tokens, kv_heads_per_rank, head_dim), dtype=torch.bfloat16, device=device)
        global_v = torch.zeros_like(global_k)
        rnn = torch.zeros((3, hidden), dtype=torch.bfloat16, device=device)
        def reserved(name):
            if name == "draft.rnn_context":
                return rnn
            idx, role = name.removeprefix("draft").split(".")
            return local_k[int(idx)] if role == "key" else local_v[int(idx)]
        return SimpleNamespace(
            reserved_region=reserved,
            key=lambda i, draft=False: global_k,
            value=lambda i, draft=False: global_v,
            local_k=local_k, local_v=local_v, global_k=global_k, global_v=global_v, rnn=rnn,
        )

    class _RowReduce:
        def __init__(self, runtime):
            self.runtime = runtime
        def __call__(self, x):
            return self.runtime.all_reduce(x)

    with RecordedPreparationSession(
        device=device, checkpoint="inkling2-pipelined-dspark-test",
        workload_schema="inkling2-pipelined-dspark", numerical_policy="default", autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        ref_pools, pipe_pools, ref_ctxs, pipe_ctxs = [], [], [], []
        for rank in range(world):
            runtime = RankRuntime(group, rank)
            weights = SimpleNamespace(
                config=SimpleNamespace(text={"hidden_size": hidden}, draft=draft_cfg),
                draft=draft_weights,
                shard=SimpleNamespace(world_size=world),
            )
            rp, pp = make_pool(), make_pool()
            ref_pools.append(rp)
            pipe_pools.append(pp)
            ref_ctxs.append(dspark.PreparedContext(
                weights, aux_full, m, rp, session=session, name=f"ref.r{rank}", workspace=arena, examples=examples
            ).functional())
            shards = row_shards.RowShards.of(rank, world, half, device, halo=HALO)
            rows = row_shards.RowShardCollectives(
                shards, hidden, requests=1, runtime=runtime, session=session, coordinator=None,
                name=f"pipe.r{rank}.rows", examples=examples,
            )
            aux_pipe = torch.cat((
                aux_full[:half].index_select(0, shards.own_rows),
                aux_full[half:].index_select(0, shards.own_rows),
            ), dim=0)
            pipe_ctxs.append((
                dspark.PreparedContext(
                    weights, aux_pipe, m, pp, session=session, name=f"pipe.r{rank}",
                    workspace=arena, examples=examples, row_shards=rows, row_reduce=_RowReduce(runtime),
                    pipelined_row_shards=True,
                ).functional(),
                aux_pipe,
            ))
        session.tune()

        for rank in range(world):
            ref_ctxs[rank](aux_full, m.lengths, m)
        torch.cuda.synchronize()

        group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
        group.run([lambda ctx=ctx, ax=ax: ctx(ax, m.lengths, m) for ctx, ax in pipe_ctxs])

        for rank in range(world):
            rp, pp = ref_pools[rank], pipe_pools[rank]
            assert torch.equal(pp.global_k, rp.global_k), f"rank {rank} global_k mismatch"
            assert torch.equal(pp.global_v, rp.global_v), f"rank {rank} global_v mismatch"
            assert torch.equal(pp.rnn, rp.rnn), f"rank {rank} rnn_context mismatch"
            for i in (0, 1, 3, 4):
                assert torch.equal(pp.local_k[i], rp.local_k[i]), f"rank {rank} layer {i} local_k mismatch"
                assert torch.equal(pp.local_v[i], rp.local_v[i]), f"rank {rank} layer {i} local_v mismatch"


class _StagedCausalSyntheticAttention(CausalSyntheticAttention):
    """Causal synthetic attention exercising the staged 3-stream global-layer handoff."""

    def __init__(self, layer, weights, text, cache, metadata, *, tokens, **kwargs):
        super().__init__(layer, weights, text, cache, metadata, tokens=tokens, **kwargs)
        self.rank_scale = torch.tensor(0.25 + 0.125 * self.rank, dtype=torch.float32, device=metadata.positions.device)

    @property
    def supports_staged_streams(self):
        return self.layer in GLOBAL_LAYERS

    def attend(self, streams, metadata, *, wait_rest_streams=None):
        if wait_rest_streams is not None:
            wait_rest_streams(streams[0])
        mixed = sum(stream.float() for stream in streams)
        live = (metadata.positions >= 0)[:, None]
        mixed = torch.where(live, mixed, 0.0)
        partial = mixed * self.rank_scale
        return None, partial.to(torch.bfloat16), None


class _TensorRankRowLocalExperts:
    """Row-independent expert partial sums with rank encoded in a tensor for cross-rank AOT guard rebinding."""

    def __init__(self, source, weights, ids, route_weights, partial, *, name, **kwargs):
        self.name, self.marker = name.split(".", 2)[2], weights
        self.rank_scale = torch.tensor(0.5 + 0.25 * weights.rank, dtype=torch.float32, device=source.device)

    def functional(self, *, session):
        return self

    def __call__(self, source, ids, weights):
        value = source.float()
        partial = value * weights.sum(1, keepdim=True) * self.rank_scale + ids.float().sum(1, keepdim=True) * 2 ** -12
        return partial.to(torch.bfloat16)


class _AotForwardBox:
    def __init__(self, fn, *args):
        self.fn = fn
        self.args = args

    def __call__(self):
        return self.fn(*self.args)


@torch.library.custom_op("flare_test::aot_all_reduce", mutates_args=("output",))
def _aot_all_reduce_op(source: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    output.copy_(_AOT_REDUCERS[handle].all_reduce(source))


@_aot_all_reduce_op.register_fake
def _fake_aot_all_reduce_op(source, output, handle):
    pass


_AOT_REDUCERS = {}


class _AotRowReduce:
    def __init__(self, runtime):
        self.handle = len(_AOT_REDUCERS)
        _AOT_REDUCERS[self.handle] = runtime

    def __call__(self, x):
        out = torch.empty_like(x)
        _aot_all_reduce_op(x, out, self.handle)
        return out


class _AotDraftPool:
    def __init__(self, device, window, kv_heads_per_rank, head_dim, page_tokens, hidden):
        self.local_k = {i: torch.zeros((3, window, kv_heads_per_rank, head_dim), dtype=torch.bfloat16, device=device) for i in (0, 1, 3, 4)}
        self.local_v = {i: torch.zeros_like(self.local_k[i]) for i in (0, 1, 3, 4)}
        self.global_k = torch.zeros((4, page_tokens, kv_heads_per_rank, head_dim), dtype=torch.bfloat16, device=device)
        self.global_v = torch.zeros_like(self.global_k)
        self.rnn = torch.zeros((3, hidden), dtype=torch.bfloat16, device=device)

    def reserved_region(self, name):
        if name == "draft.rnn_context":
            return self.rnn
        idx, role = name.removeprefix("draft").split(".")
        return self.local_k[int(idx)] if role == "key" else self.local_v[int(idx)]

    def key(self, i, draft=False):
        return self.global_k

    def value(self, i, draft=False):
        return self.global_v


@pytest.mark.parametrize("split_moe", [False, True])
@torch.no_grad()
def test_pipelined_stack_and_context_aot_dumps_loads_rebind(split_moe, monkeypatch, tmp_path):
    """Pipelined PreparedStack (with staged global attention) and PreparedContext survive AOT serialization & rank rebind."""
    from hyperflare_recipes.recipes.inkling2 import decoder, dspark
    from hyperflare_recipes.recipes.inkling2.prefill_pipeline import PipelinedPrefillConfig
    from ignition import runtime_patches
    from ignition.preparation.aot import ForwardCache, _guard_code_cache
    from ignition.preparation.compile_pool import CompilePool
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    runtime_patches.apply()

    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(decoder, "PreparedAttention", _StagedCausalSyntheticAttention)
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", _TensorRankRowLocalExperts)
    monkeypatch.setattr(decoder, "LayerCache", SimpleNamespace(of=lambda pool, layer: None))
    monkeypatch.setattr(row_shards, "PreparedReduceScatter", ReduceScatter)
    monkeypatch.setattr(row_shards, "PreparedGatherShards", GatherShards)
    monkeypatch.setattr(row_shards, "PreparedAllGather", EdgeGather)

    world, tokens, hidden, experts = 4, 256, 512, 64
    half = tokens // 2
    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(20261201 + int(split_moe))
    text = SimpleNamespace(
        hidden=hidden, experts=experts, experts_per_token=TOP_K, route_scale=2.5,
        residual_block=RESIDUAL_BLOCK, eps=1e-6, local=lambda layer: layer not in GLOBAL_LAYERS,
    )
    shared = _stack_weights(hidden, experts, device, generator)
    history = {(layer, name): torch.randn((3, HALO, hidden), generator=generator).to(device, torch.bfloat16)
               for layer in range(LAYERS) for name in ("attention_convolution", "mlp_convolution")}
    m = Metadata.allocate(tokens, 1, 1, device)
    m.set(torch.tensor([0], device=device), torch.tensor([tokens], dtype=torch.int32, device=device),
          torch.tensor([1], device=device), torch.zeros((1, 1), dtype=torch.int32, device=device),
          torch.zeros((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))
    hidden_rows = torch.randn((tokens, hidden), generator=generator).to(device, torch.bfloat16)
    group = Group(world)

    with RecordedPreparationSession(
        device=device, checkpoint=f"inkling2-aot-pipe-{int(split_moe)}",
        workload_schema=f"inkling2-aot-pipe-{int(split_moe)}", numerical_policy="default", autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        stacks = []
        for rank in range(world):
            runtime = RankRuntime(group, rank)
            marker = SimpleNamespace(rank=rank, seen=None)
            weights = SimpleNamespace(
                config=SimpleNamespace(text=text, draft=SimpleNamespace(taps=TAPS)), draft=marker,
                layers=[SimpleNamespace(attention=marker, experts=marker, **layer) for layer in shared["layers"]],
                output_query=shared["output_query"], final_norm=shared["final_norm"],
            )
            histories = {}
            pool = SimpleNamespace(
                memory_capacity=torch.tensor([2, 8]), ring_row_pages=1, geometry=SimpleNamespace(ring=128),
                history=lambda layer, name, h=histories: h.setdefault((layer, name), history[layer, name].clone()),
            )
            shards = row_shards.RowShards.of(rank, world, half, device, halo=HALO)
            collective = dict(runtime=runtime, session=session, coordinator=None, examples=examples)
            rows = row_shards.RowShardCollectives(shards, text.hidden, requests=1, name=f"aot.r{rank}.rows", **collective)
            route_gather = row_shards.PreparedRouteGather(shards, TOP_K, name=f"aot.r{rank}.routes", **collective)
            stack = decoder.PreparedStack(
                weights, pool, m, runtime.all_reduce, torch.bfloat16, mode="prefill", tokens=tokens,
                session=session, workspace=arena, name=f"aot.r{rank}.stack", examples=examples,
                rows=rows, route_gather=route_gather,
                pipeline=PipelinedPrefillConfig(split_moe=split_moe, moe_reserve_sms=0),
            )
            stacks.append((stack, histories))
        session.tune()

        group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
        eager_res = group.run([lambda s=s: s(hidden_rows, m) for s, _ in stacks])
        expected_histories = {k: v.clone() for k, v in stacks[1][1].items()}

        box0 = _AotForwardBox(stacks[0][0], hidden_rows, m)
        box1 = _AotForwardBox(stacks[1][0], hidden_rows, m)
        cache = ForwardCache(namespace={"test": f"inkling2-aot-pipe-{int(split_moe)}"}, device=device, root=tmp_path)
        path = tmp_path / f"stack_{int(split_moe)}.pt2"
        with CompilePool(device, workers=1, options=cache.options) as pool_cc:
            pool_cc.submit(box0, path).result()
        with _guard_code_cache(cache.root / "guards"):
            bound = cache._load(box1, path, required=True)

        for k, v in stacks[1][1].items():
            v.copy_(history[k])
        group.replay(1)
        aot_res = bound()
        assert not group.replayed
        assert torch.equal(aot_res[0], eager_res[1][0])
        assert all(torch.equal(g, w) for g, w in zip(aot_res[1], eager_res[1][1], strict=True))
        assert all(torch.equal(v, expected_histories[k]) for k, v in stacks[1][1].items())

    if split_moe:
        n_taps, n_draft = 8, 5
        kv_heads_per_rank, head_dim, window, page_tokens = 2, 128, 1024, 128
        cgen = torch.Generator(device=device).manual_seed(20261202)
        aux_full = torch.stack([torch.randn((tokens, hidden), generator=cgen, device=device, dtype=torch.bfloat16)
                                for _ in range(n_taps)], dim=1)
        alpha = torch.randn((n_draft + 1, n_taps), generator=cgen, device=device, dtype=torch.float32) * 0.25
        context_norms = [1 + torch.randn((hidden,), generator=cgen, device=device, dtype=torch.bfloat16) * 0.1
                         for _ in range(n_draft)]
        recurrent_norm = 1 + torch.randn((hidden,), generator=cgen, device=device, dtype=torch.bfloat16) * 0.1
        context_kvs = [torch.randn((2 * kv_heads_per_rank * head_dim, hidden), generator=cgen, device=device,
                                   dtype=torch.bfloat16) * (hidden ** -0.5) for _ in range(n_draft)]
        key_norms = [1 + torch.randn((head_dim,), generator=cgen, device=device, dtype=torch.bfloat16) * 0.1
                     for _ in range(n_draft)]
        cm = Metadata.allocate(tokens, 1, tokens // page_tokens + 1, device)
        cm.set(torch.tensor([0], device=device), torch.tensor([tokens], dtype=torch.int32, device=device),
               torch.tensor([1], device=device), torch.arange(tokens // page_tokens + 1, dtype=torch.int32, device=device)[None],
               torch.zeros((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))
        cgroup = Group(world)
        draft_cfg = SimpleNamespace(window=window, kv_heads=kv_heads_per_rank * world, head_dim=head_dim,
                                    theta=10000.0, local_layers=(0, 1, 3, 4), text={"rms_norm_eps": 1e-6})
        draft_weights = SimpleNamespace(
            alpha=alpha,
            recurrent=SimpleNamespace(context_norm=recurrent_norm),
            layers=[SimpleNamespace(context_kv=context_kvs[i], context_key_norm=key_norms[i],
                                    context_norm=context_norms[i]) for i in range(n_draft)],
        )

        with RecordedPreparationSession(
            device=device, checkpoint="inkling2-aot-ctx-pipe",
            workload_schema="inkling2-aot-ctx-pipe", numerical_policy="default", autotune_effort="off",
        ) as session:
            arena = ScratchArena(device)
            session.register_scratch(arena)
            examples = {}
            ctxs, pools = [], []
            for rank in range(world):
                rt = RankRuntime(cgroup, rank)
                w = SimpleNamespace(config=SimpleNamespace(text={"hidden_size": hidden}, draft=draft_cfg),
                                    draft=draft_weights, shard=SimpleNamespace(world_size=world))
                p = _AotDraftPool(device, window, kv_heads_per_rank, head_dim, page_tokens, hidden)
                pools.append(p)
                sh = row_shards.RowShards.of(rank, world, half, device, halo=HALO)
                rows = row_shards.RowShardCollectives(sh, hidden, requests=1, runtime=rt, session=session,
                                                      coordinator=None, name=f"aotctx.r{rank}.rows", examples=examples)
                ax = torch.cat((aux_full[:half].index_select(0, sh.own_rows),
                                aux_full[half:].index_select(0, sh.own_rows)), dim=0)
                ctx = dspark.PreparedContext(w, ax, cm, p, session=session, name=f"aotctx.r{rank}",
                                             workspace=arena, examples=examples, row_shards=rows,
                                             row_reduce=_AotRowReduce(rt), pipelined_row_shards=True).functional()
                ctxs.append((ctx, ax))
            session.tune()

            cgroup.kinds, cgroup.log = [[] for _ in range(world)], [[] for _ in range(world)]
            cgroup.run([lambda ctx=c, ax=ax: ctx(ax, cm.lengths, cm) for c, ax in ctxs])
            ref_gk, ref_gv, ref_rnn = pools[1].global_k.clone(), pools[1].global_v.clone(), pools[1].rnn.clone()

            cbox0 = _AotForwardBox(ctxs[0][0], ctxs[0][1], cm.lengths, cm)
            cbox1 = _AotForwardBox(ctxs[1][0], ctxs[1][1], cm.lengths, cm)
            ccache = ForwardCache(namespace={"test": "inkling2-aot-ctx-pipe"}, device=device, root=tmp_path / "ctx")
            cpath = tmp_path / "ctx.pt2"
            with CompilePool(device, workers=1, options=ccache.options) as pool_cc:
                pool_cc.submit(cbox0, cpath).result()
            with _guard_code_cache(ccache.root / "guards"):
                cbound = ccache._load(cbox1, cpath, required=True)

            pools[1].global_k.zero_()
            pools[1].global_v.zero_()
            pools[1].rnn.zero_()
            cgroup.replay(1)
            cbound()
            assert not cgroup.replayed
            assert torch.equal(pools[1].global_k, ref_gk)
            assert torch.equal(pools[1].global_v, ref_gv)
            assert torch.equal(pools[1].rnn, ref_rnn)


@pytest.mark.parametrize("split_moe", [False, True])
@torch.no_grad()
def test_pipelined_nonterminal_no_mtp_cuda_graph_capture_joins_aux_stream(split_moe, monkeypatch, tmp_path):
    """Non-terminal no-MTP prefill (`need_output=False, draft=None`) keeps last-layer aux commits and joins aux stream during CUDA graph capture."""
    from hyperflare_recipes.recipes.inkling2 import decoder
    from hyperflare_recipes.recipes.inkling2.prefill_pipeline import PipelinedPrefillConfig
    from ignition import runtime_patches
    from ignition.preparation.aot import ForwardCache, _guard_code_cache
    from ignition.preparation.compile_pool import CompilePool
    from ignition.preparation.scratch import ScratchArena
    from ignition.preparation.tuning import RecordedPreparationSession

    runtime_patches.apply()
    assert os.environ.get("CUDA_VISIBLE_DEVICES"), "assign a CUDA device explicitly"
    monkeypatch.setattr(decoder, "PreparedAttention", _StagedCausalSyntheticAttention)
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", _TensorRankRowLocalExperts)
    monkeypatch.setattr(decoder, "LayerCache", SimpleNamespace(of=lambda pool, layer: None))
    monkeypatch.setattr(row_shards, "PreparedReduceScatter", ReduceScatter)
    monkeypatch.setattr(row_shards, "PreparedGatherShards", GatherShards)
    monkeypatch.setattr(row_shards, "PreparedAllGather", EdgeGather)

    world, tokens, hidden, experts = 4, 256, 512, 64
    half = tokens // 2
    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(20261205 + int(split_moe))
    text = SimpleNamespace(
        hidden=hidden, experts=experts, experts_per_token=TOP_K, route_scale=2.5,
        residual_block=RESIDUAL_BLOCK, eps=1e-6, local=lambda layer: layer not in GLOBAL_LAYERS,
    )
    shared = _stack_weights(hidden, experts, device, generator)
    history = {(layer, name): torch.randn((3, HALO, hidden), generator=generator).to(device, torch.bfloat16)
               for layer in range(LAYERS) for name in ("attention_convolution", "mlp_convolution")}
    m = Metadata.allocate(tokens, 1, 1, device)
    m.set(torch.tensor([0], device=device), torch.tensor([tokens], dtype=torch.int32, device=device),
          torch.tensor([1], device=device), torch.zeros((1, 1), dtype=torch.int32, device=device),
          torch.zeros((1, tokens), dtype=torch.int64, device=device), torch.tensor([1], device=device))
    hidden_rows = torch.randn((tokens, hidden), generator=generator).to(device, torch.bfloat16)
    group = Group(world)

    with RecordedPreparationSession(
        device=device, checkpoint=f"inkling2-nomtp-cap-{int(split_moe)}",
        workload_schema=f"inkling2-nomtp-cap-{int(split_moe)}", numerical_policy="default", autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        examples = {}
        stacks = []
        for rank in range(world):
            runtime = RankRuntime(group, rank)
            marker = SimpleNamespace(rank=rank, seen=None)
            weights = SimpleNamespace(
                config=SimpleNamespace(text=text, draft=None), draft=None,
                layers=[SimpleNamespace(attention=marker, experts=marker, **layer) for layer in shared["layers"]],
                output_query=shared["output_query"], final_norm=shared["final_norm"],
            )
            histories = {}
            pool = SimpleNamespace(
                memory_capacity=torch.tensor([2, 8]), ring_row_pages=1, geometry=SimpleNamespace(ring=128),
                history=lambda layer, name, h=histories: h.setdefault((layer, name), history[layer, name].clone()),
            )
            shards = row_shards.RowShards.of(rank, world, half, device, halo=HALO)
            collective = dict(runtime=runtime, session=session, coordinator=None, examples=examples)
            rows = row_shards.RowShardCollectives(shards, text.hidden, requests=1, name=f"nm.r{rank}.rows", **collective)
            route_gather = row_shards.PreparedRouteGather(shards, TOP_K, name=f"nm.r{rank}.routes", **collective)
            stack = decoder.PreparedStack(
                weights, pool, m, runtime.all_reduce, torch.bfloat16, mode="prefill", tokens=tokens,
                session=session, workspace=arena, name=f"nm.r{rank}.stack", examples=examples,
                rows=rows, route_gather=route_gather, need_output=False, gather_taps=False, gather_output=False,
                pipeline=PipelinedPrefillConfig(split_moe=split_moe, moe_reserve_sms=0),
            )
            stacks.append((stack, histories))
        session.tune()

        group.kinds, group.log = [[] for _ in range(world)], [[] for _ in range(world)]
        group.run([lambda s=s: s(hidden_rows, m) for s, _ in stacks])
        expected_histories = {k: v.clone() for k, v in stacks[1][1].items()}

        box0 = _AotForwardBox(stacks[0][0], hidden_rows, m)
        box1 = _AotForwardBox(stacks[1][0], hidden_rows, m)
        cache = ForwardCache(namespace={"test": f"inkling2-nomtp-cap-{int(split_moe)}"}, device=device, root=tmp_path)
        path = tmp_path / f"nomtp_{int(split_moe)}.pt2"
        with CompilePool(device, workers=1, options=cache.options) as pool_cc:
            pool_cc.submit(box0, path).result()
        with _guard_code_cache(cache.root / "guards"):
            bound = cache._load(box1, path, required=True)

        capture_stream = torch.cuda.Stream(device=device)
        for k, v in stacks[1][1].items():
            v.copy_(history[k])
        group.replay(1)
        with torch.cuda.stream(capture_stream):
            bound()
        capture_stream.synchronize()
        assert not group.replayed

        g = torch.cuda.CUDAGraph()
        for k, v in stacks[1][1].items():
            v.copy_(history[k])
        group.replay_order()
        with torch.cuda.graph(g, stream=capture_stream):
            bound()
        capture_stream.synchronize()
        assert next(group.ordered, None) is None

        for k, v in stacks[1][1].items():
            v.copy_(history[k])
        g.replay()
        torch.cuda.synchronize()
        for k, want in expected_histories.items():
            assert torch.equal(stacks[1][1][k], want), f"CUDA graph replay history mismatch at {k} (split_moe={split_moe})"


def test_attention_projection_activation_mode_policy():
    from hyperflare_recipes.recipes.inkling2.attention import attention_projection_activation_mode

    # Wide prefill projections (local QKV 3792, global proj0 3280, O 4608) at M>=2048 use native W8A8.
    for tokens in (2048, 4096, 8192):
        for width in (1536, 3280, 3792, 4608):
            assert attention_projection_activation_mode(mode="prefill", tokens=tokens, out_features=width) == "quantized"
        # Narrow global K/V+lags (264) stays in A16.
        assert attention_projection_activation_mode(mode="prefill", tokens=tokens, out_features=264) == "a16"
    # Short prefill (<2048) and all decode/verify capacities retain A16.
    for tokens in (1, 64, 512, 1024):
        assert attention_projection_activation_mode(mode="prefill", tokens=tokens, out_features=3792) == "a16"
    for mode in ("decode", "verify"):
        for tokens in (1, 8, 32, 64, 2048):
            assert attention_projection_activation_mode(mode=mode, tokens=tokens, out_features=3792) == "a16"


