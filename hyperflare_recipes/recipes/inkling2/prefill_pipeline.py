# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Two-way pipelined row-sharded prefill with auxiliary-stream RoCEnante overlap.

Splits an `M`-token single-request sharded prefill chunk into two causal halves
`A = [0, M/2)` and `B = [M/2, M)` so attention and optional MoE compute on the
main CUDA stream overlap with RoCEnante reduce-scatter, edge-exchange, row-local
stages (causal convolutions, attention-residual mixtures, routing), and shard
gathers chained on `workspace.auxiliary_stream`.

Every collective mutates a shared `channel_token` to keep collective launch order
identical across TP ranks under compilation, and every cross-stream transition is
bracketed by explicit CUDA events (`StreamEventSlot`).
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import weakref

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import (
    StreamEventSlot,
    _EVENTS,
    order_barrier,
    stream_event_wait,
)
from hyperflare_recipes.components.row_shards import (
    ConvolutionRows,
    ShardMetadata,
    TailRows,
)

_AUX_BRIDGES = weakref.WeakValueDictionary()
_AUX_BRIDGE_HANDLES = itertools.count()


@dataclass(frozen=True)
class PipelinedPrefillConfig:
    """Schedule knobs for two-way pipelined row-sharded prefill."""

    split_moe: bool = False
    moe_reserve_sms: int = 0


# Minimum prefill capacity for two-way pipelined attention overlap (M <= 2048 stays in W4A16
# weight-bandwidth-bound regime where serial row-sharded prefill matches pipelined latency).
PIPELINED_PREFILL_ROWS = 4096
# SMs reserved from persistent A4PackedPrefillGemm grids on GB10 (48 SMs) for concurrent
# 4-CTA RoCEnante scatter/gather + chained aux-stream row-local kernels (swept across 1/2/4/6/8).
PIPELINED_MOE_RESERVE_SMS = 6


def default_pipelined_prefill(tokens: int, *, prefill_a16_max_tokens: int) -> PipelinedPrefillConfig | None:
    """Select the measured optimal two-way RoCE overlap schedule for a sharded prefill capacity."""
    if tokens < PIPELINED_PREFILL_ROWS:
        return None
    # Split MoE across halves only when each half remains above the W4A16 cutoff (staying in A4).
    if tokens > 2 * prefill_a16_max_tokens:
        return PipelinedPrefillConfig(split_moe=True, moe_reserve_sms=PIPELINED_MOE_RESERVE_SMS)
    return PipelinedPrefillConfig(split_moe=False, moe_reserve_sms=0)


@triton.jit
def _residual_add_kernel(
    A,
    B,
    C,
    Out,
    N,
    HAS_C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Bit-exact BF16 residual sum in FP32 left-to-right order without FMA."""
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    total = (
        tl.load(A + idx, mask=mask, other=0.0).to(tl.float32)
        + tl.load(B + idx, mask=mask, other=0.0).to(tl.float32)
    )
    if HAS_C:
        total = total + tl.load(C + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + idx, total.to(tl.bfloat16), mask=mask)


def run_residual_add(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None, out: torch.Tensor) -> None:
    """Compute `(a.float() + b.float() [+ c.float()]).to(bf16)` into `out`."""
    n = out.numel()
    block = 1024
    grid = (triton.cdiv(n, block),)
    _residual_add_kernel[grid](
        a,
        b,
        a if c is None else c,
        out,
        n,
        HAS_C=c is not None,
        BLOCK=block,
        num_warps=4,
        enable_fp_fusion=False,
    )


@triton.jit
def _pack_edges_kernel(
    Extended,
    TailRowsPtr,
    Out,
    ROWS: tl.constexpr,
    HALO: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Pack `[extended[ROWS:], extended.index_select(0, tail_rows)]` in one launch."""
    out_row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = col < HIDDEN
    if out_row < HALO:
        src_row = ROWS + out_row
    else:
        src_row = tl.load(TailRowsPtr + (out_row - HALO)).to(tl.int64)
    val = tl.load(Extended + src_row * HIDDEN + col, mask=mask, other=0)
    tl.store(Out + out_row * HIDDEN + col, val, mask=mask)


@triton.jit
def _place_edges_kernel(
    Exchanged,
    PredPtr,
    TailSelectPtr,
    Extended,
    TailOut,
    HALO: tl.constexpr,
    WORLD: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Write predecessor halo rows into `Extended[:HALO]` and select request tails in one launch."""
    out_row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = col < HIDDEN
    if out_row < HALO:
        pred = tl.load(PredPtr).to(tl.int64)
        src_idx = (out_row * WORLD + pred) * HIDDEN + col
        val = tl.load(Exchanged + src_idx, mask=mask, other=0)
        tl.store(Extended + out_row * HIDDEN + col, val, mask=mask)
    else:
        t_idx = out_row - HALO
        sel = tl.load(TailSelectPtr + t_idx).to(tl.int64)
        src_idx = (HALO * WORLD + sel) * HIDDEN + col
        val = tl.load(Exchanged + src_idx, mask=mask, other=0)
        tl.store(TailOut + t_idx * HIDDEN + col, val, mask=mask)


@triton.jit
def _pack_routes_kernel(
    Ids,
    Weights,
    Out,
    ROWS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Pack int32 `[ROWS, TOP_K]` IDs and fp32 `[ROWS, TOP_K]` weights as int32 `[ROWS, 2 * TOP_K]`."""
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = row < ROWS
    for k in tl.static_range(TOP_K):
        id_v = tl.load(Ids + row * TOP_K + k, mask=mask, other=0)
        w_v = tl.load(Weights + row * TOP_K + k, mask=mask, other=0)
        tl.store(Out + row * (2 * TOP_K) + k, id_v, mask=mask)
        tl.store(Out + row * (2 * TOP_K) + TOP_K + k, w_v, mask=mask)


@triton.jit
def _unpack_routes_kernel(
    Packed,
    IdsOut,
    WeightsOut,
    ROWS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Unpack int32 `[ROWS, 2 * TOP_K]` into int32 `[ROWS, TOP_K]` IDs and fp32 `[ROWS, TOP_K]` weights."""
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = row < ROWS
    for k in tl.static_range(TOP_K):
        id_v = tl.load(Packed + row * (2 * TOP_K) + k, mask=mask, other=0)
        w_v = tl.load(Packed + row * (2 * TOP_K) + TOP_K + k, mask=mask, other=0)
        tl.store(IdsOut + row * TOP_K + k, id_v, mask=mask)
        tl.store(WeightsOut + row * TOP_K + k, w_v, mask=mask)


@dataclass(frozen=True)
class _SplitMetadata:
    """Dynamo-traceable half-capacity metadata view for two-way pipelined prefill."""

    positions: torch.Tensor
    requests: torch.Tensor
    token_page_table: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    query_start_loc: torch.Tensor
    live_counts: torch.Tensor
    state_rows: torch.Tensor
    page_table: torch.Tensor
    max_query_tokens: int


def split_prefill_metadata(metadata, half: int):
    """Split single-request prefill `Metadata` of capacity `2 * half` into causal halves `A` and `B`."""
    m = metadata
    len_a = m.lengths.clamp(max=half)
    len_b = (m.lengths - half).clamp_min(0)
    m_a = _SplitMetadata(
        positions=m.positions[:half],
        requests=m.requests[:half],
        token_page_table=m.token_page_table[:half],
        starts=m.starts,
        lengths=len_a,
        query_start_loc=m.query_start_loc.clamp(max=half),
        live_counts=m.live_counts.clamp(max=half),
        state_rows=m.state_rows,
        page_table=m.page_table,
        max_query_tokens=half,
    )
    m_b = _SplitMetadata(
        positions=m.positions[half:],
        requests=m.requests[half:],
        token_page_table=m.token_page_table[half:],
        starts=m.starts + len_a,
        lengths=len_b,
        query_start_loc=(m.query_start_loc - half).clamp_min(0),
        live_counts=(m.live_counts - half).clamp_min(0),
        state_rows=m.state_rows,
        page_table=m.page_table,
        max_query_tokens=half,
    )
    return m_a, m_b


def half_metadata_template(metadata, half: int):
    """Build a declaration-time half-capacity metadata view for preparing half-sized attention."""
    m = metadata
    return _SplitMetadata(
        positions=m.positions[:half],
        requests=m.requests[:half],
        token_page_table=m.token_page_table[:half],
        starts=m.starts,
        lengths=m.lengths,
        query_start_loc=m.query_start_loc,
        live_counts=m.live_counts,
        state_rows=m.state_rows,
        page_table=m.page_table,
        max_query_tokens=half,
    )


def pipelined_row_lookup(indices: torch.Tensor, half: int, half_shards):
    """Map global row indices in `[0, 2 * half)` to `(owned, local_row)` in `[half_A; half_B]` shard storage."""
    idx = indices.long()
    in_b = idx >= half
    half_pos = idx - in_b.long() * half
    local_in_half = half_pos - half_shards.offset
    owned = (local_in_half >= 0) & (local_in_half < half_shards.rows)
    local_row = in_b.long() * half_shards.rows + local_in_half.clamp(0, half_shards.rows - 1)
    return owned, local_row


def pack_shard_metadata(shard: ShardMetadata) -> list[torch.Tensor]:
    """Flatten a `ShardMetadata` into the ordered tensor list accepted by custom ops."""
    return [
        shard.convolution.requests,
        shard.convolution.positions,
        shard.convolution.query_start_loc,
        shard.convolution.state_rows,
        shard.tail.starts,
        shard.tail.lengths,
        shard.tail.query_start_loc,
        shard.live_count,
        shard.tail_rows,
        shard.tail_select,
    ]


def _unpack_shard_metadata(tensors: list[torch.Tensor]) -> ShardMetadata:
    conv = ConvolutionRows(tensors[0], tensors[1], tensors[2], tensors[3])
    tail = TailRows(tensors[4], tensors[5], tensors[6], tensors[3])
    return ShardMetadata(conv, tail, tensors[7], tensors[8], tensors[9])


class AuxLayerBridge:
    """Rank-local owner bridging a `PreparedLayer` to its auxiliary-stream custom ops."""

    def __init__(
        self,
        *,
        layer,
        rows,
        route_gather,
        next_input_mix=None,
        output_mix=None,
        gather_output: bool = False,
    ):
        self.layer = layer
        self.rows = rows
        self.route_gather = route_gather
        self.next_input_mix = next_input_mix
        self.output_mix = output_mix
        self.gather_output = bool(gather_output)
        self.handle = next(_AUX_BRIDGE_HANDLES)
        _AUX_BRIDGES[self.handle] = self


class AuxContextBridge:
    """Rank-local owner bridging `PreparedContext` to auxiliary-stream shard gathers."""

    def __init__(self, *, rows, pipelined: bool):
        self.rows = rows
        self.pipelined = bool(pipelined)
        self.handle = next(_AUX_BRIDGE_HANDLES)
        _AUX_BRIDGES[self.handle] = self


def _run_reduce_and_edges(rows, partial: torch.Tensor, shard: ShardMetadata):
    shards = rows.shards
    halo, cols = shards.halo, rows.columns
    n_tail = shard.tail_rows.numel()
    extended = torch.empty((halo + shards.rows, cols), dtype=partial.dtype, device=partial.device)
    rows.reduce_scatter(partial, extended[halo:])
    edges = torch.empty((halo + n_tail, cols), dtype=partial.dtype, device=partial.device)
    block = 256
    _pack_edges_kernel[(halo + n_tail, triton.cdiv(cols, block))](
        extended, shard.tail_rows, edges,
        ROWS=shards.rows, HALO=halo, HIDDEN=cols, BLOCK=block, num_warps=4,
    )
    exchanged = rows.exchange(edges)
    tail = torch.empty((n_tail, cols), dtype=partial.dtype, device=partial.device)
    _place_edges_kernel[(halo + n_tail, triton.cdiv(cols, block))](
        exchanged, shards.predecessor, shard.tail_select, extended, tail,
        HALO=halo, WORLD=shards.world, HIDDEN=cols, BLOCK=block, num_warps=4,
    )
    return extended, tail


@torch.library.custom_op(
    "flare::inkling2_aux_post_attn",
    mutates_args=("attn_out", "mlp_input_out", "route_ids_out", "route_weights_out", "channel_token"),
)
def _aux_post_attn(
    attn_partial: torch.Tensor,
    state_blocks: list[torch.Tensor],
    state_partial: torch.Tensor,
    shard_tensors: list[torch.Tensor],
    attn_out: torch.Tensor,
    mlp_input_out: torch.Tensor,
    route_ids_out: torch.Tensor,
    route_weights_out: torch.Tensor,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    row_start: int,
    row_end: int,
    bridge_handle: int,
    stream_handle: int,
    handoff_ev: int,
    done_ev: int,
) -> None:
    del dependencies
    device = attn_partial.device
    main = torch.cuda.current_stream(device)
    aux = torch.cuda.ExternalStream(stream_handle, device=device)
    if handoff_ev >= 0:
        ev = _EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    bridge = _AUX_BRIDGES[bridge_handle]
    layer = bridge.layer
    rows = bridge.rows
    shard = _unpack_shard_metadata(shard_tensors)
    halo = rows.shards.halo
    with torch.cuda.stream(aux):
        attn_raw, attn_tail = _run_reduce_and_edges(rows, attn_partial.to(layer.reduction_dtype), shard)
        attn_ext, attn_prev = layer.attention_convolution(attn_raw, shard.convolution)
        layer.attention_convolution.commit(attn_prev, attn_tail, shard.tail)
        attn_sh = attn_ext[halo:]
        if layer.layer % layer.text.residual_block == 0:
            mlp_in_sh = layer.mlp_mix((*state_blocks, state_partial, attn_sh))[0]
        else:
            mlp_in_sh = layer.mlp_mix((*state_blocks, state_partial), addend=attn_sh)[0]
        # Launch the large mlp_input shard gather BEFORE routing so its 4 CTAs acquire SMs ahead
        # of main-stream PagedForward / RelativePrefill waves instead of waiting for wave retirement.
        rows.shard_gather(mlp_in_sh, mlp_input_out[row_start:row_end])
        attn_out.copy_(attn_sh)
        router_in = mlp_in_sh if mlp_in_sh.dtype == layer.router_dtype else mlp_in_sh.to(layer.router_dtype)
        routes = layer.router(layer.router_projection(router_in), num_valid_tokens=shard.live_count)
        top_k = routes.ids.shape[1]
        local_rows = routes.ids.shape[0]
        packed_in = torch.empty((local_rows, 2 * top_k), dtype=torch.int32, device=device)
        _pack_routes_kernel[(triton.cdiv(local_rows, 128),)](
            routes.ids, routes.weights.view(torch.int32), packed_in,
            ROWS=local_rows, TOP_K=top_k, BLOCK=128, num_warps=4,
        )
        gathered_routes = bridge.route_gather.shard_gather(packed_in.view(torch.bfloat16)).view(torch.int32)
        full_rows = row_end - row_start
        _unpack_routes_kernel[(triton.cdiv(full_rows, 128),)](
            gathered_routes,
            route_ids_out[row_start:row_end],
            route_weights_out[row_start:row_end].view(torch.int32),
            ROWS=full_rows, TOP_K=top_k, BLOCK=128, num_warps=4,
        )
        if done_ev >= 0:
            _EVENTS[done_ev].get().record(aux)


@_aux_post_attn.register_fake
def _fake_aux_post_attn(
    attn_partial,
    state_blocks,
    state_partial,
    shard_tensors,
    attn_out,
    mlp_input_out,
    route_ids_out,
    route_weights_out,
    channel_token,
    dependencies,
    row_start,
    row_end,
    bridge_handle,
    stream_handle,
    handoff_ev,
    done_ev,
) -> None:
    pass


@torch.library.custom_op(
    "flare::inkling2_aux_post_mlp",
    mutates_args=("next_partial_out", "next_streams_out", "channel_token"),
)
def _aux_post_mlp(
    expert_partial: torch.Tensor,
    state_blocks: list[torch.Tensor],
    state_partial: torch.Tensor,
    attn_out: torch.Tensor,
    shard_tensors: list[torch.Tensor],
    next_partial_out: torch.Tensor,
    next_streams_out: list[torch.Tensor],
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    part_start: int,
    part_end: int,
    bridge_handle: int,
    stream_handle: int,
    handoff_ev: int,
    early_ev: int,
    done_ev: int,
) -> None:
    del dependencies
    device = expert_partial.device
    main = torch.cuda.current_stream(device)
    aux = torch.cuda.ExternalStream(stream_handle, device=device)
    if handoff_ev >= 0:
        ev = _EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    bridge = _AUX_BRIDGES[bridge_handle]
    layer = bridge.layer
    rows = bridge.rows
    shard = _unpack_shard_metadata(shard_tensors)
    halo = rows.shards.halo
    with torch.cuda.stream(aux):
        part_slice = expert_partial[part_start:part_end]
        mlp_raw, mlp_tail = _run_reduce_and_edges(rows, part_slice.to(layer.reduction_dtype), shard)
        mlp_ext, mlp_prev = layer.mlp_convolution(mlp_raw, shard.convolution)
        layer.mlp_convolution.commit(mlp_prev, mlp_tail, shard.tail)
        mlp_sh = mlp_ext[halo:]
        if layer.layer % layer.text.residual_block == 0:
            run_residual_add(attn_out, mlp_sh, None, next_partial_out)
            next_blocks = (*state_blocks, state_partial)
        else:
            run_residual_add(state_partial, attn_out, mlp_sh, next_partial_out)
            next_blocks = tuple(state_blocks)
        if bridge.next_input_mix is not None:
            local_streams = bridge.next_input_mix((*next_blocks, next_partial_out))
            for s_idx, (src_stream, dst_stream) in enumerate(zip(local_streams, next_streams_out, strict=True)):
                rows.shard_gather(src_stream, dst_stream)
                if s_idx == 0 and early_ev >= 0:
                    _EVENTS[early_ev].get().record(aux)
        elif bridge.output_mix is not None and next_streams_out:
            norm_sh = bridge.output_mix((*next_blocks, next_partial_out))[0]
            if bridge.gather_output:
                rows.shard_gather(norm_sh, next_streams_out[0])
            else:
                next_streams_out[0].copy_(norm_sh)
        if done_ev >= 0:
            _EVENTS[done_ev].get().record(aux)


@_aux_post_mlp.register_fake
def _fake_aux_post_mlp(
    expert_partial,
    state_blocks,
    state_partial,
    attn_out,
    shard_tensors,
    next_partial_out,
    next_streams_out,
    channel_token,
    dependencies,
    part_start,
    part_end,
    bridge_handle,
    stream_handle,
    handoff_ev,
    early_ev,
    done_ev,
) -> None:
    pass


@torch.library.custom_op(
    "flare::inkling2_aux_gather_context",
    mutates_args=("output", "channel_token"),
)
def _aux_gather_context(
    source: torch.Tensor,
    output: torch.Tensor,
    channel_token: torch.Tensor,
    dependencies: list[torch.Tensor],
    bridge_handle: int,
    stream_handle: int,
    handoff_ev: int,
    done_ev: int,
) -> None:
    del dependencies
    device = source.device
    main = torch.cuda.current_stream(device)
    aux = torch.cuda.ExternalStream(stream_handle, device=device)
    if handoff_ev >= 0:
        ev = _EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    bridge = _AUX_BRIDGES[bridge_handle]
    rows = bridge.rows
    with torch.cuda.stream(aux):
        if bridge.pipelined:
            half_shard = rows.shards.rows
            half_full = rows.shards.tokens
            rows.shard_gather(source[:half_shard], output[:half_full])
            rows.shard_gather(source[half_shard:], output[half_full:])
        else:
            rows.shard_gather(source, output)
        if done_ev >= 0:
            _EVENTS[done_ev].get().record(aux)


@_aux_gather_context.register_fake
def _fake_aux_gather_context(
    source,
    output,
    channel_token,
    dependencies,
    bridge_handle,
    stream_handle,
    handoff_ev,
    done_ev,
) -> None:
    pass


class PipelinedLayerHelper:
    """Manages per-layer auxiliary-stream post-attention and post-MLP enqueue/join."""

    def __init__(
        self,
        *,
        layer,
        rows,
        route_gather,
        stream_handle: int,
        next_input_mix=None,
        output_mix=None,
        gather_output: bool = False,
        next_stream_count: int = 0,
    ):
        self.bridge = AuxLayerBridge(
            layer=layer,
            rows=rows,
            route_gather=route_gather,
            next_input_mix=next_input_mix,
            output_mix=output_mix,
            gather_output=gather_output,
        )
        self.stream_handle = stream_handle
        self.next_stream_count = next_stream_count
        self.gather_output = bool(gather_output)
        self.has_output_mix = output_mix is not None
        self.ev_handoff = StreamEventSlot()
        self.ev_post_attn_a = StreamEventSlot()
        self.ev_post_attn_b = StreamEventSlot()
        self.ev_post_mlp_a = StreamEventSlot()
        self.ev_post_mlp_b = StreamEventSlot()
        self.ev_post_mlp_b_s0 = StreamEventSlot() if next_stream_count > 1 else None
        self.half = rows.shards.tokens
        self.half_shard = rows.shards.rows
        self.hidden = rows.columns
        self.res_block = layer.text.residual_block
        self.layer_index = layer.layer
        self.activation_dtype = layer.reduction_dtype

    def start_post_attn(
        self,
        *,
        which: str,
        attn_partial: torch.Tensor,
        state,
        shard_tensors: list[torch.Tensor],
        mlp_input_out: torch.Tensor,
        route_ids_out: torch.Tensor,
        route_weights_out: torch.Tensor,
        row_start: int,
        row_end: int,
        channel_token: torch.Tensor,
        dependencies: tuple[torch.Tensor, ...] = (),
    ):
        attn_out = torch.empty((self.half_shard, self.hidden), dtype=self.activation_dtype, device=attn_partial.device)
        done_ev = self.ev_post_attn_a if which == "a" else self.ev_post_attn_b
        blocks = list(state.blocks)
        deps = [attn_partial, state.partial, *blocks, *shard_tensors, *dependencies]
        _aux_post_attn(
            attn_partial,
            blocks,
            state.partial,
            shard_tensors,
            attn_out,
            mlp_input_out,
            route_ids_out,
            route_weights_out,
            channel_token,
            deps,
            row_start,
            row_end,
            self.bridge.handle,
            self.stream_handle,
            self.ev_handoff.handle,
            done_ev.handle,
        )
        return (attn_out, mlp_input_out, route_ids_out, route_weights_out, deps, done_ev)

    def finish_post_attn(self, pending, dependency: torch.Tensor):
        attn_out, mlp_input_out, route_ids_out, route_weights_out, deps, done_ev = pending
        stream_event_wait(
            [attn_out, mlp_input_out, route_ids_out, route_weights_out],
            [*deps, dependency],
            done_ev.handle,
        )
        return attn_out

    def start_post_mlp(
        self,
        *,
        which: str,
        expert_partial: torch.Tensor,
        part_start: int,
        part_end: int,
        state,
        attn_out: torch.Tensor,
        shard_tensors: list[torch.Tensor],
        channel_token: torch.Tensor,
        dependencies: tuple[torch.Tensor, ...] = (),
    ):
        device = expert_partial.device
        next_partial = torch.empty((self.half_shard, self.hidden), dtype=self.activation_dtype, device=device)
        if self.next_stream_count > 0:
            next_streams = [
                torch.empty((self.half, self.hidden), dtype=self.activation_dtype, device=device)
                for _ in range(self.next_stream_count)
            ]
        elif self.has_output_mix:
            out_rows = self.half if self.gather_output else self.half_shard
            next_streams = [torch.empty((out_rows, self.hidden), dtype=self.activation_dtype, device=device)]
        else:
            next_streams = []
        done_ev = self.ev_post_mlp_a if which == "a" else self.ev_post_mlp_b
        early_ev = self.ev_post_mlp_b_s0 if (which == "b" and self.ev_post_mlp_b_s0 is not None) else None
        blocks = list(state.blocks)
        deps = [expert_partial, state.partial, attn_out, *blocks, *shard_tensors, *dependencies]
        _aux_post_mlp(
            expert_partial,
            blocks,
            state.partial,
            attn_out,
            shard_tensors,
            next_partial,
            next_streams,
            channel_token,
            deps,
            part_start,
            part_end,
            self.bridge.handle,
            self.stream_handle,
            self.ev_handoff.handle,
            -1 if early_ev is None else early_ev.handle,
            done_ev.handle,
        )
        next_blocks = (*state.blocks, state.partial) if self.layer_index % self.res_block == 0 else state.blocks
        return (next_blocks, next_partial, next_streams, deps, early_ev, done_ev)

    def wait_post_mlp_stream0(self, pending, dependency: torch.Tensor):
        """Wait for stream 0 (Q/gate/rel input) of a multi-stream global layer while s1/s2 still gather."""
        next_blocks, next_partial, next_streams, deps, early_ev, _done_ev = pending
        stream_event_wait([next_partial, next_streams[0]], [*deps, dependency], early_ev.handle)
        return next_blocks, next_partial, tuple(next_streams)

    def finish_post_mlp_rest(self, pending, dependency: torch.Tensor):
        """Wait for remaining streams (s1, s2) after stream-0 projections have overlapped with their gather."""
        _next_blocks, _next_partial, next_streams, deps, _early_ev, done_ev = pending
        stream_event_wait(list(next_streams[1:]), [*deps, dependency], done_ev.handle)

    def finish_post_mlp(self, pending, dependency: torch.Tensor, *, channel_token: torch.Tensor | None = None):
        next_blocks, next_partial, next_streams, deps, _early_ev, done_ev = pending
        outputs = [next_partial, *next_streams]
        if channel_token is not None:
            outputs.append(channel_token)
        stream_event_wait(outputs, [*deps, dependency], done_ev.handle)
        return next_blocks, next_partial, tuple(next_streams)


__all__ = [
    "AuxContextBridge",
    "AuxLayerBridge",
    "PIPELINED_MOE_RESERVE_SMS",
    "PIPELINED_PREFILL_ROWS",
    "PipelinedLayerHelper",
    "PipelinedPrefillConfig",
    "_aux_gather_context",
    "default_pipelined_prefill",
    "half_metadata_template",
    "order_barrier",
    "pack_shard_metadata",
    "pipelined_row_lookup",
    "run_residual_add",
    "split_prefill_metadata",
]
