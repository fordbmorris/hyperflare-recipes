# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120/SM121 CUDA parity and graph-replay tests for Inkling 2 relative attention paths.

Verifies `PreparedAttention` at Inkling 2 Small TP4 geometry (`12Q/2KV`, `head_dim=128`,
`window=1024`, `ring=1152`, `rel_extent=1024`) across:
- Local and global decode (`B=1, 8`, wrap-around starts, inactive rows)
- Local and global verify (`B=1, 4`, `W=3, 8`, uncommitted ring preservation + `commit`)
- Global prefill (`start=0` and non-zero prefix `start=256`, `M=128, 512`)
- Local prefill staying on `PreparedPagedAttention` (factored relative bias)
- `compile_forward` + CUDA graph replay with mutated metadata (`starts`, `state_rows`, `cu_seqlens_q`)
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.recipes.inkling2 import attention as inkling_attention
from hyperflare_recipes.recipes.inkling2.attention import (
    AttentionWeights,
    Columns,
    LayerCache,
    PreparedAttention,
    RELATIVE_RANK,
)
from hyperflare_recipes.recipes.inkling2.pool import ContinuationPool, KV_DTYPE, PAGE_TOKENS, RankGeometry
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires an assigned SM120/SM121 CUDA device",
)

HIDDEN = 256
HEADS = 12
KV_HEADS = 2
DIM = 128
WINDOW = 1024
RING = WINDOW + PAGE_TOKENS
REL_EXTENT = 1024
CONV_WIDTH = 4


def _fake_text():
    return SimpleNamespace(
        hidden=HIDDEN,
        heads=HEADS * 4,
        kv_heads=KV_HEADS * 4,
        head_dim=DIM,
        window=WINDOW,
        convolution_width=CONV_WIDTH,
        qk_clip=6.0,
        relative_clip=6.0,
        log_scaling_floor=1.0,
        log_scaling_alpha=0.1,
        eps=1e-6,
        layers=6,
        global_period=6,
        local=lambda layer: (layer + 1) % 6 != 0,
        global_layers=(5,),
        local_layers=(0, 1, 2, 3, 4),
    )


def _random_weights(*, local: bool, device: torch.device, seed: int) -> AttentionWeights:
    gen = torch.Generator(device=device).manual_seed(seed)
    columns = Columns.of(local, HEADS, KV_HEADS, DIM, CONV_WIDTH, separate_inputs=False)
    projections = tuple(
        (torch.randn(width, HIDDEN, generator=gen, device=device, dtype=torch.bfloat16) * 0.05)
        for width in columns.widths()
    )
    query_clip_scale = torch.full((HEADS, 1), 0.85, device=device, dtype=torch.bfloat16)
    relative_clip_scale = torch.full((HEADS, 1), 0.85, device=device, dtype=torch.bfloat16)
    rel_proj = (torch.randn(RELATIVE_RANK, REL_EXTENT, generator=gen, device=device, dtype=torch.bfloat16) * 0.1)
    rel_rows = rel_proj.t().contiguous()
    if local:
        key_conv = torch.randn(KV_HEADS * DIM, 1, CONV_WIDTH, generator=gen, device=device, dtype=torch.bfloat16) * 0.2
        val_conv = torch.randn(KV_HEADS * DIM, 1, CONV_WIDTH, generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    else:
        key_conv = torch.randn(CONV_WIDTH, KV_HEADS * DIM, generator=gen, device=device, dtype=torch.bfloat16) * 0.2
        val_conv = torch.randn(CONV_WIDTH, KV_HEADS * DIM, generator=gen, device=device, dtype=torch.bfloat16) * 0.2
    output = torch.randn(HIDDEN, HEADS * DIM, generator=gen, device=device, dtype=torch.bfloat16) * 0.05
    return AttentionWeights(
        projections=projections,
        query_clip_scale=query_clip_scale,
        relative_clip_scale=relative_clip_scale,
        relative_projection=rel_proj,
        relative_rows=rel_rows,
        key_convolution=key_conv,
        value_convolution=val_conv,
        output=output,
    )


def _clone_pool_state(pool: ContinuationPool, layer: int, local: bool):
    if local:
        return (
            pool.ring_rows(layer, "key").clone(),
            pool.ring_rows(layer, "value").clone(),
            pool.history(layer, "key_convolution").clone(),
            pool.history(layer, "value_convolution").clone(),
        )
    return (
        pool.cache(layer, "key").clone(),
        pool.cache(layer, "value").clone(),
        pool.history(layer, "key_convolution").clone(),
        pool.history(layer, "value_convolution").clone(),
    )


def _restore_pool_state(pool: ContinuationPool, layer: int, local: bool, state):
    if local:
        pool.ring_rows(layer, "key").copy_(state[0])
        pool.ring_rows(layer, "value").copy_(state[1])
    else:
        pool.cache(layer, "key").copy_(state[0])
        pool.cache(layer, "value").copy_(state[1])
    pool.history(layer, "key_convolution").copy_(state[2])
    pool.history(layer, "value_convolution").copy_(state[3])


def _seed_pool(pool: ContinuationPool, layer: int, local: bool, device: torch.device, seed: int):
    gen = torch.Generator(device=device).manual_seed(seed)
    if local:
        kr = pool.ring_rows(layer, "key")
        vr = pool.ring_rows(layer, "value")
        k_vals = (torch.randn(kr.shape[0], RING, KV_HEADS, DIM, generator=gen, device=device) * 0.5).to(KV_DTYPE)
        v_vals = (torch.randn(vr.shape[0], RING, KV_HEADS, DIM, generator=gen, device=device) * 0.5).to(KV_DTYPE)
        kr.copy_(k_vals.view(torch.uint8).view(kr.shape[0], -1))
        vr.copy_(v_vals.view(torch.uint8).view(vr.shape[0], -1))
    else:
        kc = pool.cache(layer, "key")
        vc = pool.cache(layer, "value")
        kc.copy_((torch.randn(kc.shape, generator=gen, device=device) * 0.5).to(KV_DTYPE))
        vc.copy_((torch.randn(vc.shape, generator=gen, device=device) * 0.5).to(KV_DTYPE))
    kh = pool.history(layer, "key_convolution")
    vh = pool.history(layer, "value_convolution")
    kh.copy_(torch.randn(kh.shape, generator=gen, device=device, dtype=kh.dtype) * 0.25)
    vh.copy_(torch.randn(vh.shape, generator=gen, device=device, dtype=vh.dtype) * 0.25)


def _build_pair(
    monkeypatch,
    *,
    layer: int,
    mode: str,
    tokens: int,
    batch: int,
    max_q: int,
    pages_per_req: int,
    device: torch.device,
    seed: int,
):
    text = _fake_text()
    local = text.local(layer)
    geom = RankGeometry.of(text, 4)
    total_pages = max(batch * pages_per_req + 4, 16)
    pool = ContinuationPool.allocate(text, geom, max(batch + 2, 10), total_pages, device)
    _seed_pool(pool, layer, local, device, seed)
    weights = _random_weights(local=local, device=device, seed=seed + 1)
    m = Metadata.allocate(tokens, batch, pages_per_req, device, max_query_tokens=max_q)

    with RecordedPreparationSession(
        device=device,
        checkpoint=f"t21-sm121-rel-{layer}-{mode}",
        workload_schema=f"t21-{mode}-{tokens}-{batch}-{max_q}",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        fast = PreparedAttention(
            layer,
            weights,
            text,
            LayerCache.of(pool, layer),
            m,
            mode=mode,
            tokens=tokens,
            session=session,
            workspace=arena,
            name="fast",
            tuning_page_count=total_pages,
        )
        session.tune(show_progress=False)

    monkeypatch.setattr(inkling_attention, "supports_relative_decode", lambda **kwargs: False)
    monkeypatch.setattr(inkling_attention, "supports_relative_prefill", lambda **kwargs: False)
    with RecordedPreparationSession(
        device=device,
        checkpoint=f"t21-sm121-ref-{layer}-{mode}",
        workload_schema=f"t21-ref-{mode}-{tokens}-{batch}-{max_q}",
        numerical_policy="default",
        autotune_effort="off",
    ) as session:
        arena = ScratchArena(device)
        session.register_scratch(arena)
        ref = PreparedAttention(
            layer,
            weights,
            text,
            LayerCache.of(pool, layer),
            m,
            mode=mode,
            tokens=tokens,
            session=session,
            workspace=arena,
            name="ref",
            tuning_page_count=total_pages,
        )
        session.tune(show_progress=False)
    monkeypatch.undo()
    return text, pool, weights, m, fast, ref


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float((af - bf).norm().item() / max(bf.norm().item(), 1e-6))


@torch.no_grad()
@pytest.mark.parametrize("layer", [0, 5])
@pytest.mark.parametrize(
    "mode,batch,max_q,starts,lengths",
    [
        ("decode", 1, 1, [320], [1]),
        ("decode", 8, 1, [0, 127, 1023, 1151, 2305, 512, 1024, 900], [1, 1, 1, 1, 1, 0, 1, 1]),
        ("verify", 1, 8, [1020], [8]),
        ("verify", 4, 3, [0, 1149, 1500, 400], [3, 3, 2, 0]),
    ],
)
def test_relative_decode_and_verify_match_paged_reference(monkeypatch, layer, mode, batch, max_q, starts, lengths):
    device = torch.device("cuda", 0)
    tokens = batch * max_q
    pages_per_req = 24
    text, pool, weights, m, fast, ref = _build_pair(
        monkeypatch,
        layer=layer,
        mode=mode,
        tokens=tokens,
        batch=batch,
        max_q=max_q,
        pages_per_req=pages_per_req,
        device=device,
        seed=100 + layer * 10 + batch + max_q,
    )
    local = text.local(layer)
    assert fast.use_relative_decode is True
    assert fast.gate is None
    assert ref.use_relative_decode is False

    state_rows = torch.tensor(
        [idx + 1 if lengths[idx] > 0 else 0 for idx in range(batch)], dtype=torch.int64, device=device
    )
    page_table = (
        torch.arange(batch * pages_per_req, dtype=torch.int32, device=device).view(batch, pages_per_req)
    )
    starts_t = torch.tensor(starts, dtype=torch.int64, device=device)
    lengths_t = torch.tensor(lengths, dtype=torch.int32, device=device)
    # Build global slots matching page_table[b, pos // 128] * 128 + pos % 128
    slots = torch.full((batch, max_q), -1, dtype=torch.int64, device=device)
    for b in range(batch):
        for j in range(lengths[b]):
            pos = starts[b] + j
            pg = int(page_table[b, pos // PAGE_TOKENS].item())
            slots[b, j] = pg * PAGE_TOKENS + (pos % PAGE_TOKENS)
    m.set(starts_t, lengths_t, state_rows, page_table, slots, torch.tensor([sum(l > 0 for l in lengths)], device=device))

    gen = torch.Generator(device=device).manual_seed(999 + layer)
    streams = tuple(
        torch.randn(tokens, HIDDEN, generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        for _ in weights.projections
    )
    saved = _clone_pool_state(pool, layer, local)

    fast_att, fast_part, fast_vals = fast.attend(streams, m)
    fast_after = _clone_pool_state(pool, layer, local)

    _restore_pool_state(pool, layer, local, saved)
    ref_att, ref_part, ref_vals = ref.attend(streams, m)
    ref_after = _clone_pool_state(pool, layer, local)

    live = int(sum(lengths))
    assert _rel_l2(fast_att[:live], ref_att[:live]) < 1.5e-2
    assert _rel_l2(fast_part[:live], ref_part[:live]) < 1.5e-2
    # Cache / ring mutation parity:
    if mode == "verify" and local:
        # Uncommitted verify MUST NOT mutate committed local rings!
        assert torch.equal(fast_after[0], saved[0])
        assert torch.equal(fast_after[1], saved[1])
        # Verify explicit commit matches reference commit byte-for-byte.
        counts = torch.tensor([min(l, max(1, l - 1)) if l > 0 else 0 for l in lengths], dtype=torch.int32, device=device)
        _restore_pool_state(pool, layer, local, saved)
        fast.commit(fast_vals, counts, m)
        fast_committed = _clone_pool_state(pool, layer, local)
        _restore_pool_state(pool, layer, local, saved)
        ref.commit(ref_vals, counts, m)
        ref_committed = _clone_pool_state(pool, layer, local)
        assert torch.equal(fast_committed[0], ref_committed[0])
        assert torch.equal(fast_committed[1], ref_committed[1])
    elif mode == "decode":
        # Decode writes directly to ring (local) or paged cache (global) byte-for-byte!
        assert torch.equal(fast_after[0], ref_after[0])
        assert torch.equal(fast_after[1], ref_after[1])


@torch.no_grad()
@pytest.mark.parametrize("start,tokens", [(0, 128), (256, 512)])
def test_global_relative_prefill_matches_paged_reference_and_local_stays_paged(monkeypatch, start, tokens):
    device = torch.device("cuda", 0)
    pages_per_req = 16
    # Global layer 5 uses relative_prefill:
    text, pool, weights, m, fast, ref = _build_pair(
        monkeypatch,
        layer=5,
        mode="prefill",
        tokens=tokens,
        batch=1,
        max_q=tokens,
        pages_per_req=pages_per_req,
        device=device,
        seed=500 + start,
    )
    assert fast.use_relative_prefill is True
    assert fast.gate is None
    assert ref.use_relative_prefill is False

    page_table = torch.arange(pages_per_req, dtype=torch.int32, device=device).view(1, pages_per_req)
    slots = torch.arange(start, start + tokens, dtype=torch.int64, device=device).view(1, tokens)
    m.set(
        torch.tensor([start], dtype=torch.int64, device=device),
        torch.tensor([tokens], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int64, device=device),
        page_table,
        slots,
        torch.tensor([1], device=device),
    )
    gen = torch.Generator(device=device).manual_seed(777 + start)
    streams = tuple(
        torch.randn(tokens, HIDDEN, generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        for _ in weights.projections
    )
    saved = _clone_pool_state(pool, 5, False)
    fast_att, fast_part, _ = fast.attend(streams, m)
    _restore_pool_state(pool, 5, False, saved)
    ref_att, ref_part, _ = ref.attend(streams, m)

    assert _rel_l2(fast_att, ref_att) < 1.5e-2
    assert _rel_l2(fast_part, ref_part) < 1.5e-2

    # Local layer 0 prefill MUST stay on PreparedPagedAttention (factored bias is faster on GB10 SM121):
    _, _, _, _, local_fast, _ = _build_pair(
        monkeypatch,
        layer=0,
        mode="prefill",
        tokens=tokens,
        batch=1,
        max_q=tokens,
        pages_per_req=pages_per_req,
        device=device,
        seed=600 + start,
    )
    assert local_fast.use_relative_prefill is False
    assert local_fast.gate is not None


@torch.no_grad()
@pytest.mark.parametrize("layer,mode,batch,max_q", [(0, "decode", 4, 1), (5, "verify", 2, 3), (5, "prefill", 1, 256)])
def test_compiled_cuda_graph_replay_with_mutated_metadata(monkeypatch, layer, mode, batch, max_q):
    device = torch.device("cuda", 0)
    tokens = batch * max_q
    pages_per_req = 16
    text, pool, weights, m, fast, _ = _build_pair(
        monkeypatch,
        layer=layer,
        mode=mode,
        tokens=tokens,
        batch=batch,
        max_q=max_q,
        pages_per_req=pages_per_req,
        device=device,
        seed=800 + layer * 3 + max_q,
    )
    local = text.local(layer)
    assert (fast.use_relative_prefill if mode == "prefill" else fast.use_relative_decode) is True

    gen = torch.Generator(device=device).manual_seed(888 + layer)
    streams = tuple(
        torch.randn(tokens, HIDDEN, generator=gen, device=device, dtype=torch.bfloat16) * 0.5
        for _ in weights.projections
    )
    page_table = torch.arange(batch * pages_per_req, dtype=torch.int32, device=device).view(batch, pages_per_req)

    def _set_meta(starts_list, lengths_list, rows_list):
        slots = torch.full((batch, max_q), -1, dtype=torch.int64, device=device)
        for b in range(batch):
            for j in range(lengths_list[b]):
                pos = starts_list[b] + j
                pg = int(page_table[b, pos // PAGE_TOKENS].item())
                slots[b, j] = pg * PAGE_TOKENS + (pos % PAGE_TOKENS)
        m.set(
            torch.tensor(starts_list, dtype=torch.int64, device=device),
            torch.tensor(lengths_list, dtype=torch.int32, device=device),
            torch.tensor(rows_list, dtype=torch.int64, device=device),
            page_table,
            slots,
            torch.tensor([sum(x > 0 for x in lengths_list)], device=device),
        )

    compiled = compile_forward(lambda: fast.attend(streams, m)[0])

    # Warmup / compile on state A:
    starts_a = [100 + 37 * b for b in range(batch)]
    lengths_a = [max_q for _ in range(batch)]
    rows_a = [b + 1 for b in range(batch)]
    _set_meta(starts_a, lengths_a, rows_a)
    saved_a = _clone_pool_state(pool, layer, local)
    _ = compiled()
    _restore_pool_state(pool, layer, local, saved_a)

    # Capture CUDA graph:
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_buf = compiled()
    torch.cuda.synchronize(device)

    # Replay on mutated state B (different starts, lengths, state_rows) and verify against eager:
    starts_b = [512 + 129 * b for b in range(batch)]
    lengths_b = [max(1, max_q - (b % 2)) for b in range(batch)]
    rows_b = [batch - b for b in range(batch)]
    _restore_pool_state(pool, layer, local, saved_a)
    _set_meta(starts_b, lengths_b, rows_b)
    graph.replay()
    torch.cuda.synchronize(device)
    graph_out = out_buf.clone()

    _restore_pool_state(pool, layer, local, saved_a)
    eager_out = fast.attend(streams, m)[0]
    live = int(sum(lengths_b))
    torch.testing.assert_close(graph_out[:live], eager_out[:live], rtol=0, atol=0)
