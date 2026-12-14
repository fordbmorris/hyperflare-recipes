# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Inkling 2 attention projection activation-mode routing."""

from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes.inkling2 import attention as inkling_attention
from hyperflare_recipes.recipes.inkling2.attention import (
    Columns,
    PreparedAttention,
    attention_projection_activation_mode,
)


def test_attention_projection_activation_mode_requires_device_and_fails_closed():
    with pytest.raises(TypeError):
        attention_projection_activation_mode(mode="prefill", tokens=4096, out_features=3792)
    assert (
        attention_projection_activation_mode(
            mode="prefill", tokens=4096, out_features=3792, device=None
        )
        == "a16"
    )
    assert (
        attention_projection_activation_mode(
            mode="prefill", tokens=4096, out_features=3792, device=torch.device("cpu")
        )
        == "a16"
    )


@pytest.mark.parametrize(
    "capability,expected",
    [
        ((12, 1), "quantized"),
        ((12, 0), "a16"),
        ((10, 3), "a16"),
        ((10, 0), "a16"),
    ],
)
def test_attention_projection_activation_mode_device_gating(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: capability)
    assert (
        attention_projection_activation_mode(
            mode="prefill",
            tokens=4096,
            out_features=3792,
            device=torch.device("cuda:0"),
        )
        == expected
    )


@pytest.mark.parametrize(
    "mode,tokens,out_features,expected",
    [
        # Small TP4 widths: local=3792, global=3280/264/264, output=4608.
        ("prefill", 2048, 3792, "quantized"),
        ("prefill", 4096, 3792, "quantized"),
        ("prefill", 8192, 3280, "quantized"),
        ("prefill", 2048, 4608, "quantized"),
        ("prefill", 2048, 1536, "quantized"),
        ("prefill", 2048, 1535, "a16"),
        ("prefill", 4096, 264, "a16"),
        ("prefill", 1024, 3792, "a16"),
        ("prefill", 2047, 3792, "a16"),
        # Mini TP1 widths: local=8600, global=6552/1056/1056, output=2304.
        ("prefill", 2048, 8600, "quantized"),
        ("prefill", 4096, 6552, "quantized"),
        ("prefill", 2048, 2304, "quantized"),
        ("prefill", 4096, 1056, "a16"),
        ("prefill", 4096, 1024, "a16"),
        # Non-prefill modes always stay on a16.
        ("decode", 2048, 4608, "a16"),
        ("verify", 2048, 4608, "a16"),
        ("decode", 1, 3792, "a16"),
    ],
)
def test_attention_projection_activation_mode_cutoffs_sm121(
    monkeypatch, mode, tokens, out_features, expected
):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 1))
    assert (
        attention_projection_activation_mode(
            mode=mode,
            tokens=tokens,
            out_features=out_features,
            device=torch.device("cuda:0"),
        )
        == expected
    )


@pytest.mark.parametrize("capability", [(12, 1), (12, 0)])
@pytest.mark.parametrize("quantized", [True, False])
@pytest.mark.parametrize(
    "spec_name,local,heads,kv_heads,hidden,tokens",
    [
        # Inkling 2 Small TP4 local (width=3792, out=4608) & global (3280/264/264, out=4608)
        ("small_local_4096", True, 12, 2, 4608, 4096),
        ("small_global_4096", False, 12, 2, 4608, 4096),
        ("small_local_1024", True, 12, 2, 4608, 1024),
        # Inkling 2 Mini TP1 local (width=8600, out=2304) & global (6552/1056/1056, out=2304)
        ("mini_local_4096", True, 24, 8, 2304, 4096),
        ("mini_global_4096", False, 24, 8, 2304, 4096),
    ],
)
def test_prepared_attention_init_forwards_activation_modes(
    monkeypatch, capability, quantized, spec_name, local, heads, kv_heads, hidden, tokens
):
    del spec_name
    import ignition.preparation.examples as examples_mod

    fake_cuda_device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: capability)
    monkeypatch.setattr(inkling_attention, "is_sm120", lambda _dev: False)

    def fake_decl(examples, role, shape, dtype, _device):
        key = (role, shape, dtype)
        if key not in examples:
            examples[key] = torch.zeros(shape, dtype=dtype)
        return examples[key]

    monkeypatch.setattr(examples_mod, "declaration_tensor", fake_decl)
    monkeypatch.setattr(
        inkling_attention,
        "persistent_empty",
        lambda shape, dtype, _device: torch.empty(shape, dtype=dtype),
    )

    class _FunctionalStub:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

    recorded = {}

    def fake_prepare_projection(source, weight, output, *, session, name, workspace, activation_mode="auto", **kwargs):
        del source, weight, output, session, workspace, kwargs
        recorded[name] = activation_mode
        return _FunctionalStub()

    monkeypatch.setattr(inkling_attention, "prepare_projection", fake_prepare_projection)
    monkeypatch.setattr(inkling_attention, "PreparedCausalConvolution", _FunctionalStub)
    monkeypatch.setattr(inkling_attention, "PreparedRMSNorm", _FunctionalStub)
    monkeypatch.setattr(inkling_attention, "PreparedHeadGate", _FunctionalStub)
    monkeypatch.setattr(inkling_attention, "PreparedRingWindow", type(
        "_RingStub",
        (_FunctionalStub,),
        {"staged_page_count": staticmethod(lambda _window, _max_q: 1)},
    ))
    monkeypatch.setattr(inkling_attention, "PreparedPagedKVWriter", _FunctionalStub)
    monkeypatch.setattr(inkling_attention, "PreparedPagedAttention", _FunctionalStub)
    monkeypatch.setattr(inkling_attention, "UnquantizedProjection", _FunctionalStub)
    monkeypatch.setattr(torch, "arange", lambda *args, device=None, **kwargs: torch.zeros(args[0], dtype=kwargs.get("dtype", torch.int32)))

    dim = 128
    conv_width = 4
    cols = Columns.of(local, heads, kv_heads, dim, conv_width, separate_inputs=False)
    widths = cols.widths()
    proj_weights = tuple(
        SimpleNamespace(tag=f"mxfp8_{i}") if quantized else torch.zeros((w, hidden), dtype=torch.bfloat16)
        for i, w in enumerate(widths)
    )
    out_weight = SimpleNamespace(tag="mxfp8_out") if quantized else torch.zeros((hidden, heads * dim), dtype=torch.bfloat16)
    weights = SimpleNamespace(
        projections=proj_weights,
        output=out_weight,
        query_clip_scale=SimpleNamespace(shape=(heads,), device=fake_cuda_device),
        key_convolution=torch.zeros((kv_heads * dim, 1, conv_width)),
        value_convolution=torch.zeros((kv_heads * dim, 1, conv_width)),
        relative_projection=torch.zeros((16, 1024)),
        relative_rows=torch.zeros((1024, 16)),
    )
    text = SimpleNamespace(
        local=lambda _layer: local,
        head_dim=dim,
        window=1024,
        convolution_width=conv_width,
        hidden=hidden,
        eps=1e-6,
    )
    cache = SimpleNamespace(
        key=torch.zeros((1, 128, kv_heads, dim), dtype=torch.float8_e4m3fn),
        value=torch.zeros((1, 128, kv_heads, dim), dtype=torch.float8_e4m3fn),
        key_history=torch.zeros((1, 3, kv_heads * dim)),
        value_history=torch.zeros((1, 3, kv_heads * dim)),
        key_rings=torch.zeros((1, 128), dtype=torch.uint8),
        value_rings=torch.zeros((1, 128), dtype=torch.uint8),
        key_scales=None,
        value_scales=None,
    )
    metadata = SimpleNamespace(
        lengths=torch.ones(1, dtype=torch.int32),
        max_query_tokens=tokens,
        page_table=torch.zeros((1, 1), dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
    )

    PreparedAttention(
        0, weights, text, cache, metadata,
        mode="prefill", tokens=tokens, session=SimpleNamespace(), workspace=None, name="layer0.attention",
    )

    for idx, width in enumerate(widths):
        expected = (
            "auto"
            if not quantized
            else ("quantized" if (capability == (12, 1) and tokens >= 2048 and width >= 1536) else "a16")
        )
        assert recorded[f"layer0.attention.projection{idx}"] == expected
    expected_out = (
        "auto"
        if not quantized
        else ("quantized" if (capability == (12, 1) and tokens >= 2048 and hidden >= 1536) else "a16")
    )
    assert recorded["layer0.attention.output"] == expected_out
