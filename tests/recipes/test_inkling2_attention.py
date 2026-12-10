# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Inkling 2 attention projection activation-mode policy tests."""

import pytest
import torch

from hyperflare_recipes.recipes.inkling2 import attention


@pytest.mark.parametrize("capability,expected", [
    ((12, 1), "quantized"),
    ((12, 0), "a16"),
    ((10, 0), "a16"),
    ((10, 3), "a16"),
])
def test_attention_projection_activation_mode_gates_quantized_to_sm121(monkeypatch, capability, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert attention.attention_projection_activation_mode(
        mode="prefill", tokens=4096, out_features=3792, device=torch.device("cuda:0"),
    ) == expected


def test_attention_projection_activation_mode_sm121_cutoffs(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 1))
    dev = torch.device("cuda:0")
    for tokens in (2048, 4096, 8192):
        for width in (1536, 3280, 3792, 4608):
            assert attention.attention_projection_activation_mode(
                mode="prefill", tokens=tokens, out_features=width, device=dev,
            ) == "quantized"
        # Narrow global K/V+lags projections stay in A16.
        assert attention.attention_projection_activation_mode(
            mode="prefill", tokens=tokens, out_features=264, device=dev,
        ) == "a16"
    for tokens in (1, 64, 512, 1024):
        assert attention.attention_projection_activation_mode(
            mode="prefill", tokens=tokens, out_features=3792, device=dev,
        ) == "a16"
    for mode in ("decode", "verify"):
        for tokens in (1, 8, 32, 64, 2048):
            assert attention.attention_projection_activation_mode(
                mode=mode, tokens=tokens, out_features=3792, device=dev,
            ) == "a16"
    assert attention.attention_projection_activation_mode(
        mode="prefill", tokens=4096, out_features=3792, device=torch.device("cpu"),
    ) == "a16"
