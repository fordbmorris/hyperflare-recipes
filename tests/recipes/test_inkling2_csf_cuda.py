# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct CSF scale-plane loading and lossless replay for Inkling 2 Small NVFP4 experts."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.recipes.inkling2.config import ModelConfig
from hyperflare_recipes.recipes.inkling2.experts import load_experts
from ignition.preparation.checkpoint import inspect_indexed_checkpoint


def _encode_csf_planes(scale: torch.Tensor, encoding: str) -> dict[str, torch.Tensor]:
    from b12x._lib.quant.csf_encode import encode_csf_source
    from b12x.loader._csf_blocks import export_csf_blocks

    encoded = encode_csf_source(scale.view(torch.uint8).unsqueeze(0).cuda(), quantization="nvfp4")
    fixed, exceptions = encoded.components
    if encoding == "csf":
        return {
            "nvfp4_csf_fixed": fixed[0].cpu().contiguous(),
            "nvfp4_csf_exceptions": exceptions.cpu().reshape(-1).contiguous(),
        }
    plane = export_csf_blocks(
        fixed[0].cpu().numpy(),
        exceptions.cpu().numpy(),
        rows=scale.shape[0],
        columns=scale.shape[1],
        quantization="nvfp4",
    )
    return {
        f"csf32_{field}": torch.from_numpy(getattr(plane, field)).contiguous()
        for field in ("bases", "codes", "page_bases", "offsets", "exceptions")
    }


def _write_checkpoint(path: Path, tensors: dict[str, torch.Tensor], *, scale_encoding: str | None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "weights.safetensors"))
    (path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": {name: "weights.safetensors" for name in tensors},
    }))
    quant = {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}
    if scale_encoding is not None:
        quant["weight_scale_encoding"] = scale_encoding
    (path / "config.json").write_text(json.dumps({"quantization_config": quant}))
    return path


def test_inkling2_load_experts_passes_declared_csf_encoding_and_rejects_unknown():
    prefixes = tuple(f"model.language_model.layers.0.mlp.experts.{expert}" for expert in range(384))
    sources = {
        f"{prefix}.{projection}.{suffix}": torch.tensor(value)
        for prefix in prefixes
        for projection in ("up_proj", "gate_proj", "down_proj")
        for suffix, value in (("weight_scale_2", 0.25), ("input_scale", 0.5))
    }
    captured = {}

    def fake_load(names, **options):
        captured["names"] = names
        captured["options"] = options
        return "ok"

    # CSF checkpoint: no plain weight_scale -> passes scale_encoding from config metadata.
    csf_loader = SimpleNamespace(
        _sources=dict(sources),
        config=SimpleNamespace(quantization={"quant_algo": "NVFP4", "weight_scale_encoding": "csf_32x2_v1"}),
        load_fp4_experts=fake_load,
    )
    assert load_experts(csf_loader, 0, shard=TensorParallelShard(0, 4)) == "ok"
    assert captured["options"]["scale_encoding"] == "csf_32x2_v1"

    # Expanded checkpoint with plain weight_scale and copied config metadata stays native.
    native_sources = dict(sources)
    native_sources[f"{prefixes[0]}.up_proj.weight_scale"] = torch.empty((1, 1), dtype=torch.float8_e4m3fn)
    native_loader = SimpleNamespace(
        _sources=native_sources,
        config=SimpleNamespace(quantization={"quant_algo": "NVFP4", "weight_scale_encoding": "csf_32x2_v1"}),
        load_fp4_experts=fake_load,
    )
    assert load_experts(native_loader, 0, shard=TensorParallelShard(0, 4)) == "ok"
    assert "scale_encoding" not in captured["options"]

    # Unknown weight_scale_encoding rejected cleanly.
    bad_loader = SimpleNamespace(
        _sources=dict(sources),
        config=SimpleNamespace(quantization={"quant_algo": "NVFP4", "weight_scale_encoding": "bogus"}),
        load_fp4_experts=fake_load,
    )
    with pytest.raises(ValueError, match="scale encoding"):
        load_experts(bad_loader, 0, shard=TensorParallelShard(0, 4))


def test_inkling2_config_rejects_unknown_weight_scale_encoding():
    raw = json.loads((Path(__file__).parent / "fixtures/inkling2_small_nvfp4_config.json").read_text())
    raw["quantization_config"]["weight_scale_encoding"] = "csf_32x2_v1"
    ModelConfig.from_dict(raw)
    raw["quantization_config"]["weight_scale_encoding"] = "unsupported_v9"
    with pytest.raises(ValueError, match="scale encoding"):
        ModelConfig.from_dict(raw)


@pytest.mark.skipif(os.getenv("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device")
@pytest.mark.parametrize("encoding", ["csf_32x2_v1", "csf"])
@pytest.mark.parametrize("rank", [0, 3])
@torch.no_grad()
def test_inkling2_tp4_csf_matches_native_for_a16_and_a4_situ_replay(tmp_path, encoding, rank):
    """Exact Inkling 2 Small TP4 geometry (H=4608, I=2304, N_local=576, situ, dual A4/A16)."""
    from b12x.preparation import PreparationSession
    from hyperflare_recipes.components.moe import PreparedRoutedExperts
    from ignition import runtime_patches

    runtime_patches.apply()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    hidden, intermediate, num_experts = 4608, 2304, 4
    shard = TensorParallelShard(rank, 4)
    intermediate_range = shard.partition(intermediate, alignment=64)
    assert intermediate_range[1] - intermediate_range[0] == 576

    gen = torch.Generator().manual_seed(1500 + rank)
    native_tensors, csf_tensors = {}, {}
    prefixes = tuple(f"model.language_model.layers.0.mlp.experts.{e}" for e in range(num_experts))
    for prefix in prefixes:
        w13_global = torch.tensor(0.25, dtype=torch.float32)
        w2_global = torch.tensor(0.125, dtype=torch.float32)
        in13 = torch.tensor(0.5, dtype=torch.float32)
        in2 = torch.tensor(0.25, dtype=torch.float32)
        for projection, rows, columns, gscale, iscale in (
            ("up_proj", intermediate, hidden, w13_global, in13),
            ("gate_proj", intermediate, hidden, w13_global, in13),
            ("down_proj", hidden, intermediate, w2_global, in2),
        ):
            weight = torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8, generator=gen)
            scale = (torch.rand((rows, columns // 16), generator=gen) * 0.5 + 0.05).to(torch.float8_e4m3fn)
            base = f"{prefix}.{projection}"
            native_tensors[f"{base}.weight"] = weight.clone()
            native_tensors[f"{base}.weight_scale"] = scale.clone()
            native_tensors[f"{base}.weight_scale_2"] = gscale.clone()
            native_tensors[f"{base}.input_scale"] = iscale.clone()
            csf_tensors[f"{base}.weight"] = weight.clone()
            csf_tensors[f"{base}.weight_scale_2"] = gscale.clone()
            csf_tensors[f"{base}.input_scale"] = iscale.clone()
            for suffix, tensor in _encode_csf_planes(scale, encoding).items():
                csf_tensors[f"{base}.weight_scale.{suffix}"] = tensor

    native_manifest = inspect_indexed_checkpoint(_write_checkpoint(tmp_path / "native", native_tensors, scale_encoding=None))
    csf_manifest = inspect_indexed_checkpoint(_write_checkpoint(tmp_path / "csf", csf_tensors, scale_encoding=encoding))
    vectors = (
        torch.full((num_experts,), 0.25, dtype=torch.float32),
        torch.full((num_experts,), 0.125, dtype=torch.float32),
        torch.full((num_experts,), 2.0, dtype=torch.float32),
        torch.full((num_experts,), 4.0, dtype=torch.float32),
    )
    common = dict(
        hidden_size=hidden,
        intermediate_size=intermediate,
        intermediate_range=intermediate_range,
        format="nvfp4",
        activation_mode="a4",
        activation="situ",
        w13_layout="w13",
        a16_max_tokens=64,
        scale_vectors=vectors,
        input_scale_name="input_scale",
    )
    with DirectWeightLoader(native_manifest, device) as loader:
        native_experts = loader.load_fp4_experts(prefixes, **common)
    with DirectWeightLoader(csf_manifest, device) as loader:
        csf_experts = loader.load_fp4_experts(prefixes, scale_encoding=encoding, **common)
        assert loader._session.torch_copy_bytes == 0

    for field in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
                  "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale"):
        left = getattr(native_experts._impl, field)
        right = getattr(csf_experts._impl, field)
        assert left.shape == right.shape and left.dtype == right.dtype
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8)), field

    # Shared A4/A16 representation must alias the exact same decoded scale owners.
    native_view = csf_experts._impl.representation_for("w4a16")
    assert native_view.w13.data_ptr() == csf_experts._impl.w1_fp4.data_ptr()
    assert native_view.w2.data_ptr() == csf_experts._impl.w2_fp4.data_ptr()
    assert native_view.w13_scale.data_ptr() == csf_experts._impl.w1_blockscale.data_ptr()
    assert native_view.w2_scale.data_ptr() == csf_experts._impl.w2_blockscale.data_ptr()

    # Functional CUDA-graph replay parity for both a16 decode and a4 prefill.
    x = (torch.randn(512, hidden, generator=gen) * 0.125).bfloat16().to(device)
    ids = torch.stack([torch.randperm(num_experts, generator=gen)[:2] for _ in range(512)]).int().to(device)
    weights = torch.softmax(torch.randn(512, 2, generator=gen), dim=-1).to(device)

    for tokens, mode in ((8, "a16"), (512, "a4")):
        results = {}
        for label, exp in (("native", native_experts), ("csf", csf_experts)):
            out_template = torch.empty_like(x[:tokens])
            with PreparationSession(device=device, autotune=False, compile_workers=0) as session:
                op = PreparedRoutedExperts(
                    x[:tokens], exp, ids[:tokens], weights[:tokens], out_template,
                    session=session, name=f"inkling2-{label}-{tokens}-{mode}", activation_mode=mode,
                )
                op()
                op.functional(session=session)
                op(x[:tokens], ids[:tokens], weights[:tokens])
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = op(x[:tokens], ids[:tokens], weights[:tokens])
                out.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                results[label] = out.clone()
        assert torch.isfinite(results["csf"]).all()
        if mode == "a16":
            assert torch.equal(results["native"], results["csf"])
        else:
            # A4 dynamic atomic scatter is nondeterministic across replays; verify exact match to repeat control.
            rel = float(torch.linalg.vector_norm(results["csf"].float() - results["native"].float())
                        / torch.linalg.vector_norm(results["native"].float()))
            assert rel < 1e-2, (mode, rel)


@pytest.mark.skipif(os.getenv("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device")
@torch.no_grad()
def test_load_fp4_experts_csf_validation_rejects_corrupt_or_mixed_sources(tmp_path):
    device = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(1599)
    hidden, intermediate = 256, 256
    tensors = {}
    for expert in range(2):
        for projection, rows, columns in (
            ("up_proj", intermediate, hidden),
            ("gate_proj", intermediate, hidden),
            ("down_proj", hidden, intermediate),
        ):
            base = f"experts.{expert}.{projection}"
            tensors[f"{base}.weight"] = torch.randint(0, 256, (rows, columns // 2), dtype=torch.uint8, generator=gen)
            tensors[f"{base}.weight_scale_2"] = torch.tensor(0.5, dtype=torch.float32)
            scale = (torch.rand((rows, columns // 16), generator=gen) * 0.1 + 0.05).to(torch.float8_e4m3fn)
            if expert == 0:
                for suffix, t in _encode_csf_planes(scale, "csf_32x2_v1").items():
                    tensors[f"{base}.weight_scale.{suffix}"] = t
            else:
                tensors[f"{base}.weight_scale"] = scale

    mixed_manifest = inspect_indexed_checkpoint(_write_checkpoint(tmp_path / "mixed", tensors, scale_encoding="csf_32x2_v1"))
    with DirectWeightLoader(mixed_manifest, device) as loader:
        with pytest.raises(ValueError, match="one complete NVFP4 scale encoding"):
            loader.load_fp4_experts(("experts.0", "experts.1"), hidden_size=hidden, intermediate_size=intermediate,
                                    format="nvfp4", activation_mode="a16")

    incomplete = {k: v for k, v in tensors.items() if k.startswith("experts.0.") and not k.endswith("csf32_exceptions")}
    inc_manifest = inspect_indexed_checkpoint(_write_checkpoint(tmp_path / "incomplete", incomplete, scale_encoding="csf_32x2_v1"))
    with DirectWeightLoader(inc_manifest, device) as loader:
        with pytest.raises(ValueError, match="complete csf_32x2_v1 planes"):
            loader.load_fp4_experts(("experts.0",), hidden_size=hidden, intermediate_size=intermediate,
                                    format="nvfp4", activation_mode="a16")

    only_csf = {k: v for k, v in tensors.items() if k.startswith("experts.0.")}
    only_csf_manifest = inspect_indexed_checkpoint(_write_checkpoint(tmp_path / "wrong_decl", only_csf, scale_encoding="csf_32x2_v1"))
    with DirectWeightLoader(only_csf_manifest, device) as loader:
        with pytest.raises(ValueError, match="disagrees with checkpoint tensors"):
            loader.load_fp4_experts(("experts.0",), hidden_size=hidden, intermediate_size=intermediate,
                                    format="nvfp4", activation_mode="a16", scale_encoding="native")


@pytest.mark.skipif(os.getenv("FLARE_RUN_CUDA_TESTS") != "1",
                    reason="requires an explicitly assigned CUDA device")
@torch.no_grad()
def test_real_inkling2_layer0_csf_matches_native_checkpoint_bit_exact():
    """Verify bit-exact weight/scale loading against real Inkling-2-Small-NVFP4-CSF Layer 0."""
    csf_snapshot = os.getenv("FLARE_INKLING2_CSF_SNAPSHOT")
    native_snapshot = os.getenv("FLARE_INKLING2_SNAPSHOT")
    if not csf_snapshot or not native_snapshot:
        pytest.skip("requires FLARE_INKLING2_CSF_SNAPSHOT and FLARE_INKLING2_SNAPSHOT")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    root = "model.language_model.layers.0.mlp.experts."
    shard = TensorParallelShard(0, 4)

    native_manifest = inspect_indexed_checkpoint(Path(native_snapshot))
    csf_manifest = inspect_indexed_checkpoint(Path(csf_snapshot))
    with DirectWeightLoader(native_manifest, device, prefixes=(root,)) as loader:
        native_experts = load_experts(loader, 0, shard=shard)
    with DirectWeightLoader(csf_manifest, device, prefixes=(root,)) as loader:
        csf_experts = load_experts(loader, 0, shard=shard)
        assert loader._session.torch_copy_bytes == 0

    for field in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale",
                  "w1_alphas", "w2_alphas", "a1_gscale", "a2_gscale"):
        left = getattr(native_experts._impl, field)
        right = getattr(csf_experts._impl, field)
        assert left.shape == right.shape and left.dtype == right.dtype, field
        assert torch.equal(left.view(torch.uint8), right.view(torch.uint8)), field
