# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct loading of Inkling 2 vocabulary, whole-head attention and expert intermediate shards."""

from dataclasses import dataclass
from functools import cached_property

import torch

from hyperflare_recipes.components.weights import DirectWeightLoader
from ignition.preparation.persistent import persistent_copy, persistent_zeros

from .attention import AttentionWeights, attention_weights
from .config import ModelConfig, TEXT_PREFIX
from ignition.preparation.rebuild_manifest import weight_container


def load_exact_bfloat16(loader, name):
    """A BF16 or exact-BF16-upcast FP32 checkpoint tensor, delivered as BF16."""
    narrowed = loader.load_tensor(name, dtype=torch.bfloat16)
    if loader._sources[name].dtype != torch.bfloat16:
        if not torch.equal(narrowed.float(), loader.load_tensor(name, temporary=True)):
            raise ValueError(f"{name}: FP32 values are not exact BF16 upcasts, so BF16 delivery would round them")
    return narrowed


def scaled_query(query, hidden):
    return persistent_copy(query.float().reshape(-1, hidden) * hidden ** -0.5)


@weight_container(('attention', 'experts', 'router', 'correction', 'attention_convolution', 'mlp_convolution', 'input_norms', 'mlp_norm', 'attention_query', 'mlp_query', 'controllers', 'message_queries'))
@dataclass(frozen=True)
class LayerWeights:
    attention: AttentionWeights
    experts: object
    router: torch.Tensor
    correction: torch.Tensor
    attention_convolution: torch.Tensor
    mlp_convolution: torch.Tensor
    input_norms: tuple[torch.Tensor, ...]
    mlp_norm: torch.Tensor
    attention_query: torch.Tensor | None
    mlp_query: torch.Tensor
    controllers: object | None = None
    message_queries: torch.Tensor | None = None


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    layers: tuple[LayerWeights, ...]
    embedding: torch.Tensor
    embedding_norm: torch.Tensor
    final_norm: torch.Tensor
    output_query: torch.Tensor
    # BF16 rows, or an MXFP8 weight when the plan stores the vocabulary head as MXFP8.
    unembedding: object
    allocated_bytes: int
    draft: object | None = None
    vision: object | None = None
    cross_pass_queries_t: torch.Tensor | None = None
    scale_scratch: tuple[torch.Tensor, ...] = ()

    @property
    def rank(self):
        return self.shard.rank

    @property
    def world(self):
        return self.shard.world_size

    @property
    def head(self):
        return self.unembedding

    @property
    def embed_norm(self):
        return self.embedding_norm

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, drafting=True, vision=True, layers=None,
             draft_head_quantization=None, markov_head_quantization=None, online_mxfp8=False,
             dspark_online_mxfp8=None, mxfp8_vocabulary_head=False, expert_scale_compression="csf"):
        """Load target and optional draft weights with independent online MXFP8 conversion controls.

        `online_mxfp8` stores each decoder layer's fused attention input and output projections as MXFP8.
        `dspark_online_mxfp8` stores DSpark's qkv, attention output, and recurrent context projections
        as MXFP8 (defaults to `online_mxfp8` when omitted). `mxfp8_vocabulary_head` stores this rank's
        unembedding shard as MXFP8 and releases its BF16 rows after deriving any DSpark proposal heads.
        """
        if type(online_mxfp8) is not bool:
            raise ValueError("target attention online MXFP8 conversion must be a boolean")
        if dspark_online_mxfp8 is None:
            dspark_online_mxfp8 = online_mxfp8
        elif type(dspark_online_mxfp8) is not bool:
            raise ValueError("DSpark online MXFP8 conversion must be a boolean")
        if type(mxfp8_vocabulary_head) is not bool:
            raise ValueError("vocabulary head online MXFP8 conversion must be a boolean")
        if expert_scale_compression not in (None, "csf"):
            raise ValueError("expert scale compression must be None or 'csf'")
        before = torch.cuda.memory_allocated(device)
        loader_type = InklingWeightLoader
        if "model.llm.embed.weight" in manifest.tensors:
            from .mini_weights import MiniWeightLoader
            loader_type = MiniWeightLoader
        with loader_type(manifest, device, shard=shard, progress=progress, vision=vision,
                         online_mxfp8=online_mxfp8,
                         expert_scale_compression=expert_scale_compression) as loader:
            c = loader.config
            count = c.text.layers if layers is None else layers
            if type(count) is not int or not 1 <= count <= c.text.layers:
                raise ValueError("decoder layer count must fit the checkpoint")
            first, last = shard.padded_partition(c.text.vocabulary, alignment=64)
            def vocabulary_rows(name, temporary=False):
                allocate = torch.zeros if temporary else persistent_zeros
                value = allocate((last - first, c.text.hidden), dtype=torch.bfloat16, device=device)
                stop = min(last, c.text.vocabulary)
                loader._copy(value[:stop - first], loader._sources[name][first:stop])
                loader._session.flush()
                return value
            embedding = vocabulary_rows(TEXT_PREFIX + ".embed_tokens.weight")
            head = vocabulary_rows("lm_head.weight", temporary=mxfp8_vocabulary_head)
            loaded = tuple(loader.load_layer(index) for index in range(count))
            scale_scratch = loader.scale_scratch
            norm = loader.load_tensor(TEXT_PREFIX + ".norm.weight")
            embed_norm = loader.load_tensor(TEXT_PREFIX + ".embed_norm.weight")
            query = scaled_query(loader.load_tensor(TEXT_PREFIX + ".final_input.query"), c.text.hidden)
            tower = None
            if vision:
                import json
                from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
                from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel
                from .vision import VisionWeights
                raw = json.loads((manifest.snapshot / "config.json").read_text())
                with torch.device("meta"):
                    module = Inkling2VisionModel(Inkling2VisionConfig.from_dict(
                        raw["vision_config"], **(dict(text_hidden_size=c.text.hidden) if c.text.loop is not None else {})))
                tower = VisionWeights.load(module, loader)
        draft = None
        if drafting:
            from .dspark_weights import DraftWeights
            shared = mxfp8_vocabulary_head and draft_head_quantization == "mxfp8"
            draft = DraftWeights.load(manifest.snapshot, c, device, shard, target_head=head, progress=progress,
                                      draft_head_quantization=None if shared else draft_head_quantization,
                                      markov_head_quantization=markov_head_quantization,
                                      online_mxfp8=dspark_online_mxfp8)
        if mxfp8_vocabulary_head:
            from hyperflare_recipes.components.vocabulary import mxfp8_draft_head

            head = mxfp8_draft_head(head)
        cross_pass_queries_t = None
        if c.text.loop is not None and count >= c.text.loop.core_end:
            core = range(c.text.loop.core_start, c.text.loop.core_end)
            cross_pass_queries_t = persistent_copy(
                torch.cat([loaded[i].message_queries for i in core], dim=0).t().contiguous()
            )
        return cls(c, shard, loaded, embedding, embed_norm, norm, query, head,
                   torch.cuda.memory_allocated(device) - before, draft, tower, cross_pass_queries_t,
                   scale_scratch)


class InklingWeightLoader(DirectWeightLoader):
    def __init__(self, manifest, device, *, shard, progress=None, vision=True, online_mxfp8=False,
                 expert_scale_compression="csf"):
        super().__init__(manifest, device, progress=progress)
        self.online_mxfp8 = online_mxfp8
        self.config = ModelConfig.load(manifest.snapshot)
        self.config.validate_shard(shard)
        self.shard, self.vision = shard, vision
        if expert_scale_compression not in (None, "csf"):
            raise ValueError("expert scale compression must be None or 'csf'")
        self.expert_scale_compression = None if self.config.text.loop is not None else expert_scale_compression
        self._scale_scratch = ()

    @property
    def scale_scratch(self):
        return self._scale_scratch

    def expert_scale_scratch(self):
        if self.expert_scale_compression is None:
            return None
        if not self._scale_scratch:
            from .experts import allocate_expert_scale_scratch

            self._scale_scratch = allocate_expert_scale_scratch(self.device, shard=self.shard)
        return self._scale_scratch

    @cached_property
    def quantization(self):
        return {name.removesuffix(".weight"): {"quant_algo": "NVFP4", "group_size": 16}
                for name in self.manifest.tensors
                if name.endswith(".weight") and name.removesuffix(".weight") + ".weight_scale_2" in self.manifest.tensors}

    def _selected_names(self):
        return {name for name in super()._selected_names()
                if self.vision or not name.startswith("model.vision_tower.")}

    def load_attention(self, index):
        """This rank's attention tensors of one layer (`attention.attention_weights`)."""
        c, s = self.config.text, self.shard
        a = f"{TEXT_PREFIX}.layers.{index}.self_attn"
        q0, q1 = s.partition(c.heads)
        k0, k1 = s.partition(c.kv_heads)
        query_rows = (q0 * c.head_dim, q1 * c.head_dim)
        key_rows = (k0 * c.head_dim, k1 * c.head_dim)
        placed = {}
        for role, name, extent in (("query", "q_proj", query_rows), ("output_gate", "gate_proj", query_rows),
                                   ("key", "k_proj", key_rows), ("value", "v_proj", key_rows),
                                   ("relative_query", "r_proj", (q0 * c.relative_width, q1 * c.relative_width)),
                                   ("sink", "sink_proj", (q0, q1))):
            placed[role] = self.load_linear(a + "." + name, rows=extent, temporary=True)
        placed["output"] = self.load_linear(a + ".o_proj", columns=query_rows, temporary=self.online_mxfp8)
        for role, name in (("query_clip_scale", "q_l2_clip.scale"),
                           ("relative_clip_scale", "rel_l2_clip.scale")):
            placed[role] = self.load_tensor(a + "." + name, extent=slice(q0, q1))
        placed["relative_projection"] = self.load_tensor(a + ".rel_logits_proj.proj")
        for kind in ("key", "value"):
            n = "k" if kind == "key" else "v"
            if c.local(index):
                placed[kind + "_convolution"] = self.load_tensor(
                    a + f".{n}_sconv.conv1d.weight", extent=slice(*key_rows))
            else:
                placed[kind + "_convolution_static"] = self.load_tensor(
                    a + f".{n}_sconv.static_weight", extent=(slice(None), slice(*key_rows)))
                placed[kind + "_convolution_dynamic"] = self.load_tensor(
                    a + f".{n}_sconv.weight_proj",
                    extent=slice(k0 * c.convolution_width, k1 * c.convolution_width), temporary=True)
        return attention_weights(placed, local=c.local(index), heads=q1 - q0, kv_heads=k1 - k0,
                                 dim=c.head_dim, width=c.convolution_width,
                                 separate_inputs=c.loop is not None and c.loop.core_start <= index < c.loop.core_end,
                                 online_mxfp8=self.online_mxfp8)

    def load_layer(self, index):
        from .experts import load_experts

        c, s = self.config.text, self.shard
        prefix = f"{TEXT_PREFIX}.layers.{index}"
        attention = self.load_attention(index)
        if c.local(index):
            norms = (self.load_tensor(prefix + ".input_layernorm.weight"),)
        else:
            norms = tuple(self.load_tensor(prefix + f".{n}_input_layernorm.weight") for n in ("q", "k", "v"))
        attention_query = None if index == 0 else scaled_query(
            self.load_tensor(prefix + ".attention_input.query"), c.hidden)
        return LayerWeights(attention, load_experts(self, index, shard=s,
                scale_compression=self.expert_scale_compression,
                scale_scratch=self.expert_scale_scratch()),
            load_exact_bfloat16(self, prefix + ".mlp.gate.weight"),
            self.load_tensor(prefix + ".mlp.gate.e_score_correction_bias"),
            self.load_tensor(prefix + ".post_attention_convolution.conv1d.weight"),
            self.load_tensor(prefix + ".post_mlp_convolution.conv1d.weight"), norms,
            self.load_tensor(prefix + ".post_attention_layernorm.weight"), attention_query,
            scaled_query(self.load_tensor(prefix + ".mlp_input.query"), c.hidden))
