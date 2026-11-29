# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tensor-parallel target execution with complete accepted-state commits.

Ranks on one host reduce FP32 partial sums. Ranks on separate hosts reduce through RoCEnante,
which carries BF16: each rank rounds its partial sum to BF16 before the reduction.

Between reductions a layer's stages are row-local: the attention-residual mixtures with their norms,
the output convolutions, the expert router and the residual additions. Every rank computes them for
every row, except in prefill chunks of at least `SHARDED_PREFILL_ROWS` rows over RoCEnante, whose
rows are sharded across ranks (`hyperflare_recipes.components.row_shards`). There each reduction is a
reduce-scatter, a rank keeps its own rows of the residual state, and shard gathers supply every rank
what attention heads and experts, which are sharded by column, read for every row: the attention
input streams, the expert input with its routes, the drafter taps and the final normalized rows.
The first layer normalizes the replicated embedding rows, so its attention needs no gather.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from hyperflare_recipes.components.causal_convolution import PreparedCausalConvolution
from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedAllReduce, PreparedChunkedAllReduce, _roce
from hyperflare_recipes.components.linear import UnquantizedProjection
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from hyperflare_recipes.components.moe import PreparedRouter, PreparedRoutedExperts, RouterScratch
from hyperflare_recipes.components.row_shards import (
    PreparedRouteGather,
    RowShardCollectives,
    RowShards,
    row_sharding_fits,
)
from ignition.preparation.examples import declaration_tensor

from .attention import LayerCache, PreparedAttention
from .experts import PREFILL_A16_MAX_TOKENS
from .residual import PreparedResidualMix
from .vocabulary import PreparedLogits, embedding_rows


@dataclass(frozen=True)
class Scratch:
    logits: torch.Tensor
    local_logits: torch.Tensor
    tokens: int

    @classmethod
    def allocate(cls, config, shard, tokens, samples, device, *, vocabulary_parallel=False):
        first, last = shard.padded_partition(config.text.vocabulary, alignment=64)
        logits = (torch.empty((samples, 0), dtype=torch.float32, device=device) if vocabulary_parallel
                  else torch.zeros((samples, config.text.valid_vocabulary), dtype=torch.float32, device=device))
        return cls(logits, torch.zeros((samples, last - first), dtype=torch.float32, device=device), tokens)

    def rows(self, tokens, samples):
        return type(self)(self.logits[:samples], self.local_logits[:samples], tokens)


# The smallest prefill capacity whose rows are sharded. A sharded layer adds three small collectives
# (two edge exchanges and the route gather) to the wire bytes of its two reductions, and a global
# layer two more row gathers; below this capacity the row-local stages they save are shorter than
# those collectives take.
SHARDED_PREFILL_ROWS = 2048


def expert_activation_mode(*, mode: str, tokens: int,
                           prefill_a16_max_tokens: int = PREFILL_A16_MAX_TOKENS) -> str:
    """Select routed-expert activation precision from graph mode and static token capacity.

    Decode and verification graphs run W4A16 (`a16`). Prefill graphs run W4A16 up to
    `prefill_a16_max_tokens` (inclusive) and calibrated W4A4 (`a4`) above that threshold.
    """
    if type(prefill_a16_max_tokens) is not int or prefill_a16_max_tokens < 0:
        raise ValueError("prefill_a16_max_tokens must be a nonnegative integer")
    if mode != "prefill":
        return "a16"
    return "a16" if tokens <= prefill_a16_max_tokens else "a4"


def reduction_dtype(runtime):
    """Element type of cross-rank hidden reductions: BF16 over RoCEnante, FP32 on one host."""
    return torch.bfloat16 if runtime is not None and _roce(runtime) else torch.float32


@dataclass(frozen=True)
class ResidualState:
    blocks: tuple[torch.Tensor, ...]
    partial: torch.Tensor


class PreparedLayer(torch.nn.Module):
    """One decoder layer. With `rows`, its row-local stages run on this rank's row shard of the chunk."""

    def __init__(self, layer, weights, text, pool, metadata, reduction, reduction_dtype, *, mode, tokens,
                 session, workspace, name, examples=None, cache_layer=None, rows=None, route_gather=None,
                 prefill_a16_max_tokens=PREFILL_A16_MAX_TOKENS):
        super().__init__()
        self.layer, self.weights, self.text, self.mode = layer, weights, text, mode
        self.reduction, self.reduction_dtype = reduction, reduction_dtype
        self.rows, self.route_gather = rows, route_gather
        self.prefill_a16_max_tokens = prefill_a16_max_tokens
        # Rows of the row-local stages: the whole chunk, or this rank's shard of it.
        local = tokens if rows is None else rows.shards.rows
        cache_layer = layer if cache_layer is None else cache_layer
        self.attention = PreparedAttention(layer, weights.attention, text, LayerCache.of(pool, cache_layer), metadata,
            mode=mode, tokens=tokens, session=session, workspace=workspace, name=name + ".attention", examples=examples,
            # Prefill writes the attention partial sum in the reduction's element type. At prefill row counts the
            # BF16 projection equals the FP32 projection rounded once; decode and verification keep FP32.
            partial_dtype=reduction_dtype if mode == "prefill" else torch.float32,
            tuning_page_count=((int(pool.memory_capacity[0].item()) - 1) * pool.ring_row_pages + pool.geometry.ring // 128
                               if text.local(layer) else int(pool.memory_capacity[1].item())))
        device = weights.router.device
        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "inkling.mlp." + role, shape, dtype, device)
        source = example("source", (tokens, text.hidden))
        local_source = example("source", (local, text.hidden))
        logits = example("router_logits", (local, text.experts), torch.float32)
        self.router_dtype = weights.router.dtype
        # BF16 operands with the sum carried in FP32: each product of two BF16 values is exact in FP32.
        self.router_projection = UnquantizedProjection(example("router_source", local_source.shape, self.router_dtype),
            weights.router, logits, session=session, name=name + ".router",
            accumulation="fp32").functional(session=session)
        routes = RouterScratch.allocate(tokens, device, experts=text.experts, top_k=text.experts_per_token)
        self.router = PreparedRouter(logits, routes.rows(local), session=session, name=name + ".routing",
            score_func="sigmoid", renormalize=True, routed_scaling_factor=text.route_scale,
            correction_bias=weights.correction, num_valid_tokens=metadata.live_counts[:1]).functional(session=session)
        self.experts = self._build_experts(source, weights, routes, tokens=tokens, mode=mode,
            session=session, workspace=workspace, name=name, example=example)
        self.attention_convolution = PreparedCausalConvolution(weights.attention_convolution,
            pool.history(cache_layer, "attention_convolution"))
        self.mlp_convolution = PreparedCausalConvolution(weights.mlp_convolution, pool.history(cache_layer, "mlp_convolution"))
        blocks = (layer + text.residual_block - 1) // text.residual_block
        self.input_mix = (None if weights.attention_query is None else PreparedResidualMix(local_source,
            weights.attention_query, weights.input_norms, sources=blocks + 1, eps=text.eps,
            session=session, name=name + ".attention_input", examples=examples))
        self.input_norms = (() if self.input_mix is not None else tuple(PreparedTorchRMSNorm(source, norm,
            example(f"input_norm{index}", source.shape), eps=text.eps, session=session, name=f"{name}.input_norm{index}").functional(session=session)
            for index, norm in enumerate(weights.input_norms)))
        self.mlp_mix = PreparedResidualMix(local_source, weights.mlp_query, (weights.mlp_norm,),
            sources=blocks + (2 if layer % text.residual_block == 0 else 1), eps=text.eps,
            session=session, name=name + ".mlp_input", addend=layer % text.residual_block != 0, examples=examples)

    def _build_experts(self, source, weights, routes, *, tokens, mode, session, workspace, name, example):
        plan = getattr(weights.experts, "plan", None)
        plan_mode = None if plan is None else getattr(plan.activation.mode, "value", plan.activation.mode)
        if plan_mode == "a16":
            a4_prefill = (
                bool(plan.activation.a4_prefill)
                and mode == "prefill"
                and tokens > self.prefill_a16_max_tokens
            )
            activation_mode = None
        else:
            a4_prefill = False
            activation_mode = (
                None if plan_mode == "a8" else
                expert_activation_mode(
                    mode=mode, tokens=tokens, prefill_a16_max_tokens=self.prefill_a16_max_tokens,
                )
            )
        return PreparedRoutedExperts(source, weights.experts, routes.ids, routes.weights,
            example("partial", source.shape), session=session, name=name + ".experts", workspace=workspace,
            a4_prefill=a4_prefill, activation_mode=activation_mode).functional(session=session)

    def forward(self, state, metadata, shard=None, replicated=None):
        if self.rows is not None:
            return self._forward_rows(state, metadata, shard, replicated)
        w, t, m = self.weights, self.text, metadata
        streams = (tuple(norm(state.partial) for norm in self.input_norms) if self.input_mix is None
                   else self.input_mix((*state.blocks, state.partial)))
        _, attention_partial, attention_values = self.attention.attend(streams, m)
        attention_raw = self.reduction(attention_partial.to(self.reduction_dtype)).to(torch.bfloat16)
        attention, attention_previous = self.attention_convolution(attention_raw, m)
        if self.layer % t.residual_block == 0:
            mlp_input = self.mlp_mix((*state.blocks, state.partial, attention))[0]
        else:
            mlp_input = self.mlp_mix((*state.blocks, state.partial), addend=attention)[0]
        router_input = mlp_input if mlp_input.dtype == self.router_dtype else mlp_input.to(self.router_dtype)
        routes = self.router(self.router_projection(router_input), num_valid_tokens=m.live_counts[:1])
        expert_partial = self.experts(mlp_input, routes.ids, routes.weights)
        mlp_raw = self.reduction(expert_partial.to(self.reduction_dtype)).to(torch.bfloat16)
        mlp, mlp_previous = self.mlp_convolution(mlp_raw, m)
        if self.mode != "verify":
            self.attention_convolution.commit(attention_previous, attention_raw, m)
            self.mlp_convolution.commit(mlp_previous, mlp_raw, m)
        records = (attention_values, attention_previous, attention_raw, mlp_previous, mlp_raw)
        if self.layer % t.residual_block == 0:
            state = ResidualState((*state.blocks, state.partial), (attention.float() + mlp.float()).to(torch.bfloat16))
        else:
            state = ResidualState(state.blocks, (state.partial.float() + attention.float() + mlp.float()).to(torch.bfloat16))
        return state, records

    def _forward_rows(self, state, m, shard, replicated):
        """The prefill layer over this rank's rows of the residual state.

        `shard` is this rank's view of the metadata `m`. `replicated` holds every row of the state's
        partial before any mixture exists, where the layer normalizes the rows themselves.
        """
        t, rows = self.text, self.rows
        halo = rows.shards.halo
        if self.input_mix is None:
            streams = tuple(norm(replicated) for norm in self.input_norms)
        else:
            streams = tuple(rows.gather(stream) for stream in self.input_mix((*state.blocks, state.partial)))
        _, attention_partial, _ = self.attention.attend(streams, m)
        attention_raw, attention_tail = rows.reduce(attention_partial.to(self.reduction_dtype), shard)
        attention, attention_previous = self.attention_convolution(attention_raw, shard.convolution)
        attention = attention[halo:]
        if self.layer % t.residual_block == 0:
            mlp_input = self.mlp_mix((*state.blocks, state.partial, attention))[0]
        else:
            mlp_input = self.mlp_mix((*state.blocks, state.partial), addend=attention)[0]
        router_input = mlp_input if mlp_input.dtype == self.router_dtype else mlp_input.to(self.router_dtype)
        routes = self.router(self.router_projection(router_input), num_valid_tokens=shard.live_count)
        ids, weights = self.route_gather(routes.ids, routes.weights)
        expert_partial = self.experts(rows.gather(mlp_input), ids, weights)
        mlp_raw, mlp_tail = rows.reduce(expert_partial.to(self.reduction_dtype), shard)
        mlp, mlp_previous = self.mlp_convolution(mlp_raw, shard.convolution)
        mlp = mlp[halo:]
        # Each request's last raw rows reach every rank through the edge exchange, so history stays replicated.
        self.attention_convolution.commit(attention_previous, attention_tail, shard.tail)
        self.mlp_convolution.commit(mlp_previous, mlp_tail, shard.tail)
        if self.layer % t.residual_block == 0:
            return ResidualState((*state.blocks, state.partial), (attention.float() + mlp.float()).to(torch.bfloat16)), ()
        return ResidualState(state.blocks, (state.partial.float() + attention.float() + mlp.float()).to(torch.bfloat16)), ()

    def commit(self, records, counts, metadata):
        values, attention_previous, attention_raw, mlp_previous, mlp_raw = records
        self.attention.commit(values, counts, metadata)
        self.attention_convolution.commit(attention_previous, attention_raw, metadata, counts=counts)
        self.mlp_convolution.commit(mlp_previous, mlp_raw, metadata, counts=counts)


class PreparedStack:
    """The decoder layers and the final mixture: normalized embedding rows to final normalized rows and drafter taps.

    With `rows`, the residual state holds this rank's row shard of the chunk; the taps and the final
    rows are gathered, so callers receive every row either way. When `need_output` is False and no
    drafter taps are requested, the final residual mixture and its row gather are omitted.
    """

    def __init__(self, weights, pool, metadata, reduction, reduction_dtype, *, mode, tokens, session, workspace,
                 name, examples=None, rows=None, route_gather=None, need_output=True,
                 gather_taps=True, gather_output=True,
                 prefill_a16_max_tokens=PREFILL_A16_MAX_TOKENS):
        text = weights.config.text
        self.mode, self.rows = mode, rows
        self.taps = weights.config.draft.taps if weights.draft is not None else ()
        self.need_output = bool(need_output) or bool(self.taps)
        self.gather_taps = bool(gather_taps)
        self.gather_output = bool(gather_output)
        self.layers = [PreparedLayer(index, layer, text, pool, metadata, reduction, reduction_dtype, mode=mode,
            tokens=tokens, session=session, workspace=workspace, name=f"{name}.layer{index}", examples=examples,
            rows=rows, route_gather=route_gather, prefill_a16_max_tokens=prefill_a16_max_tokens)
            for index, layer in enumerate(weights.layers)]
        self.output_mix = None
        if self.need_output:
            source = declaration_tensor(examples, "inkling.decoder.embedded",
                (tokens if rows is None else rows.shards.rows, text.hidden), torch.bfloat16, weights.final_norm.device)
            self.output_mix = PreparedResidualMix(source, weights.output_query, (weights.final_norm,),
                sources=(len(weights.layers) + text.residual_block - 1) // text.residual_block + 1,
                eps=text.eps, session=session, name=name + ".output_mix", examples=examples)

    def __call__(self, hidden, metadata):
        rows, shard = self.rows, None
        state, records, taps = ResidualState((), hidden), [], []
        if rows is not None:
            shard = rows.shards.metadata(metadata)
            state = ResidualState((), hidden.index_select(0, rows.shards.own_rows))
        for index, layer in enumerate(self.layers):
            if index in self.taps:
                taps.append(state.partial if (rows is None or not self.gather_taps) else rows.gather(state.partial))
            if rows is None:
                state, record = layer(state, metadata)
            else:
                state, record = layer(state, metadata, shard, hidden if index == 0 else None)
            if self.mode == "verify":
                records.append(record)
            del record
        if not self.need_output:
            return None, taps, records
        normalized = self.output_mix((*state.blocks, state.partial))[0]
        if rows is not None and self.gather_output:
            normalized = rows.gather(normalized)
        if self.taps:
            if rows is not None and not self.gather_taps and self.gather_output:
                taps.append(normalized.index_select(0, rows.shards.own_rows))
            else:
                taps.append(normalized)
        return normalized, taps, records


class PreparedDecoder:
    def __init__(self, weights, tables, scratch, metadata, pool, *, mode, session, name, workspace,
                 runtime, vocabulary_runtime, coordinator, examples=None, vision_state=None,
                 vocabulary_parallel=False, sharded_prefill_rows=SHARDED_PREFILL_ROWS, sample=True,
                 prefill_a16_max_tokens=PREFILL_A16_MAX_TOKENS, **kwargs):
        del tables, kwargs
        if not sample and mode != "prefill":
            raise ValueError("non-sampling decoders require prefill")
        self.weights, self.pool, self.mode, self.scratch = weights, pool, mode, scratch
        self.vision_state, self.vocabulary_parallel = vision_state, vocabulary_parallel
        self.sample = bool(sample)
        text, tokens, samples = weights.config.text, scratch.tokens, scratch.local_logits.shape[0]
        device = weights.embedding.device
        examples = {} if examples is None else examples
        def example(role, shape, dtype=torch.bfloat16):
            return declaration_tensor(examples, "inkling.decoder." + role, shape, dtype, device)
        # Traced forwards read this attribute, never the runtime, which compile workers see as a placeholder.
        self.reduction_dtype = reduction_dtype(runtime)
        partial = example("partial", (tokens, text.hidden), self.reduction_dtype)
        self.reduce = PreparedChunkedAllReduce(partial, example("reduced", partial.shape, self.reduction_dtype),
            runtime=runtime, coordinator=coordinator, session=session, name=name + ".reduction").functional(session=session)
        rows = route_gather = row_reduce = None
        halo = text.convolution_width - 1
        if (mode == "prefill" and sharded_prefill_rows is not None
                and row_sharding_fits(runtime, partial, halo=halo, minimum_rows=sharded_prefill_rows)):
            shards = RowShards.of(weights.rank, weights.world, tokens, device, halo=halo)
            collectives = dict(runtime=runtime, session=session, coordinator=coordinator, examples=examples)
            rows = RowShardCollectives(shards, text.hidden, requests=metadata.lengths.numel(),
                                       name=name + ".rows", **collectives)
            route_gather = PreparedRouteGather(shards, text.experts_per_token, name=name + ".route_gather", **collectives)
            if self.sample or weights.draft is not None:
                row_reduce = PreparedAllReduce(
                    example("row_reduce_in", (samples, text.hidden), self.reduction_dtype),
                    example("row_reduce_out", (samples, text.hidden), self.reduction_dtype),
                    runtime=runtime, coordinator=coordinator, session=session,
                    name=name + ".row_reduce",
                ).functional(session=session)
        self.row_shards, self.row_reduce = rows, row_reduce
        self.stack = PreparedStack(weights, pool, metadata, self.reduce, self.reduction_dtype, mode=mode, tokens=tokens,
            session=session, workspace=workspace, name=name, examples=examples, rows=rows, route_gather=route_gather,
            need_output=self.sample, gather_taps=rows is None, gather_output=rows is None,
            prefill_a16_max_tokens=prefill_a16_max_tokens)
        self.layers = self.stack.layers
        if self.sample:
            self.logits = PreparedLogits(weights.head, text, weights.rank, tokens=samples,
                                         session=session, name=name + ".logits", examples=examples, workspace=workspace)
            if self.vocabulary_parallel:
                self.gather = self.head = None
            else:
                # The embedding and unembedding shards hold the same vocabulary rows; the unembedding may be packed.
                columns = weights.embedding.shape[0]
                local = example("local_logits", (samples, columns), torch.float32)
                gathered = example("gathered_logits", (samples, columns * weights.world), torch.float32)
                self.gather = PreparedAllGather(local.view(torch.bfloat16), gathered.view(torch.bfloat16),
                    runtime=vocabulary_runtime, coordinator=coordinator, session=session,
                    name=name + ".logit_gather").functional(session=session)
                self.head = SimpleNamespace(gather=SimpleNamespace(runtime=vocabulary_runtime))
        else:
            self.logits = self.gather = self.head = None
        self.first_token = torch.full((1,), weights.rank * weights.embedding.shape[0], dtype=torch.int64, device=device)
        aux_rows = tokens if rows is None else rows.shards.rows
        self.auxiliary = (example("auxiliary", (aux_rows, len(weights.config.draft.taps), text.hidden))
                          if weights.draft is not None else None)
        self.local_logits = scratch.local_logits
        embedded = example("embedded", (tokens, text.hidden))
        self.embedding_norm = PreparedTorchRMSNorm(embedded, weights.embedding_norm, example("normalized_embedding", embedded.shape),
            eps=text.eps, session=session, name=name + ".embedding_norm").functional(session=session)

    def release_outputs(self):
        self.scratch = self.local_logits = self.auxiliary = None

    def __call__(self, metadata):
        w, t, m = self.weights, self.weights.config.text, metadata
        embedded = embedding_rows(w.embedding, m.token_ids, self.first_token)
        hidden = self.reduce(embedded.to(self.reduction_dtype)).to(torch.bfloat16)
        hidden = self.embedding_norm(hidden)
        if self.vision_state is not None and self.mode == "prefill":
            self.vision_state.inject(m, hidden)
        hidden = torch.where((m.positions >= 0)[:, None], hidden, 0)
        normalized, taps, records = self.stack(hidden, m)
        auxiliary = torch.stack(taps, dim=1) if taps else None
        if not self.sample:
            return None, None, auxiliary, tuple(records)
        if self.row_shards is not None:
            local_idx = m.sample_indices.long() - self.row_shards.shards.offset
            owned = (local_idx >= 0) & (local_idx < self.row_shards.shards.rows)
            picked = normalized.index_select(0, local_idx.clamp(0, self.row_shards.shards.rows - 1))
            sampled_hidden = self.row_reduce(
                torch.where(owned[:, None], picked, 0).to(self.reduction_dtype)
            ).to(torch.bfloat16)
        else:
            sampled_hidden = normalized[m.sample_indices]
        local = self.logits(sampled_hidden)
        logits = local if self.vocabulary_parallel else self.gather(local.view(torch.bfloat16)).view(torch.float32)[:, :t.valid_vocabulary].contiguous()
        return sampled_hidden, logits, auxiliary, tuple(records)

    def commit(self, counts, records, metadata):
        for layer, record in zip(self.layers, records, strict=True):
            layer.commit(record, counts, metadata)
