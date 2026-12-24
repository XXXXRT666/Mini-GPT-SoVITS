# SPDX-License-Identifier: Apache-2.0
"""Text-to-semantic runner: prompt embeddings for prefill, then the GPT-SoVITS sampler and stop rule at every step.

Each request's sampling state lives on the device in its request row (the semantic ids it has seen, its generated count, its knobs), written at prefill and advanced after each draw.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

from mini_gpt_sovits.platform import current_platform
from mini_gpt_sovits.t2s.decode_kernels import (
    DECODE_BURST_STEPS,
    MAX_GDC_ROWS,
    MAX_GEMV_ROWS,
    SPLITK_DOWN_SPLITS,
    SPLITK_OUT_SPLITS,
    advance_burst_decode,
    batched_decode_projection,
    decode_attention,
    decode_projection,
    embed_decode_fused,
    has_triton_gdc,
    normalized_projection,
    prepare_burst_decode,
    splitk_residual_norm,
    supports_fused_attention,
    supports_pdl,
    warm_burst_decode_kernels,
    write_burst_slots,
    write_prefix_attention,
)
from mini_gpt_sovits.t2s.decode_layers import MAX_DECODE_LAYER_ROWS, DecodeLayers, supports_decode_layers
from mini_gpt_sovits.t2s.kv_pool import KVPool
from mini_gpt_sovits.t2s.model import GPTSoVITSTextToSemanticModel
from mini_gpt_sovits.t2s.murmur_hash import multinomial_with_seed
from mini_gpt_sovits.t2s.row_graphs import RowGraphs
from mini_gpt_sovits.t2s.top_k import SEMANTIC_VOCAB_SIZE, draw_top_k
from mini_gpt_sovits.utils.cuda_kernels import supports_dependent_kernels


# note (XXXXRT666): temperatures are floored at this so a zero temperature still divides
MIN_TEMPERATURE = 1e-5
REPETITION_PENALTY_ROW = 0
TOP_P_ROW = 1
TEMPERATURE_ROW = 2
SAMPLING_KNOB_ROWS = 3
# note (XXXXRT666): dynamic shapes still specialize a batch of one, so warming 1 and 2 covers every batch size
SAMPLER_WARMUP_REQUEST_COUNTS = (1, 2)
SAMPLER_WARMUP_TOP_K = 15
# note (XXXXRT666): a compiled int argument of 1 specializes and recompiles, so the top-k pass keeps at least two values; each row still cuts at its own top_k
MIN_TOP_K_WIDTH = 2
# note (XXXXRT666): each captured sampler graph is warmed this many times on its capture stream first, which compiles the sampler for its batch size
SAMPLER_GRAPH_WARMUP_RUNS = 2
# note (XXXXRT666): Independent WAV refills usually bring six rows, and document refills often exceed eight.
PREFILL_ROW_CAPACITIES = (1, 2, 4, 6, 8, 12)
# note (XXXXRT666): typical split prompts fit 320 tokens. An eight-row prefill on H200 took 4.82 ms at 320 versus 5.48 ms at 384.
PREFILL_TOKEN_CAPACITIES = (320, 384)


@dataclass(kw_only=True)
class TextToSemanticState:
    """One sentence of a speech request, with its own sampling history and stop condition.

    phone_ids [phones] are the prompt text's phones then the target text's. bert_features [bert_feature_size, phones] retain BERT's dtype. prompt_semantic_ids [codes] are the reference clip's semantic ids. The engine fills semantic_ids [codes] and finish_reason.
    """

    phone_ids: torch.Tensor
    bert_features: torch.Tensor
    prompt_semantic_ids: torch.Tensor
    top_k: int
    top_p: float
    temperature: float
    repetition_penalty: float
    seed: int | None
    semantic_ids: torch.Tensor | None = None
    finish_reason: str | None = None

    @property
    def sampling_knobs(self) -> tuple[float, float, float]:
        """The columns of the runner's sampling_knobs."""
        return self.repetition_penalty, self.top_p, max(self.temperature, MIN_TEMPERATURE)


def semantic_probabilities(
    logits: torch.Tensor,
    seen_semantic_ids: torch.Tensor,
    sampling_knobs: torch.Tensor,
    top_ks: torch.Tensor,
    *,
    max_top_k: int,
    applies_top_p: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The draw distribution [requests, vocab] and the argmax [requests] of the penalized logits, which stops a request on EOS.

    In order: repetition penalty over every seen semantic id, top-p on the penalized logits, temperature, top-k with ties kept, softmax. EOS stays drawable from the first step.
    """
    repetition_penalties = sampling_knobs[REPETITION_PENALTY_ROW, :, None]
    penalized = torch.where(logits < 0, logits * repetition_penalties, logits / repetition_penalties)
    logits = torch.where(seen_semantic_ids, penalized, logits)
    penalized_argmax = logits.argmax(dim=-1)
    if applies_top_p:
        top_ps = sampling_knobs[TOP_P_ROW, :, None]
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probabilities = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        sorted_removed = (cumulative_probabilities > top_ps) & (top_ps < 1.0)
        sorted_removed[:, 0] = False
        removed = sorted_removed.scatter(1, sorted_indices, sorted_removed)
        logits = logits.masked_fill(removed, float("-inf"))
    else:
        pass
    logits = logits / sampling_knobs[TEMPERATURE_ROW, :, None]
    top_values = logits.topk(min(max_top_k, logits.shape[1]), dim=-1).values
    pivots = top_values.gather(1, (top_ks.clamp(max=top_values.shape[1]) - 1)[:, None])
    logits = logits.masked_fill(logits < pivots, float("-inf"))
    return logits.softmax(dim=-1), penalized_argmax


def pool_row_semantic_probabilities(
    logits: torch.Tensor,
    pool_rows: torch.Tensor,
    seen_semantic_ids: torch.Tensor,
    sampling_knobs: torch.Tensor,
    top_ks: torch.Tensor,
    *,
    max_top_k: int,
    applies_top_p: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """semantic_probabilities of the requests in pool_rows, reading their rows of the per-pool-row sampling state."""
    return semantic_probabilities(
        logits,
        seen_semantic_ids[pool_rows],
        sampling_knobs[:, pool_rows],
        top_ks[pool_rows],
        max_top_k=max_top_k,
        applies_top_p=applies_top_p,
    )


def sorted_semantic_probabilities(
    logits: torch.Tensor,
    seen_semantic_ids: torch.Tensor,
    sampling_knobs: torch.Tensor,
    top_ks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """semantic_probabilities with no per-batch choice, so one captured graph serves every request mix.

    The top-p sort is always taken (a top_p of 1 keeps every id) and gives each row's top-k pivot too: the top_k-th largest penalized logit, compared before temperature, which keeps the same ids except where dividing by a temperature other than 1 rounds a smaller logit onto the pivot.
    """
    repetition_penalties = sampling_knobs[REPETITION_PENALTY_ROW, :, None]
    penalized = torch.where(logits < 0, logits * repetition_penalties, logits / repetition_penalties)
    logits = torch.where(seen_semantic_ids, penalized, logits)
    penalized_argmax = logits.argmax(dim=-1)
    top_ps = sampling_knobs[TOP_P_ROW, :, None]
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probabilities = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    sorted_removed = (cumulative_probabilities > top_ps) & (top_ps < 1.0)
    sorted_removed[:, 0] = False
    removed = sorted_removed.scatter(1, sorted_indices, sorted_removed)
    pivots = sorted_logits.gather(1, (top_ks.clamp(max=logits.shape[1]) - 1)[:, None])
    logits = logits.masked_fill(removed | (logits < pivots), float("-inf"))
    logits = logits / sampling_knobs[TEMPERATURE_ROW, :, None]
    return logits.softmax(dim=-1), penalized_argmax


def pool_row_sorted_semantic_probabilities(
    logits: torch.Tensor,
    pool_rows: torch.Tensor,
    seen_semantic_ids: torch.Tensor,
    sampling_knobs: torch.Tensor,
    top_ks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """sorted_semantic_probabilities of the requests in pool_rows, reading their rows of the per-pool-row sampling state."""
    return sorted_semantic_probabilities(
        logits,
        seen_semantic_ids[pool_rows],
        sampling_knobs[:, pool_rows],
        top_ks[pool_rows],
    )


def prefill_rows(
    model: GPTSoVITSTextToSemanticModel,
    kv_pool: KVPool,
    hidden: torch.Tensor,
    slots: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    phones: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """Run independent prefixes, keeping just the logits that start each semantic continuation."""
    attended = torch.zeros_like(hidden)
    for index, layer in enumerate(model.layers):
        write_prefix_attention(
            layer.qkv_projection(hidden),
            kv_pool.get_key_buffer(index),
            kv_pool.get_value_buffer(index),
            slots,
            starts,
            lengths,
            phones,
            attended,
            capacity,
        )
        hidden = layer.close_block(hidden, attended)
    return model.compute_logits(hidden[starts + (lengths - 1).clamp_min(0)])


class PrefillGraph:
    """Replay full prefix attention while writing only each sentence's actual tokens to its own KV slots."""

    @torch.no_grad()
    def __init__(
        self,
        model: GPTSoVITSTextToSemanticModel,
        kv_pool: KVPool,
        rows: int,
        token_capacity: int,
        stream: torch.cuda.Stream,
        pool: torch.cuda._POOL_HANDLE,
    ) -> None:
        config = model.config
        device = model.position_table.device
        self.embeddings = model.position_table.new_zeros(rows, token_capacity, config.hidden_size)
        self.locations = torch.zeros(rows, token_capacity, dtype=torch.int64, device=device)
        self.counts = torch.zeros(2, rows, dtype=torch.int32, device=device)
        self.starts = torch.arange(rows, dtype=torch.int32, device=device) * token_capacity

        def prefill() -> torch.Tensor:
            lengths, phones = self.counts.unbind()
            return prefill_rows(
                model,
                kv_pool,
                self.embeddings.flatten(0, 1),
                self.locations,
                self.starts,
                lengths,
                phones,
                token_capacity,
            )

        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            prefill()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream, pool=pool, capture_error_mode="thread_local"):
            self.logits = prefill()

    def replay(
        self,
        embeddings: list[torch.Tensor],
        phone_counts: list[int],
        sequence_lengths: list[int],
        kv_locations: torch.Tensor,
    ) -> torch.Tensor:
        unused = self.embeddings.shape[0] - len(embeddings)
        # note (XXXXRT666): zero lengths keep unused rows from writing stale locations left by the previous replay.
        counts = torch.tensor(
            [sequence_lengths + [0] * unused, phone_counts + [0] * unused],
            dtype=torch.int32,
            device="cpu",
        )
        self.counts.copy_(counts, non_blocking=True)
        for row, (hidden, slots) in enumerate(zip(embeddings, kv_locations.split(sequence_lengths), strict=True)):
            self.embeddings[row, : hidden.shape[0]].copy_(hidden)
            self.locations[row, : slots.numel()].copy_(slots)
        self.graph.replay()
        return self.logits[: len(embeddings)].clone()


@dataclass(kw_only=True)
class PrefillRow:
    """A sentence entering the decoder: its request row, its sampling state, its token budget and the KV slots of its prompt."""

    pool_row: int
    state: TextToSemanticState
    max_new_tokens: int
    slots: np.ndarray


def host_values_on_device(
    values: list[list[int]] | list[list[float]] | np.ndarray,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Host values copied to the device on the current stream without waiting for the copy."""
    tensor = torch.tensor(values, dtype=dtype, device="cpu")
    if device.type == "cuda":
        return tensor.pin_memory().to(device, non_blocking=True)
    else:
        return tensor.to(device)


def sampler_graph_batch_sizes(max_rows: int) -> tuple[int, ...]:
    """Powers of two below max_rows, then max_rows: a batch pads to the next size, at most doubling its rows."""
    batch_sizes = []
    batch_size = 1
    while batch_size < max_rows:
        batch_sizes.append(batch_size)
        batch_size *= 2
    return (*batch_sizes, max_rows)


def residual_layer_norm(residual: torch.Tensor, update: torch.Tensor, norm: torch.nn.LayerNorm) -> torch.Tensor:
    return norm(residual + update)


class TextToSemanticRunner:
    """Prefill composes phone and semantic embeddings; every step draws with the GPT-SoVITS sampler on the device.

    With CUDA graphs on an NVIDIA GPU with Triton, prefill replays captured row and token buckets and decode replays one captured step per padded batch size, several steps per host round.
    """

    def __init__(
        self,
        model: GPTSoVITSTextToSemanticModel,
        kv_pool: KVPool,
        *,
        cuda_graphs: bool,
        torch_compile: bool,
    ) -> None:
        self.model = model
        self.kv_pool = kv_pool
        config = model.config
        self.eos_token_id = config.eos_token_id
        device = model.position_table.device
        self.device = device
        is_cuda = device.type == "cuda" and current_platform.is_cuda()
        cuda_graphs = cuda_graphs and is_cuda
        # note (XXXXRT666): Inductor emits Triton kernels on CUDA, so a Windows install without triton-windows runs eager.
        torch_compile = torch_compile and is_cuda and current_platform.has_triton()
        if cuda_graphs and current_platform.has_triton() and model.position_table.dtype == torch.float16:
            # note (XXXXRT666): the fused prefill and decode graphs need this norm. Compiled, graph warmup compiles both post-norm sites with the same FP16 residual rounding as eager.
            model.decode_norm = (
                torch.compile(
                    residual_layer_norm,
                    dynamic=True,
                    fullgraph=True,
                    options={"emulate_precision_casts": True},
                )
                if torch_compile
                else residual_layer_norm
            )
        else:
            pass
        # note (XXXXRT666): one row past the request rows is scratch; padded rows of a captured sampler batch read and advance it
        self.scratch_pool_row = kv_pool.req_to_token.shape[0]
        model.allocate_request_state(self.scratch_pool_row)
        pool_row_count = self.scratch_pool_row + 1
        self.seen_semantic_ids = torch.zeros((pool_row_count, config.vocab_size), dtype=torch.bool, device=device)
        self.seeded_rows = torch.zeros(pool_row_count, dtype=torch.bool, device=device)
        self.generated_counts = torch.zeros(pool_row_count, dtype=torch.int64, device=device)
        self.max_new_tokens = torch.zeros(pool_row_count, dtype=torch.int64, device=device)
        self.row_finished = torch.zeros(pool_row_count, dtype=torch.uint8, device=device)
        # note (XXXXRT666): the semantic id each row feeds into its next step: the prefill draw, then each round's last draw
        self.last_tokens = torch.zeros(pool_row_count, dtype=torch.int64, device=device)
        # note (XXXXRT666): initialized with a random offset so unseeded in-kernel draws stay stochastic across restarts.
        self.unseeded_rng_counter = torch.randint(1, 1 << 31, (1,), dtype=torch.int64, device=device)
        self.use_pdl = supports_pdl(device)
        self.sampling_knobs = torch.ones((SAMPLING_KNOB_ROWS, pool_row_count), dtype=torch.float32, device=device)
        self.top_ks = torch.ones(pool_row_count, dtype=torch.int64, device=device)
        self.seeds = torch.zeros(pool_row_count, dtype=torch.int64, device=device)
        self.row_increments = torch.ones(pool_row_count, dtype=torch.int64, device=device)
        self.seen_marker = torch.ones((), dtype=torch.bool, device=device)
        self.sampler_graph_batch_sizes = sampler_graph_batch_sizes(self.scratch_pool_row) if cuda_graphs else ()
        self.sampler_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.top_k_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        # note (XXXXRT666): without the top-k kernel, rows burst through these with the sorted sampler.
        self.general_decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.prefill_graphs: dict[tuple[int, int], PrefillGraph] = {}
        self.fused_prefill = (
            model.decode_norm is not None
            and kv_pool.dtype == torch.float16
            and supports_fused_attention(config, device)
        )
        uses_row_graphs = (
            self.fused_prefill
            and bool(self.sampler_graph_batch_sizes)
            and config.vocab_size == SEMANTIC_VOCAB_SIZE
            and supports_decode_layers(model)
            and supports_dependent_kernels(device)
        )
        self.decode_layers = DecodeLayers(model) if uses_row_graphs else None
        # note (XXXXRT666): whole prefills and bursts, in place of the graphs of single prefills and steps
        self.row_graphs: RowGraphs | None = None
        if self.fused_prefill and not uses_row_graphs:
            capture_stream = torch.cuda.Stream(device=device)
            pool = torch.cuda.graph_pool_handle()
            self.prefill_graphs = {
                (rows, tokens): PrefillGraph(model, kv_pool, rows, tokens, capture_stream, pool)
                for rows in reversed(PREFILL_ROW_CAPACITIES)
                for tokens in reversed(PREFILL_TOKEN_CAPACITIES)
            }
        else:
            pass
        if self.sampler_graph_batch_sizes:
            self.draw_distribution = pool_row_semantic_probabilities
            self.sorted_draw_distribution = (
                torch.compile(pool_row_sorted_semantic_probabilities, dynamic=True)
                if torch_compile
                else pool_row_sorted_semantic_probabilities
            )
            self.capture_sampler_graphs(config.vocab_size, device)
            if uses_row_graphs:
                self.row_graphs = RowGraphs(
                    self,
                    row_capacities=PREFILL_ROW_CAPACITIES,
                    token_capacities=PREFILL_TOKEN_CAPACITIES,
                )
            else:
                pass
        else:
            # note (XXXXRT666): the eager distribution is about 25 small launches a step, which leaves the GPU waiting on the host
            self.draw_distribution = (
                torch.compile(pool_row_semantic_probabilities, dynamic=True)
                if torch_compile
                else pool_row_semantic_probabilities
            )
            if torch_compile:
                self.warm_sampler(config.vocab_size, device)
            else:
                pass

    def decodes_layers(self, rows: int) -> bool:
        return self.decode_layers is not None and rows <= MAX_DECODE_LAYER_ROWS

    def prefill_logits(
        self,
        embeddings: torch.Tensor,
        slots: torch.Tensor,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        phones: torch.Tensor,
        capacity: int,
    ) -> torch.Tensor:
        return prefill_rows(self.model, self.kv_pool, embeddings, slots, starts, lengths, phones, capacity)

    @property
    def largest_graph_batch(self) -> int:
        return self.sampler_graph_batch_sizes[-1] if self.decode_graphs or self.general_decode_graphs else 0

    def capture_sampler_graphs(self, vocab_size: int, device: torch.device) -> None:
        """Capture each draw over static logits and pool-row buffers, largest first, sharing one memory pool."""
        largest = self.sampler_graph_batch_sizes[-1]
        self.graph_logits = torch.zeros((largest, vocab_size), dtype=torch.float32, device=device)
        # note (XXXXRT666): rows are pool rows, tokens, lengths and KV slots; the sampler also reads row zero when replayed outside the decode graph.
        self.decode_inputs = torch.zeros((4, largest), dtype=torch.int64, device=device)
        self.graph_pool_rows = self.decode_inputs[0]
        self.graph_pool_rows.fill_(self.scratch_pool_row)
        self.graph_next_token_ids = torch.zeros(largest, dtype=torch.int64, device=device)
        self.burst_tokens = torch.empty(largest * DECODE_BURST_STEPS, dtype=torch.int64, device=device)
        self.burst_last_tokens = torch.zeros(largest, dtype=torch.int64, device=device)
        memory_pool = torch.cuda.graph_pool_handle()
        capture_stream = torch.cuda.Stream(device=device)
        # note (XXXXRT666): the top-k kernel applies every top_k and top_p, so the sorted sampler is captured only where the kernel is not
        if current_platform.has_triton() and vocab_size == SEMANTIC_VOCAB_SIZE:
            draws = [(self.top_k_graphs, self.draw_top_k_rows)]
            decode = self.decode_graphs, self.decode_top_k_rows
        else:
            draws = [(self.sampler_graphs, self.draw_graph_rows)]
            decode = self.general_decode_graphs, self.decode_general_rows
        if self.prefill_graphs:
            draws.append(decode)
        else:
            pass
        with torch.no_grad():
            for batch_size, (graphs, draw) in product(reversed(self.sampler_graph_batch_sizes), draws):
                capture_stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(capture_stream):
                    for _ in range(SAMPLER_GRAPH_WARMUP_RUNS):
                        draw(batch_size)
                torch.cuda.current_stream(device).wait_stream(capture_stream)
                graph = torch.cuda.CUDAGraph()
                # note (XXXXRT666): other threads share the process, so only this thread's capture is checked
                with torch.cuda.graph(
                    graph,
                    pool=memory_pool,
                    stream=capture_stream,
                    capture_error_mode="thread_local",
                ):
                    draw(batch_size)
                graphs[batch_size] = graph
        if self.decode_graphs or self.general_decode_graphs:
            warm_burst_decode_kernels(
                self.kv_pool.req_to_token,
                self.row_finished,
                self.generated_counts,
                self.max_new_tokens,
                self.decode_inputs,
                self.graph_next_token_ids,
                self.burst_tokens,
                self.burst_last_tokens,
                max_batch_size=largest,
                scratch_pool_row=self.scratch_pool_row,
                eos_token_id=self.eos_token_id,
            )
        else:
            pass

    def decode_top_k_rows(self, batch_size: int) -> None:
        """Capture one full step over the live request table, without repacking KV indices."""
        use_pdl, use_gdc = self.decode_logits_rows(batch_size)
        self.draw_top_k_rows(batch_size, launch_pdl=use_pdl, use_gdc=use_gdc)

    def decode_general_rows(self, batch_size: int) -> None:
        """decode_top_k_rows with the sorted sampler, which applies any top_k and top_p."""
        self.decode_logits_rows(batch_size)
        self.draw_graph_rows(batch_size)

    def decode_logits_rows(self, batch_size: int) -> tuple[bool, bool]:
        """One decode step's logits into graph_logits; returns whether its kernels launched with PDL and GDC."""
        pool = self.kv_pool
        indices = pool.req_to_token
        model = self.model
        tokens, lengths, slots = self.decode_inputs[1:, :batch_size].unbind()
        use_pdl = self.use_pdl
        use_splitk = batch_size > MAX_GEMV_ROWS
        use_gdc = use_pdl and has_triton_gdc() and use_splitk and batch_size <= MAX_GDC_ROWS
        # note (XXXXRT666): the sampler's scratch row is one past the request table. Padded rows never write a physical slot.
        hidden, offsets = embed_decode_fused(
            tokens,
            lengths,
            self.graph_pool_rows[:batch_size],
            model.request_phone_counts,
            model.audio_embedding.weight,
            model.position_table,
            model.audio_position_alpha,
            max_row=self.scratch_pool_row - 1,
            req_stride=indices.stride(0),
            launch_pdl=use_pdl,
            use_gdc=use_gdc,
        )
        if use_splitk:
            projected = batched_decode_projection(
                hidden,
                model.layers[0].qkv_projection,
                launch_pdl=use_pdl,
                use_gdc=use_gdc,
            )
            hidden_size = model.config.hidden_size
            out_partials = torch.empty(
                (SPLITK_OUT_SPLITS, batch_size, hidden_size),
                dtype=torch.float32,
                device=hidden.device,
            )
            down_partials = torch.empty(
                (SPLITK_DOWN_SPLITS, batch_size, hidden_size),
                dtype=torch.float32,
                device=hidden.device,
            )
        else:
            projected = decode_projection(hidden, model.layers[0].qkv_projection, launch_pdl=use_pdl)
            out_partials = None
            down_partials = None
        for layer_id, layer in enumerate(model.layers):
            attended = decode_attention(
                projected,
                pool.get_key_buffer(layer_id),
                pool.get_value_buffer(layer_id),
                slots,
                offsets,
                lengths,
                indices,
                launch_pdl=use_pdl,
                use_gdc=use_gdc,
            )
            last = layer_id + 1 == len(model.layers)
            if use_splitk:
                assert out_partials is not None and down_partials is not None
                hidden = splitk_residual_norm(
                    hidden,
                    attended,
                    layer.output_projection,
                    layer.attention_norm,
                    out_partials,
                    splits=SPLITK_OUT_SPLITS,
                    launch_pdl=use_pdl,
                    use_gdc=use_gdc,
                )
                activated = batched_decode_projection(
                    hidden,
                    layer.up_projection,
                    relu=True,
                    launch_pdl=use_pdl,
                    use_gdc=use_gdc,
                )
                hidden = splitk_residual_norm(
                    hidden,
                    activated,
                    layer.down_projection,
                    layer.feed_forward_norm,
                    down_partials,
                    splits=SPLITK_DOWN_SPLITS,
                    launch_pdl=use_pdl,
                    use_gdc=use_gdc,
                )
                if not last:
                    projected = batched_decode_projection(
                        hidden,
                        model.layers[layer_id + 1].qkv_projection,
                        launch_pdl=use_pdl,
                        use_gdc=use_gdc,
                    )
                else:
                    pass
                continue
            else:
                pass
            attention_update = decode_projection(attended, layer.output_projection, launch_pdl=use_pdl)
            hidden, activated = normalized_projection(
                hidden,
                attention_update,
                layer.attention_norm,
                layer.up_projection,
                relu=True,
                launch_pdl=use_pdl,
            )
            update = decode_projection(activated, layer.down_projection, launch_pdl=use_pdl)
            if last:
                assert model.decode_norm is not None
                hidden = model.decode_norm(hidden, update, layer.feed_forward_norm)
            else:
                hidden, projected = normalized_projection(
                    hidden,
                    update,
                    layer.feed_forward_norm,
                    model.layers[layer_id + 1].qkv_projection,
                    launch_pdl=use_pdl,
                )
        model.compute_logits(hidden, out=self.graph_logits[:batch_size])
        return use_pdl, use_gdc

    def draw_top_k_rows(
        self,
        batch_size: int,
        *,
        launch_pdl: bool = False,
        use_gdc: bool = False,
    ) -> None:
        logits = self.graph_logits[:batch_size]
        draw_top_k(
            logits,
            self.graph_pool_rows[:batch_size],
            self.seen_semantic_ids,
            self.sampling_knobs,
            self.top_ks,
            self.seeds,
            self.seeded_rows,
            self.generated_counts,
            None,
            self.graph_next_token_ids,
            self.eos_token_id,
            rng_counter=self.unseeded_rng_counter,
            launch_pdl=launch_pdl,
            use_gdc=use_gdc,
        )

    def draw_graph_rows(self, batch_size: int) -> None:
        """The captured draw: both the seeded and the unseeded draw for every row, picked per row by its seeded flag on the device."""
        pool_rows = self.graph_pool_rows[:batch_size]
        probabilities, penalized_argmax = self.sorted_draw_distribution(
            self.graph_logits[:batch_size],
            pool_rows,
            self.seen_semantic_ids,
            self.sampling_knobs,
            self.top_ks,
        )
        seeded_ids = multinomial_with_seed(
            probabilities.log(),
            self.seeds[pool_rows],
            self.generated_counts[pool_rows],
        ).view(-1)
        race_times = torch.empty_like(probabilities).exponential_(1)
        raced_ids = (probabilities / race_times).argmax(dim=-1)
        sampled_ids = torch.where(self.seeded_rows[pool_rows], seeded_ids, raced_ids)
        next_token_ids = torch.where(penalized_argmax == self.eos_token_id, self.eos_token_id, sampled_ids)
        self.seen_semantic_ids.index_put_((pool_rows, next_token_ids), self.seen_marker)
        self.generated_counts.index_add_(0, pool_rows, self.row_increments[:batch_size])
        self.graph_next_token_ids[:batch_size].copy_(next_token_ids)

    def warm_sampler(self, vocab_size: int, device: torch.device) -> None:
        """Compile the sampler at startup: the distribution with and without top-p, each at batch 1 and a symbolic batch."""
        with torch.no_grad():
            for request_count in SAMPLER_WARMUP_REQUEST_COUNTS:
                logits = torch.zeros((request_count, vocab_size), dtype=torch.float32, device=device)
                pool_rows = torch.zeros(request_count, dtype=torch.int64, device=device)
                for applies_top_p in (False, True):
                    self.draw_distribution(
                        logits,
                        pool_rows,
                        self.seen_semantic_ids,
                        self.sampling_knobs,
                        self.top_ks,
                        max_top_k=SAMPLER_WARMUP_TOP_K,
                        applies_top_p=applies_top_p,
                    )

    @torch.no_grad()
    def prefill(self, rows: list[PrefillRow]) -> torch.Tensor:
        """Write each row's sampling state, run its prompt and draw its first semantic id, which also becomes its next input; returns the ids [rows] on the device."""
        model = self.model
        device = self.device
        embeddings = []
        phone_counts = []
        sequence_lengths = []
        semantic_histories = []
        for row in rows:
            state = row.state
            phone_count = state.phone_ids.shape[0]
            semantic_ids = state.prompt_semantic_ids
            embeddings.append(model.embed_prompt(state.phone_ids, state.bert_features, semantic_ids))
            phone_counts.append(phone_count)
            sequence_lengths.append(phone_count + semantic_ids.shape[0])
            semantic_histories.append(semantic_ids)
            assert row.slots.size == sequence_lengths[-1]
        states = [row.state for row in rows]
        # note (XXXXRT666): send one buffer per dtype. Keep 63-bit seeds out of the float32 sampling parameters.
        history_lengths = [history.numel() for history in semantic_histories]
        pool_rows, phones, lengths, max_tokens, top_ks, seeds, seeded, prompt_lengths = host_values_on_device(
            [
                [row.pool_row for row in rows],
                phone_counts,
                history_lengths,
                [row.max_new_tokens for row in rows],
                [state.top_k for state in states],
                [0 if state.seed is None else state.seed for state in states],
                [int(state.seed is not None) for state in states],
                sequence_lengths,
            ],
            torch.int64,
            device,
        ).unbind()
        model.request_phone_counts[pool_rows] = phones
        self.generated_counts[pool_rows] = 0
        self.max_new_tokens[pool_rows] = max_tokens
        self.row_finished.index_fill_(0, pool_rows, 0)
        self.seen_semantic_ids.index_fill_(0, pool_rows, False)
        if len(semantic_histories) == 1:
            history_rows = pool_rows
            history_ids = semantic_histories[0]
        else:
            history_rows = pool_rows.repeat_interleave(lengths, output_size=sum(history_lengths))
            history_ids = torch.cat(semantic_histories)
        self.seen_semantic_ids.index_put_((history_rows, history_ids), self.seen_marker)
        self.sampling_knobs[:, pool_rows] = host_values_on_device(
            [list(column) for column in zip(*(state.sampling_knobs for state in states), strict=True)],
            torch.float32,
            device,
        )
        self.top_ks[pool_rows] = top_ks
        self.seeds[pool_rows] = seeds
        self.seeded_rows[pool_rows] = seeded.bool()
        # note (XXXXRT666): record each prompt's slots in its row of the token table, where decode reads them.
        total = sum(sequence_lengths)
        kv_locations = host_values_on_device(np.concatenate([row.slots for row in rows]), torch.int64, device)
        starts = prompt_lengths.cumsum(0) - prompt_lengths
        table_rows = pool_rows.repeat_interleave(prompt_lengths, output_size=total)
        table_positions = torch.arange(total, device=device) - starts.repeat_interleave(
            prompt_lengths, output_size=total
        )
        self.kv_pool.req_to_token[table_rows, table_positions] = kv_locations.to(torch.int32)
        count = len(embeddings)
        graph_rows = next((n for n in PREFILL_ROW_CAPACITIES if count <= n), count)
        longest = max(sequence_lengths)
        tokens = next((n for n in PREFILL_TOKEN_CAPACITIES if longest <= n), longest)
        graph = self.prefill_graphs.get((graph_rows, tokens))
        if graph is not None:
            logits = graph.replay(embeddings, phone_counts, sequence_lengths, kv_locations)
        elif self.fused_prefill:
            # note (XXXXRT666): larger batches keep packed input order, with no padded copies or quadratic attention mask.
            int_lengths = prompt_lengths.to(torch.int32)
            logits = prefill_rows(
                model,
                self.kv_pool,
                torch.cat(embeddings),
                kv_locations,
                int_lengths.cumsum(0, dtype=torch.int32) - int_lengths,
                int_lengths,
                phones.to(torch.int32),
                longest,
            )
        else:
            logits = model.prefill(
                torch.cat(embeddings),
                phone_counts,
                sequence_lengths,
                self.kv_pool,
                kv_locations,
            )
        next_token_ids = self.sample(logits, pool_rows, states)
        self.last_tokens[pool_rows] = next_token_ids
        return next_token_ids

    def can_burst(self, states: list[TextToSemanticState]) -> bool:
        """Captured multi-step decode covers batches up to the largest graph."""
        if not 0 < len(states) <= self.largest_graph_batch:
            return False
        else:
            return bool(self.decode_graphs or self.general_decode_graphs)

    @torch.no_grad()
    def decode_burst(
        self,
        pool_rows: torch.Tensor,
        seq_lens: torch.Tensor,
        burst_slots: torch.Tensor,
    ) -> torch.Tensor:
        """Run burst_slots.shape[1] captured steps for pool_rows, writing step s of each row at burst_slots[:, s].

        seq_lens [rows] is each row's KV length before the burst. Rows the device has finished stay idle and draw -1. Returns the draws [rows, steps] on the device; each active row's last draw becomes its next input.
        """
        count, burst_steps = burst_slots.shape
        capacity = self.sampler_graph_batch_sizes[bisect.bisect_left(self.sampler_graph_batch_sizes, count)]
        write_burst_slots(self.kv_pool.req_to_token, pool_rows, seq_lens, burst_slots)
        prepare_burst_decode(
            pool_rows,
            self.last_tokens[pool_rows],
            seq_lens + burst_steps,
            burst_slots,
            self.row_finished,
            self.generated_counts,
            self.max_new_tokens,
            self.decode_inputs,
            capacity,
            self.scratch_pool_row,
            self.eos_token_id,
        )
        graph = (self.decode_graphs or self.general_decode_graphs)[capacity]
        for step in range(burst_steps):
            graph.replay()
            advance_burst_decode(
                self.decode_inputs,
                self.graph_next_token_ids,
                burst_slots,
                self.burst_tokens,
                self.burst_last_tokens,
                self.row_finished,
                self.generated_counts,
                self.max_new_tokens,
                count,
                step,
                burst_steps,
                self.scratch_pool_row,
                self.eos_token_id,
            )
        self.last_tokens.index_copy_(0, pool_rows, self.burst_last_tokens[:count])
        return self.burst_tokens[: count * burst_steps].view(count, burst_steps)

    @torch.no_grad()
    def decode_step(
        self,
        pool_rows: torch.Tensor,
        seq_lens: torch.Tensor,
        slots: torch.Tensor,
        max_length: int,
        states: list[TextToSemanticState],
    ) -> torch.Tensor:
        """One eager step: each row writes its input's KV at slots, attends over seq_lens + 1 positions and draws; returns the draws [rows]."""
        self.kv_pool.req_to_token[pool_rows, seq_lens] = slots.to(torch.int32)
        logits = self.model(
            self.last_tokens[pool_rows],
            seq_lens + 1,
            pool_rows,
            slots,
            self.kv_pool,
            max_length,
        )
        next_token_ids = self.sample(logits, pool_rows, states)
        self.last_tokens[pool_rows] = next_token_ids
        return next_token_ids

    def sample(
        self,
        logits: torch.Tensor,
        pool_rows: torch.Tensor,
        states: list[TextToSemanticState],
    ) -> torch.Tensor:
        """Draw each row's next semantic id; EOS when the penalized argmax or the draw is EOS."""
        request_count = len(states)
        graph_index = bisect.bisect_left(self.sampler_graph_batch_sizes, request_count)
        if graph_index < len(self.sampler_graph_batch_sizes):
            batch_size = self.sampler_graph_batch_sizes[graph_index]
            self.graph_logits[:request_count].copy_(logits[:request_count])
            self.graph_pool_rows[:request_count].copy_(pool_rows)
            if request_count < batch_size:
                self.graph_pool_rows[request_count:batch_size].fill_(self.scratch_pool_row)
            else:
                pass
            if self.top_k_graphs:
                self.top_k_graphs[batch_size].replay()
            else:
                self.sampler_graphs[batch_size].replay()
            return self.graph_next_token_ids[:request_count].clone()
        else:
            pass
        probabilities, penalized_argmax = self.draw_distribution(
            logits[:request_count],
            pool_rows,
            self.seen_semantic_ids,
            self.sampling_knobs,
            self.top_ks,
            max_top_k=max(MIN_TOP_K_WIDTH, *(state.top_k for state in states)),
            applies_top_p=any(state.top_p < 1.0 for state in states),
        )
        seeded_rows = [state.seed is not None for state in states]
        if all(seeded_rows):
            sampled_ids = multinomial_with_seed(
                probabilities.log(),
                self.seeds[pool_rows],
                self.generated_counts[pool_rows],
            ).view(-1)
        else:
            race_times = torch.empty_like(probabilities).exponential_(1)
            sampled_ids = (probabilities / race_times).argmax(dim=-1)
            if any(seeded_rows):
                sampled_ids = torch.where(
                    self.seeded_rows[pool_rows],
                    multinomial_with_seed(
                        probabilities.log(),
                        self.seeds[pool_rows],
                        self.generated_counts[pool_rows],
                    ).view(-1),
                    sampled_ids,
                )
            else:
                pass
        next_token_ids = torch.where(penalized_argmax == self.eos_token_id, self.eos_token_id, sampled_ids)
        self.seen_semantic_ids.index_put_((pool_rows, next_token_ids), self.seen_marker)
        self.generated_counts.index_add_(0, pool_rows, self.row_increments[:request_count])
        return next_token_ids
