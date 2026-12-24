# SPDX-License-Identifier: Apache-2.0
"""A decode round as two launches: a small kernel (rows.cu) reads what the host wrote to pinned memory, then one captured graph runs the whole prefill or every step of a burst and writes the draws back to pinned memory.

The engine thread shares the GIL with the frontend and the vocoder, and every PyTorch call gives it up, so the number of calls in a round costs more than what each of them does.
"""

from __future__ import annotations

import ctypes
import functools
import struct
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch

from mini_gpt_sovits.t2s.decode_kernels import DECODE_BURST_STEPS
from mini_gpt_sovits.t2s.decode_layers import sample_kernel
from mini_gpt_sovits.utils.cuda_kernels import Kernel


if TYPE_CHECKING:
    from mini_gpt_sovits.t2s.runner import PrefillRow, TextToSemanticRunner


# note (XXXXRT666): the layout of the pinned block; keep these in step with rows.cu.
HEAD_WORDS, ENTRY_WORDS, PLAN_WORDS = 16, 16, 10
PLAN_SLOTS = 4
FEATURE_TILE, PROMPT_TILE = 16, 16
BURST_STEPS = (1, 3, DECODE_BURST_STEPS)


@functools.cache
def rows_kernel(name: str) -> Kernel:
    return Kernel("t2s/rows.cu", name)


class HostRound:
    """The pinned memory of one launch: what the host asks for and the draws it gets back, which are there once ready has fired."""

    def __init__(self, graphs: RowGraphs) -> None:
        rows, tokens = graphs.max_prefill_rows, graphs.max_prefill_tokens
        largest = graphs.batch_sizes[-1]
        words = HEAD_WORDS + max(rows * (ENTRY_WORDS + tokens // 2), largest * PLAN_WORDS)
        self.request_memory = torch.zeros(words, dtype=torch.int64, pin_memory=True)
        self.draw_memory = torch.zeros(largest * DECODE_BURST_STEPS, dtype=torch.int64, pin_memory=True)
        self.address = ctypes.c_void_p(self.request_memory.data_ptr())
        self.draw_address = self.draw_memory.data_ptr()
        self.count = self.request_memory[:1].numpy()
        self.draws = self.draw_memory.numpy()
        body = self.request_memory[HEAD_WORDS:].numpy()
        self.entries = body[: rows * ENTRY_WORDS].reshape(rows, ENTRY_WORDS)
        self.entry_slots = body[rows * ENTRY_WORDS :][: rows * tokens // 2].view(np.int32).reshape(rows, tokens)
        self.plan = body[: largest * PLAN_WORDS].reshape(largest, PLAN_WORDS)
        self.ready = torch.cuda.Event()


class RowGraphs:
    """The captured prefills and bursts of one runner."""

    @torch.no_grad()
    def __init__(
        self,
        runner: TextToSemanticRunner,
        *,
        row_capacities: tuple[int, ...],
        token_capacities: tuple[int, ...],
    ) -> None:
        self.runner = runner
        self.row_capacities, self.token_capacities = row_capacities, token_capacities
        self.max_prefill_rows, self.max_prefill_tokens = row_capacities[-1], token_capacities[-1]
        self.batch_sizes = runner.sampler_graph_batch_sizes
        model, device = runner.model, runner.device
        rows, cells = self.max_prefill_rows, self.max_prefill_rows * self.max_prefill_tokens
        zeros = functools.partial(torch.zeros, device=device)
        self.entries = zeros(rows, ENTRY_WORDS, dtype=torch.int64)
        self.locations = zeros(cells, dtype=torch.int64)
        self.counts = zeros(2 * rows, dtype=torch.int32)
        self.entry_pool_rows = zeros(rows, dtype=torch.int64)
        self.features = zeros(cells, model.bert_projection.in_features, dtype=torch.float16)
        self.embeddings = zeros(cells, model.config.hidden_size, dtype=torch.float16)
        self.plan = zeros(self.batch_sizes[-1], PLAN_WORDS, dtype=torch.int64)
        self.capture_stream = torch.cuda.Stream(device=device)
        self.memory = torch.cuda.graph_pool_handle()
        self.prefills = {
            (count, length): self.capture(functools.partial(self.run_prefill, count, length))
            for count in reversed(row_capacities)
            for length in reversed(token_capacities)
        }
        self.bursts = {
            (count, steps): self.capture(functools.partial(self.run_burst, count, steps))
            for count in reversed(self.batch_sizes)
            for steps in reversed(BURST_STEPS)
        }

    def capture(self, run: Callable[[], None]) -> torch.cuda.CUDAGraph:
        stream, current = self.capture_stream, torch.cuda.current_stream(self.runner.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            run()
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        # note (XXXXRT666): other threads share the process, so only this thread's capture is checked
        with torch.cuda.graph(graph, pool=self.memory, stream=stream, capture_error_mode="thread_local"):
            run()
        return graph

    def run_prefill(self, rows: int, tokens: int) -> None:
        """Embed the prompts in entries, run them and draw each row's first semantic id."""
        runner, model = self.runner, self.runner.model
        features, embeddings = self.features[: rows * tokens], self.embeddings[: rows * tokens]
        rows_kernel("gather")((features.shape[1] // FEATURE_TILE, rows), self.entries, features, tokens)
        rows_kernel("prompt")(
            (tokens // PROMPT_TILE, rows),
            self.entries,
            model.bert_projection(features),
            model.text_embedding.weight,
            model.audio_embedding.weight,
            model.position_table,
            model.text_position_alpha,
            model.audio_position_alpha,
            embeddings,
            tokens,
        )
        lengths, phones = self.counts[: 2 * rows].view(2, rows).unbind()
        logits = runner.prefill_logits(
            embeddings,
            self.locations[: rows * tokens].view(rows, tokens),
            torch.arange(rows, dtype=torch.int32, device=runner.device) * tokens,
            lengths,
            phones,
            tokens,
        )
        self.sample(logits, self.entry_pool_rows[:rows])
        rows_kernel("settle")((1,), self.entries, runner.graph_next_token_ids, runner.last_tokens, rows)

    def run_burst(self, rows: int, steps: int) -> None:
        """Decode steps ids for the rows in plan."""
        runner = self.runner
        inputs, logits = runner.decode_inputs, runner.graph_logits[:rows]
        pool_rows, tokens, lengths, slots = inputs[:, :rows].unbind()
        for step in range(steps):
            if runner.decode_layers is not None and runner.decodes_layers(rows):
                runner.decode_layers.step(tokens, lengths, slots, pool_rows, runner.kv_pool, logits)
            else:
                runner.decode_logits_rows(rows)
            self.sample(logits, pool_rows)
            rows_kernel("advance")(
                (1,),
                self.plan,
                inputs,
                runner.graph_next_token_ids,
                runner.last_tokens,
                runner.row_finished,
                runner.generated_counts,
                runner.max_new_tokens,
                inputs.stride(0),
                rows,
                step,
                steps,
                runner.scratch_pool_row,
                runner.eos_token_id,
            )

    def sample(self, logits: torch.Tensor, pool_rows: torch.Tensor) -> None:
        """Draw the next id of every row into graph_next_token_ids."""
        runner = self.runner
        rows, vocabulary = logits.shape
        sample_kernel()(
            (rows,),
            logits,
            pool_rows,
            runner.seen_semantic_ids,
            runner.sampling_knobs,
            runner.top_ks,
            runner.seeds,
            runner.seeded_rows,
            runner.generated_counts,
            runner.unseeded_rng_counter,
            runner.graph_next_token_ids,
            vocabulary,
            runner.eos_token_id,
            runner.generated_counts.numel(),
        )

    def prefill_shape(self, rows: int, tokens: int) -> tuple[int, int] | None:
        """The captured prefill that holds rows prompts of up to tokens tokens."""
        if rows > self.max_prefill_rows or tokens > self.max_prefill_tokens:
            return None
        else:
            return (
                next(count for count in self.row_capacities if rows <= count),
                next(length for length in self.token_capacities if tokens <= length),
            )

    def prefill(self, shape: tuple[int, int], rows: list[PrefillRow], host: HostRound) -> np.ndarray:
        """Launch the prompts of rows. Their first draws [rows, 1] are in the returned array once host.ready has fired."""
        runner, (capacity, tokens) = self.runner, shape
        host.count[0] = len(rows)
        for index, row in enumerate(rows):
            state = row.state
            features = state.bert_features
            phones, history = state.phone_ids.shape[0], state.prompt_semantic_ids.shape[0]
            assert features.dtype == torch.float16 and features.stride(1) == 1 and row.slots.size == phones + history
            penalty_and_top_p, temperature = struct.unpack("<qi", struct.pack("<fff", *state.sampling_knobs))
            host.entries[index] = (
                row.pool_row,
                phones,
                history,
                phones + history,
                row.max_new_tokens,
                state.top_k,
                0 if state.seed is None else state.seed,
                state.seed is not None,
                state.phone_ids.data_ptr(),
                features.data_ptr(),
                features.stride(0),
                state.prompt_semantic_ids.data_ptr(),
                penalty_and_top_p,
                temperature,
                host.draw_address + 8 * index,
                0,
            )
            host.entry_slots[index, : row.slots.size] = row.slots
        slot_table, seen, knobs = runner.kv_pool.req_to_token, runner.seen_semantic_ids, runner.sampling_knobs
        rows_kernel("admit")(
            (capacity,),
            host.address,
            self.entries,
            self.locations,
            self.counts,
            self.entry_pool_rows,
            runner.model.request_phone_counts,
            runner.generated_counts,
            runner.max_new_tokens,
            runner.row_finished,
            seen,
            knobs,
            runner.top_ks,
            runner.seeds,
            runner.seeded_rows,
            slot_table,
            slot_table.stride(0),
            tokens,
            capacity,
            self.max_prefill_rows,
            self.max_prefill_tokens,
            seen.shape[1],
            knobs.stride(0),
            runner.scratch_pool_row,
        )
        self.prefills[shape].replay()
        host.ready.record()
        return host.draws[: len(rows), None]

    def burst(self, pool_rows: list[int], lengths: list[int], slots: np.ndarray, host: HostRound) -> np.ndarray:
        """Launch slots.shape[1] steps for pool_rows, whose KV lengths before the burst are lengths; step s of a row writes slots[row, s]. The draws [rows, steps], -1 where the device had finished a row, are in the returned array once host.ready has fired."""
        runner, (rows, steps) = self.runner, slots.shape
        capacity = next(count for count in self.batch_sizes if rows <= count)
        host.count[0] = rows
        plan = host.plan[:rows]
        plan[:, 0], plan[:, 1] = pool_rows, lengths
        plan[:, 2] = np.arange(rows) * (8 * steps) + host.draw_address
        plan[:, PLAN_SLOTS : PLAN_SLOTS + steps] = slots
        slot_table, inputs = runner.kv_pool.req_to_token, runner.decode_inputs
        rows_kernel("begin")(
            (1,),
            host.address,
            self.plan,
            inputs,
            runner.last_tokens,
            runner.row_finished,
            runner.generated_counts,
            runner.max_new_tokens,
            slot_table,
            slot_table.stride(0),
            inputs.stride(0),
            capacity,
            steps,
            runner.scratch_pool_row,
            runner.eos_token_id,
        )
        self.bursts[capacity, steps].replay()
        host.ready.record()
        return host.draws[: rows * steps].reshape(rows, steps)
