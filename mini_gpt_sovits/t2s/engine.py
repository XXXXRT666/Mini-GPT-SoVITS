# SPDX-License-Identifier: Apache-2.0
"""Continuous batching for the text-to-semantic decoder on one thread and one CUDA stream.

Every loop admits waiting sentences into free rows (one prefill), launches a decode round for every running row, and only then reads the previous round's draws, so the device never waits for the host. The sampler state and stop rule live on the device, so a round launched before the host has seen the last draws decodes exactly what a synchronous loop would.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from mini_gpt_sovits.hf_config import GPTSoVITSConfig
from mini_gpt_sovits.platform import current_platform
from mini_gpt_sovits.sovits.config import HEAD_TOKENS
from mini_gpt_sovits.t2s.decode_kernels import DECODE_BURST_STEPS
from mini_gpt_sovits.t2s.kv_pool import KVPool, kv_memory_budget, pool_slot_count
from mini_gpt_sovits.t2s.model import GPTSoVITSTextToSemanticModel
from mini_gpt_sovits.t2s.row_graphs import BURST_STEPS, HostRound, RowGraphs
from mini_gpt_sovits.t2s.runner import (
    PrefillRow,
    TextToSemanticRunner,
    TextToSemanticState,
    host_values_on_device,
)


logger = logging.getLogger(__name__)

# note (XXXXRT666): Independent WAV refills usually bring six rows, and document refills often exceed eight.
WAV_REFILL_ROWS = 6
DOCUMENT_REFILL_ROWS = 8
MIN_REFILL_BATCH_SIZE = 32
LARGE_BURST_MIN_ROWS = 12
SMALL_BATCH_BURST_STEPS = 3
MAX_PREFILL_TOKENS = 16384
# note (XXXXRT666): a row can be launched for one round past its last draw while the host has not read that draw yet.
KV_MARGIN = 2 * DECODE_BURST_STEPS
HOST_BUFFER_COUNT = 4


@dataclass(eq=False, kw_only=True)
class SentenceJob:
    """One sentence row. slots are the KV slots it was given, prompt first; group is shared by the sentences of one request; holdable marks an independent single-sentence WAV request. on_head runs once HEAD_TOKENS draws of an unfinished sentence are there."""

    state: TextToSemanticState
    max_new_tokens: int
    group: object
    holdable: bool
    streaming: bool
    on_finished: Callable[[SentenceJob], None]
    on_failed: Callable[[BaseException], None]
    on_head: Callable[[SentenceJob], None] | None = None
    prompt_length: int = 0
    pool_row: int = -1
    kv_length: int = 0
    launched_tokens: int = 0
    slots: list[np.ndarray] = field(default_factory=list)
    outputs: list[int] = field(default_factory=list)
    done: bool = False
    aborted: bool = False

    @property
    def reserve(self) -> int:
        return self.prompt_length + self.max_new_tokens + KV_MARGIN


@dataclass(eq=False)
class PendingDraws:
    """Draws [rows, steps] on their way to the host for the jobs of one launch."""

    jobs: list[SentenceJob]
    host: torch.Tensor | np.ndarray
    ready: torch.cuda.Event | None


class TextToSemanticEngine:
    """Thread-safe submit and abort; everything else runs on the engine thread."""

    def __init__(
        self,
        model: GPTSoVITSTextToSemanticModel,
        *,
        max_rows: int,
        context_length: int,
        unsplit_context_length: int,
        kv_cache_tokens: int | None,
        cuda_graphs: bool,
    ) -> None:
        config: GPTSoVITSConfig = model.config
        device = model.position_table.device
        self.device = device
        self.max_rows = max_rows
        self.eos_token_id = config.eos_token_id
        self.row_context = max(context_length, unsplit_context_length) + KV_MARGIN
        self.is_cuda = device.type == "cuda" and current_platform.is_cuda()
        dtype = model.position_table.dtype
        slot_bytes = (
            2 * config.num_hidden_layers * config.num_attention_heads * config.head_dim * torch.finfo(dtype).bits // 8
        )
        slots = pool_slot_count(
            kv_cache_tokens,
            rows=max_rows,
            context_length=context_length + KV_MARGIN,
            longest_context=self.row_context,
            slot_bytes=slot_bytes,
            memory_budget=kv_memory_budget(device) if self.is_cuda else None,
        )
        logger.info("KV cache: %d tokens, %.2f GiB", slots, slots * slot_bytes / (1 << 30))
        self.stream = torch.cuda.Stream(device=device, priority=-1) if self.is_cuda else None
        with self.stream_context():
            self.kv_pool = KVPool(
                layers=config.num_hidden_layers,
                heads=config.num_attention_heads,
                head_dim=config.head_dim,
                slots=slots,
                rows=max_rows,
                context_length=self.row_context,
                dtype=dtype,
                device=device,
            )
            self.runner = TextToSemanticRunner(model, self.kv_pool, cuda_graphs=cuda_graphs)
            if self.stream is not None:
                self.stream.synchronize()
            else:
                pass
        largest = max_rows * DECODE_BURST_STEPS
        self.host_buffers = [
            torch.empty(largest, dtype=torch.int64, pin_memory=self.is_cuda) for _ in range(HOST_BUFFER_COUNT)
        ]
        graphs = self.runner.row_graphs
        self.host_rounds = [] if graphs is None else [HostRound(graphs) for _ in range(HOST_BUFFER_COUNT)]
        self.next_host_buffer = 0
        self.inbox: queue.SimpleQueue[tuple[list[SentenceJob], torch.cuda.Event | None] | None] = queue.SimpleQueue()
        self.waiting: deque[SentenceJob] = deque()
        self.running: list[SentenceJob] = []
        self.pending: deque[PendingDraws] = deque()
        self.free_rows = list(range(max_rows - 1, -1, -1))
        self.committed_slots = 0
        # note (XXXXRT666): unfinished sentence rows of each multi-sentence request
        self.document_rows: dict[object, int] = {}
        self.aborted_groups: set[object] = set()
        self.abort_lock = threading.Lock()
        self.thread = threading.Thread(target=self.loop, name="t2s-engine", daemon=True)
        self.failure: BaseException | None = None
        # note (XXXXRT666): tells whether finished sentences pile up behind the engine; whoever sets it calls wake when that ends
        self.is_backlogged: Callable[[], bool] = lambda: False

    def stream_context(self) -> torch.cuda.StreamContext | torch.device:
        if self.stream is not None:
            return torch.cuda.stream(self.stream)
        else:
            return torch.device(self.device)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.inbox.put(None)
        self.thread.join()

    def submit(self, jobs: list[SentenceJob], ready: torch.cuda.Event | None = None) -> None:
        """Admit the sentences of one request in order once ready has fired on the device; each job's on_finished runs on the engine thread."""
        self.inbox.put((jobs, ready))

    def abort(self, group: object) -> None:
        with self.abort_lock:
            self.aborted_groups.add(group)
        self.wake()

    def wake(self) -> None:
        """Have the engine thread look at its state again."""
        self.inbox.put(([], None))

    def loop(self) -> None:
        if self.is_cuda:
            torch.cuda.set_device(self.device)
        else:
            pass
        try:
            with self.stream_context(), torch.inference_mode():
                resting = False
                while self.take_inbox(block=not self.pending and (resting or not self.running and not self.waiting)):
                    self.drop_aborted()
                    resting = self.should_rest()
                    launched = not resting and self.admit()
                    if self.running and not resting:
                        launched = self.launch_decode() or launched
                    else:
                        pass
                    keep = 1 if launched else 0
                    while len(self.pending) > keep:
                        self.process(self.pending.popleft())
        except BaseException as error:
            self.failure = error
            logger.exception("The text-to-semantic engine stopped")
            self.fail_jobs(error)
            raise

    def fail_jobs(self, error: BaseException) -> None:
        """Report the error to the requests in the engine, then to each one that still arrives, so that none waits for an engine that stopped."""
        jobs = [*self.running, *self.waiting]
        while True:
            # note (XXXXRT666): the sentences of one request share its group and report once.
            for job in {id(job.group): job for job in jobs}.values():
                job.on_failed(error)
            item = self.inbox.get()
            if item is None:
                break
            else:
                jobs = item[0]

    def should_rest(self) -> bool:
        """Sentences finished now would only queue, and decoding them in small batches would take GPU time from the vocoder; rows gather until it catches up, unless a listener waits for one of them."""
        rows = [*self.running, *self.waiting]
        return len(rows) < self.max_rows and self.is_backlogged() and not any(row.streaming for row in rows)

    def take_inbox(self, *, block: bool) -> bool:
        try:
            item = self.inbox.get(block=block)
        except queue.Empty:
            return True
        while True:
            if item is None:
                return False
            else:
                jobs, ready = item
                if ready is not None and self.stream is not None:
                    self.stream.wait_event(ready)
                else:
                    pass
                for job in jobs:
                    job.prompt_length = job.state.phone_ids.shape[0] + job.state.prompt_semantic_ids.shape[0]
                    self.waiting.append(job)
                if len(jobs) > 1:
                    self.document_rows[jobs[0].group] = len(jobs)
                else:
                    pass
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                return True

    def drop_aborted(self) -> None:
        with self.abort_lock:
            if not self.aborted_groups:
                return
            else:
                groups = self.aborted_groups
                self.aborted_groups = set()
        for job in list(self.waiting):
            if job.group in groups:
                job.aborted = True
                self.waiting.remove(job)
                self.close_row(job)
            else:
                pass
        for job in list(self.running):
            if job.group in groups:
                job.aborted = True
                self.release(job)
            else:
                pass

    def hold_refill(self, free_rows: int) -> bool:
        """Wait for a fuller refill batch instead of prefilling a few rows at a time under load."""
        waiting = self.waiting
        if (
            self.is_cuda
            and 0 < free_rows < WAV_REFILL_ROWS
            and self.max_rows >= MIN_REFILL_BATCH_SIZE
            and len(waiting) >= WAV_REFILL_ROWS
            and not self.document_rows
            and all(waiting[index].holdable for index in range(WAV_REFILL_ROWS))
        ):
            return True
        elif (
            self.is_cuda
            and 0 < free_rows < DOCUMENT_REFILL_ROWS
            and self.max_rows >= MIN_REFILL_BATCH_SIZE
            and len(waiting) >= DOCUMENT_REFILL_ROWS
            and self.running
        ):
            group = self.running[-1].group
            return all(job.group is group for job in waiting)
        else:
            return False

    def admit(self) -> bool:
        if not self.waiting or not self.free_rows or self.hold_refill(len(self.free_rows)):
            return False
        else:
            rows: list[PrefillRow] = []
            tokens = 0
        while self.waiting and self.free_rows:
            job = self.waiting[0]
            if (
                self.committed_slots + job.reserve > self.kv_pool.slot_count
                or tokens + job.prompt_length > MAX_PREFILL_TOKENS
            ) and rows:
                break
            elif self.committed_slots + job.reserve > self.kv_pool.slot_count:
                return False
            else:
                self.waiting.popleft()
            job.pool_row = self.free_rows.pop()
            job.kv_length = job.prompt_length
            job.launched_tokens = 1
            self.committed_slots += job.reserve
            tokens += job.prompt_length
            job.slots.append(self.kv_pool.allocate(job.prompt_length))
            rows.append(
                PrefillRow(
                    pool_row=job.pool_row,
                    state=job.state,
                    max_new_tokens=job.max_new_tokens,
                    slots=job.slots[0],
                )
            )
            self.running.append(job)
        jobs = self.running[-len(rows) :]
        graphs = self.runner.row_graphs
        shape = None if graphs is None else graphs.prefill_shape(len(rows), max(job.prompt_length for job in jobs))
        if graphs is None or shape is None:
            self.copy_to_host(jobs, self.runner.prefill(rows).view(-1, 1))
        else:
            host = self.next_host_round()
            self.pending.append(PendingDraws(jobs, graphs.prefill(shape, rows, host), host.ready))
        return True

    def burst_steps(self, jobs: list[SentenceJob]) -> int:
        """Captured steps per round: more rows amortize the host round over more steps, and no row runs far past its budget or context."""
        count = len(jobs)
        steps = DECODE_BURST_STEPS if count >= LARGE_BURST_MIN_ROWS else SMALL_BATCH_BURST_STEPS
        remaining = max(job.max_new_tokens - job.launched_tokens for job in jobs)
        room = self.row_context - max(job.kv_length for job in jobs)
        return max(1, min(steps, remaining, room, self.kv_pool.available // count))

    def launch_decode(self) -> bool:
        # note (XXXXRT666): a row whose budget the device has already spent cannot draw again; the host retires it when its draws arrive.
        jobs = [job for job in self.running if job.launched_tokens < job.max_new_tokens]
        if not jobs:
            return False
        else:
            graphs = self.runner.row_graphs
        if graphs is None:
            slots = self.launch_steps(jobs)
        else:
            slots = self.launch_burst(jobs, graphs)
        steps = slots.shape[1]
        for job, row_slots in zip(jobs, slots, strict=True):
            job.slots.append(row_slots)
            job.kv_length += steps
            job.launched_tokens += steps
        return True

    def launch_burst(self, jobs: list[SentenceJob], graphs: RowGraphs) -> np.ndarray:
        """Decode with one captured graph for all steps; returns the KV slots written, [rows, steps]."""
        steps = max(captured for captured in BURST_STEPS if captured <= self.burst_steps(jobs))
        slots = self.kv_pool.allocate(len(jobs) * steps).reshape(len(jobs), steps)
        host = self.next_host_round()
        draws = graphs.burst([job.pool_row for job in jobs], [job.kv_length for job in jobs], slots, host)
        self.pending.append(PendingDraws(jobs, draws, host.ready))
        return slots

    def launch_steps(self, jobs: list[SentenceJob]) -> np.ndarray:
        """Decode a captured step at a time, or one eager step; returns the KV slots written, [rows, steps]."""
        states = [job.state for job in jobs]
        bursts = self.runner.can_burst(states)
        steps = self.burst_steps(jobs) if bursts else 1
        slots = self.kv_pool.allocate(len(jobs) * steps).reshape(len(jobs), steps)
        rows_and_lengths = np.array([(job.pool_row, job.kv_length) for job in jobs], dtype=np.int64)
        inputs = host_values_on_device(np.concatenate((rows_and_lengths, slots), axis=1), torch.int64, self.device)
        pool_rows, seq_lens, device_slots = (
            inputs[:, 0].contiguous(),
            inputs[:, 1].contiguous(),
            inputs[:, 2:].contiguous(),
        )
        if bursts:
            draws = self.runner.decode_burst(pool_rows, seq_lens, device_slots)
        else:
            longest = max(job.kv_length for job in jobs) + 1
            draws = self.runner.decode_step(pool_rows, seq_lens, device_slots[:, 0], longest, states).view(-1, 1)
        self.copy_to_host(jobs, draws)
        return slots

    def next_host_round(self) -> HostRound:
        self.next_host_buffer = (self.next_host_buffer + 1) % HOST_BUFFER_COUNT
        return self.host_rounds[self.next_host_buffer]

    def copy_to_host(self, jobs: list[SentenceJob], draws: torch.Tensor) -> None:
        buffer = self.host_buffers[self.next_host_buffer]
        self.next_host_buffer = (self.next_host_buffer + 1) % HOST_BUFFER_COUNT
        host = buffer[: draws.numel()].view(draws.shape)
        host.copy_(draws, non_blocking=self.is_cuda)
        if self.stream is not None:
            ready = torch.cuda.Event()
            ready.record(self.stream)
        else:
            ready = None
        self.pending.append(PendingDraws(jobs, host, ready))

    def process(self, pending: PendingDraws) -> None:
        """Commit the draws of one launch: -1 marks a step the device skipped for a finished row."""
        if pending.ready is not None:
            pending.ready.synchronize()
        else:
            pass
        for job, draws in zip(pending.jobs, pending.host.tolist(), strict=True):
            if job.done:
                continue
            else:
                pass
            for token in draws:
                if token < 0:
                    break
                else:
                    job.outputs.append(token)
                if token == self.eos_token_id or len(job.outputs) >= job.max_new_tokens:
                    self.finish(job)
                    break
                else:
                    pass
            if job.on_head is not None and not job.done and len(job.outputs) >= HEAD_TOKENS:
                on_head = job.on_head
                job.on_head = None
                on_head(job)
            else:
                pass

    def semantic_ids_on_device(self, outputs: list[int]) -> torch.Tensor:
        # note (XXXXRT666): a blocking upload here would also wait for the decode round already queued on this stream.
        return torch.tensor(outputs, dtype=torch.int64).to(self.device, non_blocking=self.is_cuda)

    def close_row(self, job: SentenceJob) -> None:
        job.done = True
        remaining = self.document_rows.get(job.group)
        if remaining is None:
            pass
        elif remaining == 1:
            del self.document_rows[job.group]
        else:
            self.document_rows[job.group] = remaining - 1

    def release(self, job: SentenceJob) -> None:
        self.close_row(job)
        self.kv_pool.free(np.concatenate(job.slots))
        job.slots.clear()
        self.free_rows.append(job.pool_row)
        self.committed_slots -= job.reserve
        self.running.remove(job)

    def finish(self, job: SentenceJob) -> None:
        outputs = job.outputs
        if outputs and outputs[-1] == self.eos_token_id:
            job.state.finish_reason = "stop"
            outputs = outputs[:-1]
        else:
            job.state.finish_reason = "length"
        job.state.semantic_ids = self.semantic_ids_on_device(outputs)
        # note (XXXXRT666): the row stays in running until nothing above can fail, so that fail_jobs finds it.
        self.release(job)
        job.on_finished(job)
