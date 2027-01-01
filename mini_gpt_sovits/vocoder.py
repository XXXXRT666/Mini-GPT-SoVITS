# SPDX-License-Identifier: Apache-2.0
"""SoVITS decode of finished sentences into 16-bit audio, batched across compatible requests on the vocoder's own CUDA stream."""

from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import torch

from mini_gpt_sovits.config import (
    CUDA_V5DEV_CACHE_THRESHOLD,
    CUDA_V5DEV_CACHE_WARMUP_STEPS,
    CUDA_V5DEV_FLOW_STEPS,
    DEFAULT_BLOCK_CACHE_THRESHOLD,
    DEFAULT_BLOCK_CACHE_WARMUP_STEPS,
    DEFAULT_FLOW_STEPS,
    DEFAULT_GUIDANCE_RATES,
)
from mini_gpt_sovits.platform import current_platform
from mini_gpt_sovits.sovits.config import (
    CUDA_SENTENCE_BATCH_SIZES,
    DEFAULT_SENTENCE_BATCH_SIZE,
    HEAD_MARGIN,
    HEAD_WAITS,
    SMALL_GPU_BATCH_DIVISOR,
    SMALL_GPU_MEMORY,
    SoVITSConfig,
)
from mini_gpt_sovits.sovits.synthesizer import SoVITSSynthesizer, VoiceReference
from mini_gpt_sovits.sovits_v5.block_cache import (
    BlockCacheConfig,
    BlockCacheMode,
)
from mini_gpt_sovits.sovits_v5.synthesizer import (
    SoVITSV5Config,
    SoVITSV5Synthesizer,
    supports_v5_block_graphs,
)
from mini_gpt_sovits.state import GPTSoVITSState, SentenceStream
from mini_gpt_sovits.t2s.runner import TextToSemanticState


logger = logging.getLogger(__name__)


class AudioSink(Protocol):
    """Where one request's audio goes; called on the vocoder thread."""

    def audio(self, samples: np.ndarray, sample_rate: int) -> None: ...

    def finish(self, *, prompt_tokens: int, completion_tokens: int, finish_reason: str) -> None: ...

    def fail(self, error: BaseException) -> None: ...

    def after_audio_sent(self, callback: Callable[[], None]) -> None:
        """Run callback once the audio passed so far has left the process."""
        ...

    @property
    def cancelled(self) -> bool: ...


@dataclass(eq=False, kw_only=True)
class SpeechJob:
    """One request between the frontend and its last audio."""

    request_id: str
    state: GPTSoVITSState
    sink: AudioSink


@dataclass(kw_only=True)
class VocoderSentence:
    semantic_ids: torch.Tensor
    phone_ids: torch.Tensor
    reference: VoiceReference
    generator: torch.Generator | None
    waveform: torch.Tensor | None = None


def voice_reference(state: GPTSoVITSState, device: torch.device) -> VoiceReference:
    first = state.sentences[0]
    return VoiceReference(
        key=state.vocoder_reference_key if device.type == "cuda" else None,
        spectrogram=state.reference_spectrogram,
        speaker_embedding=state.speaker_embedding,
        prompt_semantic_ids=first.prompt_semantic_ids,
        prompt_phone_ids=first.phone_ids[: state.prompt_phone_count],
        mel=state.reference_mel,
    )


def noise_generator(sentence: TextToSemanticState, device: torch.device) -> torch.Generator | None:
    return None if sentence.seed is None else torch.Generator(device=device).manual_seed(sentence.seed)


def longest_sentence(job: SpeechJob) -> int:
    return max(0 if codes is None else codes.numel() for codes in (row.semantic_ids for row in job.state.sentences))


def leading_silence_samples(samples: np.ndarray, sample_rate: int) -> int:
    """Keep 50 ms before the first active 10 ms frame of the first sentence."""
    frame_samples = sample_rate // 100
    frame_count = samples.size // frame_samples
    if frame_count <= 5:
        return 0
    else:
        frames = samples[: frame_count * frame_samples].reshape(frame_count, frame_samples)
    full_scale = 32767.0 if samples.dtype == np.int16 else 1.0
    power = np.einsum("ij,ij->i", frames, frames, dtype=np.float32) / frame_samples
    # note (XXXXRT666): cap the relative threshold at -50 dBFS and protect brief peaks that frame averaging could hide.
    threshold = min(power.max() * 0.001, full_scale**2 * 1e-5)
    active = (power > threshold) | (np.abs(frames).max(axis=1) > full_scale * 0.01)
    return max(0, int(active.argmax()) - 5) * frame_samples


def pcm16_samples(waveform: torch.Tensor) -> torch.Tensor:
    return waveform.float().clamp(-1, 1).mul_(32767).to(torch.int16)


class HostAudioCopy:
    """Bring a batch's audio to the host with one non-blocking copy and one wait.

    A pageable copy per request holds the CUDA driver until its decode finishes, which stalls the other threads' launches. The returned array is a view the next call overwrites.
    """

    def __init__(self) -> None:
        self.buffer: torch.Tensor | None = None
        self.copied = torch.cuda.Event()

    @torch.inference_mode()
    def __call__(self, samples: torch.Tensor) -> np.ndarray:
        if self.buffer is None or self.buffer.numel() < samples.numel():
            self.buffer = torch.empty(1 << (samples.numel() - 1).bit_length(), dtype=torch.int16, pin_memory=True)
        else:
            pass
        host = self.buffer[: samples.numel()]
        host.copy_(samples, non_blocking=True)
        self.copied.record()
        self.copied.synchronize()
        return host.numpy()


class VocoderRequest:
    """Allocate a request's token budget in text order before assigning its sentences to batches."""

    def __init__(self, job: SpeechJob, device: torch.device, *, end_sentence: int | None = None) -> None:
        state = job.state
        self.job = job
        self.state = state
        token_limit = state.max_new_tokens
        progress = state.stream or SentenceStream()
        self.finish_reason = progress.finish_reason
        self.prompt_tokens = progress.prompt_tokens
        self.rows: list[VocoderSentence] = []
        reference = voice_reference(state, device)
        remaining = token_limit - progress.completion_tokens
        for sentence in state.sentences[progress.consumed_sentences : end_sentence]:
            codes = sentence.semantic_ids
            assert codes is not None
            self.prompt_tokens += sentence.phone_ids.numel() + sentence.prompt_semantic_ids.numel()
            if sentence.finish_reason == "length" or codes.numel() > remaining:
                self.finish_reason = "length"
            else:
                pass
            codes = codes[:remaining]
            if not codes.numel():
                continue
            else:
                pass
            remaining -= codes.numel()
            self.rows.append(
                VocoderSentence(
                    semantic_ids=codes,
                    phone_ids=sentence.phone_ids[state.prompt_phone_count :],
                    reference=reference,
                    generator=noise_generator(sentence, device),
                )
            )
        self.completion_tokens = token_limit - remaining
        if end_sentence is not None:
            progress.consumed_sentences = end_sentence
            progress.prompt_tokens = self.prompt_tokens
            progress.completion_tokens = self.completion_tokens
            progress.finish_reason = self.finish_reason
        else:
            pass

    def take_waveforms(self) -> list[torch.Tensor] | None:
        """This request's decoded sentences in text order; None when the stream already sent them."""
        stream = self.state.stream
        if stream is not None and stream.emit_chunks:
            return None
        else:
            waveforms = list(stream.waveforms) if stream is not None else []
        if stream is not None:
            stream.waveforms.clear()
        else:
            pass
        for row in self.rows:
            assert row.waveform is not None
            waveforms.append(row.waveform)
        return waveforms

    def finish(self) -> None:
        self.job.sink.finish(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            finish_reason=self.finish_reason,
        )


def host_pcm16(waveforms: list[list[torch.Tensor]], host_copy: HostAudioCopy | None) -> list[tuple[np.ndarray, int]]:
    """Each request's PCM16 samples and its first sentence's sample count; one cast and one host copy serve the batch."""
    counts = [sum(sentence.numel() for sentence in sentences) for sentences in waveforms]
    if not any(counts):
        return [(np.zeros(0, dtype=np.int16), 0) for _ in waveforms]
    else:
        flat = pcm16_samples(torch.cat([sentence.reshape(-1) for sentences in waveforms for sentence in sentences]))
    host = host_copy(flat) if host_copy is not None and flat.is_cuda else flat.cpu().numpy()
    results = []
    offset = 0
    for sentences, count in zip(waveforms, counts, strict=True):
        # note (XXXXRT666): the next batch overwrites the pinned buffer.
        results.append((host[offset : offset + count].copy(), sentences[0].numel() if sentences else 0))
        offset += count
    return results


def load_sovits_config(checkpoint: Path) -> SoVITSConfig | SoVITSV5Config:
    """The hyperparameters in sovits/config.json: the VITS decoder's for the v2 family, the flow model's for V5."""
    config = json.loads((checkpoint / "sovits" / "config.json").read_text(encoding="utf-8"))
    if config["version"] in ("v5dev", "v5turbo"):
        return SoVITSV5Config(**config)
    else:
        return SoVITSConfig(**config)


# note (XXXXRT666): with this many full batches waiting for the vocoder, the text-to-semantic engine rests.
BACKLOG_BATCHES = 3
# note (XXXXRT666): a batch picks similar lengths from this many batches of waiting requests. Looking further raised V5turbo another 5% at 128 concurrent requests (H200), but its p95 latency by 30%.
MATCHED_BATCHES = 2

# note (XXXXRT666): a continue message carries the unfinished batch's generator and its jobs back through the queue.
VocoderMessage = (
    tuple[Literal["complete", "prefix", "head"], SpeechJob]
    | tuple[Literal["continue"], tuple[Iterator[list[VocoderRequest] | None], list[SpeechJob]]]
)


class Vocoder:
    """The SoVITS synthesizer, its batch size and decode defaults, and a worker thread that serves finished sentences."""

    def __init__(
        self,
        checkpoint: Path,
        sovits_config: SoVITSConfig | SoVITSV5Config,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_batch_size: int | None,
        block_cache: BlockCacheMode,
        block_cache_threshold: float | None,
        block_cache_warmup_steps: int | None,
        block_cache_downsample: int,
        cuda_graphs: bool = True,
    ) -> None:
        self.device = device
        use_v5dev_graphs = sovits_config.version == "v5dev" and supports_v5_block_graphs(device, dtype)
        if use_v5dev_graphs:
            self.default_flow_steps: int | None = CUDA_V5DEV_FLOW_STEPS
            default_threshold = CUDA_V5DEV_CACHE_THRESHOLD
            default_warmup_steps = CUDA_V5DEV_CACHE_WARMUP_STEPS
            if block_cache == "auto":
                block_cache = "f1"
            else:
                pass
        else:
            self.default_flow_steps = DEFAULT_FLOW_STEPS.get(sovits_config.version)
            default_threshold = DEFAULT_BLOCK_CACHE_THRESHOLD
            default_warmup_steps = DEFAULT_BLOCK_CACHE_WARMUP_STEPS
        self.block_cache_config = BlockCacheConfig(
            mode=block_cache,
            threshold=default_threshold if block_cache_threshold is None else block_cache_threshold,
            warmup_steps=(default_warmup_steps if block_cache_warmup_steps is None else block_cache_warmup_steps),
            downsample=block_cache_downsample,
        )
        self.use_cuda_batches = device.type == "cuda" and current_platform.is_cuda()
        if max_batch_size is not None:
            self.batch_size = max_batch_size
        elif self.use_cuda_batches:
            self.batch_size = CUDA_SENTENCE_BATCH_SIZES.get(sovits_config.version, DEFAULT_SENTENCE_BATCH_SIZE)
            if torch.cuda.get_device_properties(device).total_memory < SMALL_GPU_MEMORY:
                self.batch_size //= SMALL_GPU_BATCH_DIVISOR
            else:
                pass
        else:
            self.batch_size = DEFAULT_SENTENCE_BATCH_SIZE
        if self.use_cuda_batches:
            # note (XXXXRT666): run vocoder kernels and host audio copies on their own stream so the decoder's steps are not stalled by vocoder syncs.
            self.stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
            self.stream.wait_stream(torch.cuda.current_stream(device))
        else:
            self.stream = None
        with self.stream_context():
            if isinstance(sovits_config, SoVITSV5Config):
                self.synthesizer: SoVITSSynthesizer | SoVITSV5Synthesizer = SoVITSV5Synthesizer.from_directory(
                    checkpoint,
                    sovits_config,
                    device=device,
                    dtype=dtype,
                    max_batch_size=self.batch_size,
                    guidance_rate=DEFAULT_GUIDANCE_RATES[sovits_config.version],
                    block_cache_config=self.block_cache_config,
                )
            else:
                self.synthesizer = SoVITSSynthesizer.from_directory(
                    checkpoint,
                    sovits_config,
                    device=device,
                    dtype=dtype,
                    max_batch_size=self.batch_size,
                    cuda_graphs=cuda_graphs,
                )
            if self.stream is not None:
                self.stream.synchronize()
            else:
                pass
        # note (XXXXRT666): loading frees float32 staging copies of the weights; hand their cached blocks back to the other models on the GPU
        if self.use_cuda_batches:
            torch.cuda.empty_cache()
        else:
            pass
        self.host_copy = HostAudioCopy() if self.use_cuda_batches else None
        self.sample_rate = self.synthesizer.sample_rate
        self.inbox: queue.SimpleQueue[VocoderMessage | None] = queue.SimpleQueue()
        self.pending: deque[VocoderMessage | None] = deque()
        self.on_batch: Callable[[], None] = lambda: None
        self.is_working = False
        # note (XXXXRT666): nothing is known before the first stream, which therefore comes sentence by sentence.
        self.longest_wait = math.inf
        self.waits: deque[float] = deque(maxlen=HEAD_WAITS)
        self.thread = threading.Thread(target=self.loop, name="vocoder", daemon=True)

    def stream_context(self) -> torch.cuda.StreamContext | nullcontext[None]:
        return torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.inbox.put(None)
        self.thread.join()

    def is_backlogged(self) -> bool:
        """Whether enough requests wait to fill the next batches."""
        return self.use_cuda_batches and self.inbox.qsize() + len(self.pending) >= BACKLOG_BATCHES * self.batch_size

    def is_idle(self) -> bool:
        return not self.is_working and self.inbox.empty() and not self.pending

    def rest_seconds(self, state: GPTSoVITSState) -> float:
        """How long the rest of a stream's first sentence may take after its head, by the waits of recent streams."""
        phones = state.sentences[0].phone_ids.numel() - state.prompt_phone_count
        return self.longest_wait * phones * HEAD_MARGIN

    def submit_head(self, job: SpeechJob) -> None:
        """The stream holds the first semantic ids of its first sentence, which still decodes."""
        self.inbox.put(("head", job))

    def submit_complete(self, job: SpeechJob) -> None:
        """All sentences of the request have their semantic ids."""
        self.inbox.put(("complete", job))

    def submit_prefix(self, job: SpeechJob) -> None:
        """More leading sentences of a streamed or pipelined request are ready."""
        self.inbox.put(("prefix", job))

    def decode_head(self, job: SpeechJob) -> Iterator[list[VocoderRequest] | None]:
        """Send the first audio of a stream from the head of its first sentence, and leave the head for the batch that decodes the rest. A head with too little speech in it is dropped, and the sentence comes whole."""
        state = job.state
        stream = state.stream
        assert stream is not None and stream.head_semantic_ids is not None
        codes = stream.head_semantic_ids
        phones = state.sentences[0].phone_ids[state.prompt_phone_count :]
        reference = voice_reference(state, self.device)
        generator = noise_generator(state.sentences[0], self.device)
        synthesizer = self.synthesizer
        with self.stream_context(), torch.inference_mode():
            if self.stream is not None:
                assert state.stream_event is not None
                self.stream.wait_event(state.stream_event)
                codes.record_stream(self.stream)
            else:
                pass
            if isinstance(synthesizer, SoVITSV5Synthesizer):
                flow_steps = state.flow_steps or self.default_flow_steps
                assert flow_steps is not None and state.guidance_rate is not None
                waveform, head = synthesizer.decode_head(
                    codes,
                    phones,
                    reference,
                    flow_steps=flow_steps,
                    guidance_rate=state.guidance_rate,
                    generator=generator,
                    block_cache_config=self.block_cache_config,
                )
            else:
                assert state.noise_scale is not None
                waveform, head = synthesizer.decode_head(
                    codes, phones, reference, noise_scale=state.noise_scale, generator=generator
                )
            samples = self.stream_samples(stream, [waveform])
        if samples.size >= self.rest_seconds(state) * self.sample_rate:
            stream.head = head
            stream.has_emitted_audio = True
            job.sink.audio(samples, self.sample_rate)
        else:
            pass
        stream.head_time = time.perf_counter()
        yield []

    def stream_samples(self, stream: SentenceStream, waveforms: list[torch.Tensor]) -> np.ndarray:
        """The next audio of a stream, without the silence that its first audio starts with."""
        ((samples, first),) = host_pcm16([waveforms], self.host_copy)
        if samples.size and not stream.has_emitted_audio:
            return samples[leading_silence_samples(samples[:first], self.sample_rate) :]
        else:
            return samples

    def batches(self, jobs: list[SpeechJob], *, prefix: bool = False) -> Iterator[list[VocoderRequest] | None]:
        """Decode the jobs in batches of sentences, yielding None between batches so other work can run, then the finished requests."""
        state = jobs[0].state
        device = self.device
        if prefix:
            # note (XXXXRT666): streaming requests play sentence one immediately; pipelined non-streaming requests always decode full batches.
            assert state.stream is not None
            count = self.batch_size if (state.stream.consumed_sentences or not state.stream.emit_chunks) else 1
            end_sentence = min(state.ready_sentences, state.stream.consumed_sentences + count)
            requests = [VocoderRequest(jobs[0], device, end_sentence=end_sentence)]
        else:
            requests = [VocoderRequest(job, device) for job in jobs]
        if state.stream is not None:
            head, state.stream.head = state.stream.head, None
        else:
            head = None
        flow_steps = state.flow_steps or self.default_flow_steps
        sentences = [row for request in requests for row in request.rows]
        batch_starts = range(0, len(sentences), self.batch_size)
        if self.use_cuda_batches and state.stream is None and len(sentences) > self.batch_size:
            # note (XXXXRT666): keep the longest rows in the partial batch and run it first so smaller batches can reuse large allocations.
            sentences.sort(key=lambda row: row.semantic_ids.numel())
            batch_starts = batch_starts[::-1]
        else:
            pass
        if self.stream is not None:
            for request in requests:
                if request.state.stream_event is not None:
                    self.stream.wait_event(request.state.stream_event)
                else:
                    pass
        else:
            pass
        synthesizer = self.synthesizer
        for index, start in enumerate(batch_starts):
            if index and self.use_cuda_batches:
                yield None
            else:
                pass
            batch = sentences[start : start + self.batch_size]
            semantic_ids = [row.semantic_ids for row in batch]
            with self.stream_context(), torch.inference_mode():
                if self.stream is not None:
                    for codes in semantic_ids:
                        if codes.is_cuda:
                            codes.record_stream(self.stream)
                        else:
                            pass
                else:
                    pass
                if isinstance(synthesizer, SoVITSV5Synthesizer):
                    assert flow_steps is not None and state.guidance_rate is not None
                    decoded = synthesizer.decode(
                        semantic_ids,
                        [row.phone_ids for row in batch],
                        [row.reference for row in batch],
                        speed=state.speed,
                        flow_steps=flow_steps,
                        guidance_rate=state.guidance_rate,
                        generators=[row.generator for row in batch],
                        block_cache_config=self.block_cache_config,
                        head=head,
                    )
                else:
                    assert state.noise_scale is not None
                    decoded = synthesizer.decode(
                        semantic_ids,
                        [row.phone_ids for row in batch],
                        [row.reference for row in batch],
                        speed=state.speed,
                        noise_scale=state.noise_scale,
                        generators=[row.generator for row in batch],
                        head=head,
                    )
                if state.stream is not None and state.stream.emit_chunks:
                    request = requests[0]
                    samples = self.stream_samples(state.stream, decoded)
                    state.stream.has_emitted_audio = state.stream.has_emitted_audio or samples.size > 0
                    request.job.sink.audio(samples, self.sample_rate)
                    if state.stream.head_time is not None:
                        phones = state.sentences[0].phone_ids.numel() - state.prompt_phone_count
                        self.waits.append((time.perf_counter() - state.stream.head_time) / phones)
                        self.longest_wait = max(self.waits)
                        state.stream.head_time = None
                    else:
                        pass
                    # note (XXXXRT666): the CPU frontend holds the GIL for the rest of the document, so it waits until the first audio has been written out.
                    resume = state.resume_frontend
                    state.resume_frontend = None
                    if resume is not None:
                        request.job.sink.after_audio_sent(resume)
                    else:
                        pass
                elif state.stream is not None and prefix:
                    state.stream.waveforms.extend(decoded)
                else:
                    for row, waveform in zip(batch, decoded, strict=True):
                        row.waveform = waveform
        if prefix:
            yield []
        else:
            with self.stream_context():
                waveforms = [request.take_waveforms() for request in requests]
                audios = host_pcm16([waves for waves in waveforms if waves is not None], self.host_copy)
            audio_iter = iter(audios)
            for request, waves in zip(requests, waveforms, strict=True):
                if waves is not None:
                    samples, first = next(audio_iter)
                    silence = leading_silence_samples(samples[:first], self.sample_rate)
                    request.job.sink.audio(samples[silence:], self.sample_rate)
                else:
                    pass
                request.finish()
            yield requests

    def next_message(self) -> VocoderMessage | None:
        self.is_working = False
        message = self.pending.popleft() if self.pending else self.inbox.get()
        self.is_working = True
        return message

    def collect(self, first: SpeechJob) -> list[SpeechJob]:
        """Batch the oldest request with the compatible ones whose sentences are closest in length, so that little of the batch is padding."""
        batch = [first]
        remaining = self.batch_size - len(first.state.sentences)
        if remaining <= 0 or first.state.vocoder_reference_key is None or first.state.stream is not None:
            return batch
        else:
            pass
        while not self.inbox.empty():
            self.pending.append(self.inbox.get())
        candidates: list[SpeechJob] = []
        for message in self.pending:
            if message is None or message[0] != "complete" or len(candidates) == MATCHED_BATCHES * self.batch_size:
                break
            else:
                candidate = message[1]
                assert isinstance(candidate, SpeechJob)
            if (
                not candidate.sink.cancelled
                and candidate.state.stream is None
                and len(candidate.state.sentences) <= remaining
                and first.state.can_decode_with(candidate.state, self.default_flow_steps)
            ):
                candidates.append(candidate)
            else:
                pass
        length = longest_sentence(first)
        candidates.sort(key=lambda candidate: abs(longest_sentence(candidate) - length))
        for candidate in candidates:
            if len(candidate.state.sentences) <= remaining:
                batch.append(candidate)
                remaining -= len(candidate.state.sentences)
            else:
                pass
        taken = set(batch)
        self.pending = deque(
            message
            for message in self.pending
            if message is None or message[0] != "complete" or message[1] not in taken
        )
        return batch

    def loop(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        else:
            pass
        while (message := self.next_message()) is not None:
            if message[0] == "continue":
                work, jobs = message[1]
            else:
                kind, job = message
                if job.sink.cancelled:
                    if job.state.stream is not None:
                        job.state.stream.waveforms.clear()
                    else:
                        pass
                    self.on_batch()
                    continue
                elif kind == "head":
                    jobs = [job]
                    work = self.decode_head(job)
                elif kind == "prefix":
                    jobs = [job]
                    work = self.batches(jobs, prefix=True)
                else:
                    jobs = self.collect(job)
                    work = self.batches(jobs)
            self.on_batch()
            try:
                result = next(work)
            except Exception as error:
                logger.exception("Vocoder batch failed")
                for job in jobs:
                    if job.state.stream is not None:
                        job.state.stream.waveforms.clear()
                    else:
                        pass
                    job.sink.fail(error)
                continue
            if result is None:
                # note (XXXXRT666): only one queue entry owns the unfinished batch, so other work can run between its sentence batches.
                self.inbox.put(("continue", (work, jobs)))
            else:
                pass
