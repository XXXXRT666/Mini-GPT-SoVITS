# SPDX-License-Identifier: Apache-2.0
"""One process serves the whole model: a frontend thread (text, BERT, reference audio), the text-to-semantic engine thread and the vocoder thread, each on its own CUDA stream, handing work over with CUDA events."""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from collections.abc import Iterator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from operator import attrgetter

import torch

from mini_gpt_sovits.checkpoint import resolve_checkpoint
from mini_gpt_sovits.config import MAX_FRONTEND_REQUESTS
from mini_gpt_sovits.encoders.bert import ChineseBertEncoder
from mini_gpt_sovits.encoders.bert_graph import capture_bert_graphs
from mini_gpt_sovits.encoders.reference import ReferenceEncoder
from mini_gpt_sovits.frontend.g2pw import G2PWPredictor
from mini_gpt_sovits.frontend.text_frontend import TextFrontend
from mini_gpt_sovits.hf_config import GPTSoVITSConfig
from mini_gpt_sovits.platform import current_platform
from mini_gpt_sovits.preprocess import (
    REQUEST_ERROR_PREFIX,
    GPTSoVITSPreprocessor,
    GPTSoVITSRequest,
    RequestError,
    parse_request,
)
from mini_gpt_sovits.sovits.config import HEAD_REQUEST_LIMITS, HEAD_SECONDS, HEAD_TOKENS
from mini_gpt_sovits.sovits_v5.block_cache import BlockCacheMode
from mini_gpt_sovits.state import GPTSoVITSState, HandoffEvents, SentenceStream
from mini_gpt_sovits.t2s.engine import SentenceJob, TextToSemanticEngine
from mini_gpt_sovits.t2s.model import GPTSoVITSTextToSemanticModel
from mini_gpt_sovits.vocoder import AudioSink, SpeechJob, Vocoder, load_sovits_config


logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class PipelineOptions:
    """Serving settings; the defaults are the ones measured on H200 for 32 concurrent rows."""

    device: str = "cuda"
    # note (XXXXRT666): 32 rows of 1536 positions use about 2.25 GiB of FP16 KV cache.
    max_rows: int = 32
    context_length: int = 1536
    unsplit_context_length: int = 3072
    # note (XXXXRT666): None sizes the KV cache from max_rows and the free GPU memory.
    kv_cache_tokens: int | None = None
    max_sentence_tokens: int = 768
    cuda_graphs: bool = True
    reference_cache: bool = True
    vocoder_batch_size: int | None = None
    block_cache: BlockCacheMode = "auto"
    block_cache_threshold: float | None = None
    block_cache_warmup_steps: int | None = None
    block_cache_downsample: int = 4


@dataclass(eq=False)
class FrontendWork:
    request: GPTSoVITSRequest
    sink: AudioSink
    request_id: str
    work: Iterator[GPTSoVITSState] | None = None


class Pipeline:
    """Load every model of a GPT-SoVITS checkpoint and serve speech requests; submit is thread-safe."""

    def __init__(self, model_path: str, options: PipelineOptions | None = None, hub: str = "huggingface") -> None:
        options = options or PipelineOptions()
        self.options = options
        device = torch.device(options.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        else:
            pass
        self.device = device
        # note (XXXXRT666): the kernels and the captured graphs are float16 only.
        dtype = torch.float16
        checkpoint = resolve_checkpoint(model_path, hub)
        self.checkpoint = checkpoint
        sovits_config = load_sovits_config(checkpoint)
        self.sovits_version = sovits_config.version
        is_cuda = device.type == "cuda" and current_platform.is_cuda()
        if is_cuda:
            torch.cuda.set_device(device)
        else:
            pass

        g2pw = G2PWPredictor.from_directory(checkpoint / "g2pw", device=device, dtype=dtype)
        bert_encoder = ChineseBertEncoder.from_directory(checkpoint / "bert", device=device, dtype=dtype)
        reference_encoder = ReferenceEncoder.from_directory(
            checkpoint, sovits_config=sovits_config, device=device, dtype=dtype
        )
        self.preprocessor = GPTSoVITSPreprocessor(
            frontend=TextFrontend(asset_dir=checkpoint / "frontend", g2pw=g2pw),
            bert_encoder=bert_encoder,
            reference_encoder=reference_encoder,
            sovits_version=sovits_config.version,
            device=device,
            reference_cache=options.reference_cache,
        )
        stream = self.preprocessor.stream
        if stream is not None and options.cuda_graphs and is_cuda:
            # note (XXXXRT666): the single frontend thread consumes each replay before reusing the shared graph pool.
            pool = torch.cuda.graph_pool_handle()
            reference_encoder.capture_graphs(stream, pool)
            if bert_encoder.fast_encoder is not None:
                bert_encoder.fast_encoder.capture_graphs(stream, pool)
            else:
                bert_encoder.graphs = capture_bert_graphs(bert_encoder.model, stream, pool)
            if g2pw.model.fast_encoder is not None:
                g2pw.model.fast_encoder.capture_graphs(stream, pool)
            else:
                g2pw.model.graphs = capture_bert_graphs(g2pw.model.bert, stream, pool)
        else:
            pass

        config = GPTSoVITSConfig.from_pretrained(checkpoint)
        self.config = config
        positions = options.context_length, options.unsplit_context_length
        if max(positions) > config.max_position_embeddings:
            raise ValueError(
                f"context length {max(positions)} exceeds the checkpoint's {config.max_position_embeddings} positions"
            )
        else:
            pass
        model = GPTSoVITSTextToSemanticModel(config)
        model.load_checkpoint(checkpoint)
        model = model.to(device=device, dtype=dtype).eval()
        self.engine = TextToSemanticEngine(
            model,
            max_rows=options.max_rows,
            context_length=options.context_length,
            unsplit_context_length=options.unsplit_context_length,
            kv_cache_tokens=options.kv_cache_tokens,
            cuda_graphs=options.cuda_graphs,
        )
        self.vocoder = Vocoder(
            checkpoint,
            sovits_config,
            device=device,
            dtype=dtype,
            max_batch_size=options.vocoder_batch_size,
            cuda_graphs=options.cuda_graphs,
            block_cache=options.block_cache,
            block_cache_threshold=options.block_cache_threshold,
            block_cache_warmup_steps=options.block_cache_warmup_steps,
            block_cache_downsample=options.block_cache_downsample,
        )
        self.engine.is_backlogged = self.vocoder.is_backlogged
        self.vocoder.on_batch = self.engine.wake
        self.sample_rate = self.vocoder.sample_rate
        # note (XXXXRT666): sentences reach the vocoder in groups of its batch size while the rest of a document still decodes.
        self.prefix_rows = self.vocoder.batch_size if is_cuda else 0
        self.engine_events = HandoffEvents()
        self.frontend_events = HandoffEvents()
        self.frontend_inbox: queue.SimpleQueue[FrontendWork | None] = queue.SimpleQueue()
        self.frontend_thread = threading.Thread(target=self.frontend_loop, name="frontend", daemon=True)
        self.lock = threading.Lock()

    def start(self) -> None:
        self.frontend_thread.start()
        self.engine.start()
        self.vocoder.start()

    def stop(self) -> None:
        self.frontend_inbox.put(None)
        self.frontend_thread.join()
        self.engine.stop()
        self.vocoder.stop()

    def submit(self, body: Mapping[str, object], sink: AudioSink) -> str:
        """Validate the request (RequestError on a bad one) and queue it; audio and the outcome go to sink."""
        request = parse_request(body, self.sovits_version)
        request_id = uuid.uuid4().hex
        self.frontend_inbox.put(FrontendWork(request, sink, request_id))
        return request_id

    def abort(self, sink: AudioSink) -> None:
        """Drop a request whose client went away; its sink must already report cancelled."""
        self.engine.abort(sink)

    def frontend_loop(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        else:
            pass
        while (item := self.frontend_inbox.get()) is not None:
            waiting = [item]
            stopping = False
            while len(waiting) < MAX_FRONTEND_REQUESTS and not self.frontend_inbox.empty():
                following = self.frontend_inbox.get()
                if following is None:
                    stopping = True
                    break
                else:
                    waiting.append(following)
            # Only fresh requests of the same kind share encoding. A resumed document has its own iterator.
            for _, group in groupby(waiting, key=attrgetter("request.stream", "work")):
                self.prepare_waiting([work for work in group if not work.sink.cancelled])
            if stopping:
                break
            else:
                pass

    def prepare_waiting(self, waiting: list[FrontendWork]) -> None:
        """Bring each request to its next state for the engine."""
        stream = self.preprocessor.stream
        with nullcontext() if stream is None else torch.cuda.stream(stream), torch.inference_mode():
            fresh = [item for item in waiting if item.work is None]
            encoded = self.preprocessor.encode_waiting([item.request for item in fresh])
            for item, texts in zip(fresh, encoded, strict=True):
                item.work = self.preprocessor.prepare_batches(
                    item.request, stream_first=item.request.stream, encoded=texts
                )
            for item in waiting:
                assert item.work is not None
                try:
                    state = next(item.work)
                    ready = None if stream is None else self.frontend_events.record(stream)
                    self.enqueue(item, state, ready, first=item in fresh)
                except Exception as error:
                    if not isinstance(error, RequestError):
                        logger.exception("Frontend failed")
                    else:
                        pass
                    item.sink.fail(error)

    def enqueue(
        self,
        item: FrontendWork,
        state: GPTSoVITSState,
        ready: torch.cuda.Event | None,
        *,
        first: bool,
    ) -> None:
        """Turn the request's unfinished sentences into engine rows."""
        job = SpeechJob(request_id=item.request_id, state=state, sink=item.sink)
        if first and state.stream is not None:
            # note (XXXXRT666): the vocoder resumes the rest of a long streamed document after its first audio leaves.
            state.resume_frontend = partial(self.frontend_inbox.put, item)
        else:
            pass
        sentences = state.sentences[state.ready_sentences :]
        if self.prefix_rows and state.stream is None and len(sentences) > 1:
            if item.request.stream:
                state.stream = SentenceStream(emit_chunks=True)
            elif len(sentences) - 1 >= self.prefix_rows:
                # note (XXXXRT666): long non-streaming documents also pipeline full vocoder batches so decode and vocoder overlap on separate CUDA streams.
                state.stream = SentenceStream(emit_chunks=False)
            else:
                pass
        else:
            pass
        token_limit = min(state.max_new_tokens, self.config.max_semantic_tokens)
        if state.split_sentences:
            token_limit = min(token_limit, self.options.max_sentence_tokens)
            context_length = self.options.context_length
        else:
            context_length = self.options.unsplit_context_length
        jobs = []
        # note (XXXXRT666): a head lasts about a second, which an unsplit text can outlast. At another speed its frames would not fall on those of the whole sentence.
        has_head = first and item.request.stream and self.prefix_rows > 0 and state.split_sentences and state.speed == 1
        for index, sentence in enumerate(sentences):
            phone_count = sentence.phone_ids.shape[0]
            prompt_length = phone_count + sentence.prompt_semantic_ids.shape[0]
            if phone_count < 1:
                raise RequestError(f"{REQUEST_ERROR_PREFIX} the text has no phones")
            elif prompt_length + token_limit > context_length:
                raise RequestError(
                    f"{REQUEST_ERROR_PREFIX} {prompt_length} prompt tokens plus "
                    f"{token_limit} semantic tokens exceed the context length {context_length}"
                )
            else:
                jobs.append(
                    SentenceJob(
                        state=sentence,
                        max_new_tokens=token_limit,
                        group=item.sink,
                        holdable=(
                            len(sentences) == 1 and not item.request.stream and state.speaker_embedding is not None
                        ),
                        streaming=item.request.stream,
                        on_finished=partial(self.sentence_finished, job),
                        on_failed=item.sink.fail,
                        on_head=partial(self.head_decoded, job) if has_head and index == 0 else None,
                    )
                )
        self.engine.submit(jobs, ready)

    def head_decoded(self, job: SpeechJob, row: SentenceJob) -> None:
        """On the engine thread: let an idle vocoder make the first audio of a stream before the first sentence is complete."""
        requests = len({running.group for running in self.engine.running})
        if job.sink.cancelled or requests > HEAD_REQUEST_LIMITS[self.sovits_version] or not self.vocoder.is_idle():
            return
        else:
            state = job.state
        if state.stream is None:
            state.stream = SentenceStream(emit_chunks=True)
        else:
            pass
        state.stream.head_semantic_ids = self.engine.semantic_ids_on_device(row.outputs[:HEAD_TOKENS])
        assert self.engine.stream is not None
        state.stream_event = self.engine_events.record(self.engine.stream)
        state.stream.head_time = time.perf_counter()
        if self.vocoder.rest_seconds(state) <= HEAD_SECONDS:
            self.vocoder.submit_head(job)
        else:
            pass

    def sentence_finished(self, job: SpeechJob, row: SentenceJob) -> None:
        """On the engine thread: hand contiguous finished sentences to the vocoder."""
        del row
        if job.sink.cancelled:
            return
        else:
            state = job.state
            stream = state.stream
        while state.ready_sentences < len(state.sentences):
            if state.sentences[state.ready_sentences].semantic_ids is None:
                break
            else:
                state.ready_sentences += 1
        complete = state.ready_sentences == len(state.sentences) and state.resume_frontend is None
        should_notify = (
            stream is not None
            and state.ready_sentences > 0
            and (
                (stream.emit_chunks and not stream.notified_sentences)
                or (not complete and state.ready_sentences - stream.notified_sentences >= self.prefix_rows)
            )
        )
        if (should_notify or complete) and self.engine.stream is not None:
            state.stream_event = self.engine_events.record(self.engine.stream)
        else:
            pass
        if should_notify:
            assert stream is not None
            stream.notified_sentences = state.ready_sentences
            self.vocoder.submit_prefix(job)
        else:
            pass
        if complete:
            self.vocoder.submit_complete(job)
        else:
            pass
