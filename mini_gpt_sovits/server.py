# SPDX-License-Identifier: Apache-2.0
"""OpenAI-style speech endpoint: POST /v1/audio/speech returns 16-bit mono WAV or PCM, whole or streamed."""

from __future__ import annotations

import argparse
import asyncio
import base64
import gc
import json
import logging
import struct
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from dataclasses import fields
from typing import Any, Literal

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from mini_gpt_sovits import webui
from mini_gpt_sovits.checkpoint import add_hub_argument
from mini_gpt_sovits.pipeline import Pipeline, PipelineOptions
from mini_gpt_sovits.preprocess import RequestError


logger = logging.getLogger(__name__)

# note (XXXXRT666): finished streams keep their outcome this long for GET /v1/audio/speech/{id}
OUTCOME_SECONDS = 600
MAX_OUTCOMES = 4096
WARMUP_TONE_HZ = 220.0
WARMUP_SAMPLE_RATE = 16000
# note (XXXXRT666): PyTorch opens a thread for every CPU it sees, in a container often the whole host's: 255 threads on a quota of 17.5 CPUs took 115 s to start, 2 or 16 threads 13 s.
MAX_CPU_THREADS = 8

SinkEvent = (
    tuple[Literal["audio"], np.ndarray]
    | tuple[Literal["done"], dict[str, Any]]
    | tuple[Literal["error"], BaseException]
)
# note (XXXXRT666): a sent entry runs its callback on the event loop and never reaches the reader.
QueuedEvent = SinkEvent | tuple[Literal["sent"], Callable[[], None]]


class AsyncSink:
    """Carries one request's audio and outcome from the vocoder thread to the event loop."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.events: asyncio.Queue[QueuedEvent] = asyncio.Queue()
        self.cancelled = False

    def put(self, event: QueuedEvent) -> None:
        self.loop.call_soon_threadsafe(self.events.put_nowait, event)

    def audio(self, samples: np.ndarray, sample_rate: int) -> None:
        del sample_rate
        self.put(("audio", samples))

    def finish(self, *, prompt_tokens: int, completion_tokens: int, finish_reason: str) -> None:
        self.put(
            (
                "done",
                {
                    "finish_reason": finish_reason,
                    "usage": {
                        "input_tokens": prompt_tokens,
                        "output_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                },
            )
        )

    def fail(self, error: BaseException) -> None:
        self.put(("error", error))

    def after_audio_sent(self, callback: Callable[[], None]) -> None:
        # note (XXXXRT666): the event loop reaches this entry only after the response has written the audio queued before it.
        self.put(("sent", callback))

    async def next_event(self) -> SinkEvent:
        """The next audio, outcome or error; deferred callbacks run as they are reached."""
        while True:
            event = await self.events.get()
            if event[0] == "sent":
                event[1]()
            else:
                return event


def wav_header(sample_rate: int, data_bytes: int) -> bytes:
    """A 44-byte PCM16 mono header; 0xFFFFFFFF sizes mark a stream of unknown length."""
    riff = 0xFFFFFFFF if data_bytes == 0xFFFFFFFF else 36 + data_bytes
    return (
        b"RIFF"
        + struct.pack("<I", riff)
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16)
        + b"data"
        + struct.pack("<I", data_bytes)
    )


def error_response(error: BaseException) -> JSONResponse:
    status = 400 if isinstance(error, ValueError) else 500
    return JSONResponse({"error": {"message": str(error)}}, status_code=status)


def warmup_body() -> dict[str, object]:
    """A short request with a synthetic three-second reference, which runs every stage once before the server reports ready."""
    times = np.arange(3 * WARMUP_SAMPLE_RATE) / WARMUP_SAMPLE_RATE
    tone = (6553 * np.sin(2 * np.pi * WARMUP_TONE_HZ * times)).astype("<i2").tobytes()
    wav = wav_header(WARMUP_SAMPLE_RATE, len(tone)) + tone
    return {
        "input": "服务正在准备播放声音。",
        "language": "Chinese",
        "ref_audio": "data:audio/wav;base64," + base64.b64encode(wav).decode(),
        "ref_text": "一段提示音。",
        # note (XXXXRT666): 8 tokens give V2 16 frames, below the 32-frame graph cutoff. This warms the Triton kernels for clipped tails.
        "max_new_tokens": 8,
        "seed": 0,
    }


def create_app(pipeline: Pipeline) -> FastAPI:
    app = FastAPI(title="Mini-GPT-SoVITS")
    outcomes: OrderedDict[str, tuple[float, dict[str, object]]] = OrderedDict()
    ready = asyncio.Event()

    def remember(speech_id: str, outcome: dict[str, object]) -> None:
        now = time.monotonic()
        outcomes[speech_id] = (now, outcome)
        while outcomes and (len(outcomes) > MAX_OUTCOMES or next(iter(outcomes.values()))[0] < now - OUTCOME_SECONDS):
            outcomes.popitem(last=False)

    async def run_warmup() -> None:
        sink = AsyncSink(asyncio.get_running_loop())
        pipeline.submit(warmup_body(), sink)
        while True:
            event = await sink.next_event()
            if event[0] == "error":
                raise RuntimeError("warmup request failed") from event[1]
            elif event[0] == "done":
                break
            else:
                pass
        # note (XXXXRT666): the models, graphs and compiled code are long-lived; freezing them keeps the cyclic collector off them while requests run.
        gc.collect()
        gc.freeze()
        ready.set()
        logger.info("Mini-GPT-SoVITS is ready (%d objects frozen)", gc.get_freeze_count())

    @app.on_event("startup")
    async def startup() -> None:
        pipeline.start()
        await run_warmup()

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200 if ready.is_set() and pipeline.engine.failure is None else 503)

    @app.get("/v1/audio/speech/{speech_id}")
    async def speech_outcome(speech_id: str) -> JSONResponse:
        entry = outcomes.get(speech_id)
        if entry is None:
            return JSONResponse({"error": {"message": "unknown speech id"}}, status_code=404)
        else:
            return JSONResponse(entry[1])

    @app.post("/v1/audio/speech")
    async def speech(request: Request) -> Response:
        try:
            body = await request.json()
        except json.JSONDecodeError as error:
            return error_response(ValueError(f"invalid JSON: {error}"))
        if not isinstance(body, dict):
            return error_response(ValueError("the request body must be a JSON object"))
        else:
            response_format = body.get("response_format", "wav")
            stream = body.get("stream", False)
            stream_format = body.get("stream_format", "audio")
        if response_format not in ("wav", "pcm"):
            return error_response(ValueError("response_format must be wav or pcm"))
        elif stream and stream_format not in ("audio", "sse"):
            return error_response(ValueError("stream_format must be audio or sse"))
        else:
            sink = AsyncSink(asyncio.get_running_loop())
        try:
            speech_id = pipeline.submit(body, sink)
        except RequestError as error:
            return error_response(error)
        sample_rate = pipeline.sample_rate
        if not stream:
            chunks: list[np.ndarray] = []
            try:
                while True:
                    event = await sink.next_event()
                    if event[0] == "audio":
                        chunks.append(event[1])
                    elif event[0] == "error":
                        return error_response(event[1])
                    else:
                        outcome = event[1]
                        break
            except asyncio.CancelledError:
                sink.cancelled = True
                pipeline.abort(sink)
                raise
            samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)
            data = samples.astype("<i2", copy=False).tobytes()
            usage = outcome["usage"]
            headers = {
                "x-sample-rate": str(sample_rate),
                "x-finish-reason": outcome["finish_reason"],
                "x-speech-id": speech_id,
                **{f"x-{name.replace('_', '-')}": str(value) for name, value in usage.items()},
            }
            if response_format == "wav":
                data = wav_header(sample_rate, len(data)) + data
                media_type = "audio/wav"
            else:
                media_type = "audio/pcm"
            return Response(data, media_type=media_type, headers=headers)
        else:
            pass

        first = await sink.next_event()
        if first[0] == "error":
            return error_response(first[1])
        else:
            pass

        async def events() -> AsyncIterator[SinkEvent]:
            """The stream's events; a finished or failed stream leaves its outcome for GET /v1/audio/speech/{id}."""
            event: SinkEvent = first
            while True:
                if event[0] == "done":
                    remember(speech_id, event[1])
                elif event[0] == "error":
                    logger.error("Streamed request %s failed: %s", speech_id, event[1])
                    remember(speech_id, {"finish_reason": "error", "error": {"message": str(event[1])}})
                else:
                    pass
                yield event
                if event[0] != "audio":
                    return
                else:
                    event = await sink.next_event()

        async def audio_body() -> AsyncIterator[bytes]:
            if response_format == "wav":
                yield wav_header(sample_rate, 0xFFFFFFFF)
            else:
                pass
            async for event in events():
                if event[0] == "audio":
                    yield event[1].astype("<i2", copy=False).tobytes()
                else:
                    pass

        async def sse_body() -> AsyncIterator[bytes]:
            async for event in events():
                payload: dict[str, object]
                if event[0] == "audio":
                    payload = {
                        "type": "speech.audio.delta",
                        "audio": base64.b64encode(event[1].astype("<i2", copy=False).tobytes()).decode(),
                    }
                elif event[0] == "done":
                    payload = {"type": "speech.audio.done", **event[1]}
                else:
                    payload = {"type": "error", "error": {"message": str(event[1])}}
                yield f"data: {json.dumps(payload)}\n\n".encode()

        async def guarded(body_iterator: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
            try:
                async for chunk in body_iterator:
                    yield chunk
            except asyncio.CancelledError, GeneratorExit:
                sink.cancelled = True
                pipeline.abort(sink)
                raise

        headers = {
            "x-sample-rate": str(sample_rate),
            "x-channels": "1",
            "x-bit-depth": "16",
            "x-speech-id": speech_id,
        }
        if stream_format == "sse":
            return StreamingResponse(guarded(sse_body()), media_type="text/event-stream", headers=headers)
        else:
            return StreamingResponse(
                guarded(audio_body()),
                media_type="audio/wav" if response_format == "wav" else "audio/pcm",
                headers=headers,
            )

    return app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mini-gpt-sovits", description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="a Hub repository such as XXXXRT/GPT-SoVITS-v2ProPlus, or a local checkpoint directory",
    )
    add_hub_argument(parser)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--log-level", default="info")
    parser.add_argument("--webui", action="store_true", help="serve a page for trying the model at /")
    defaults = PipelineOptions()
    for field in fields(PipelineOptions):
        default = getattr(defaults, field.name)
        flag = "--" + field.name.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
        elif field.name in ("kv_cache_tokens", "vocoder_batch_size", "block_cache_warmup_steps"):
            parser.add_argument(flag, type=int, default=default)
        elif field.name == "block_cache_threshold":
            parser.add_argument(flag, type=float, default=default)
        else:
            parser.add_argument(flag, type=type(default), default=default)
    args = parser.parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    options = PipelineOptions(**{field.name: getattr(args, field.name) for field in fields(PipelineOptions)})
    torch.set_num_threads(min(torch.get_num_threads(), MAX_CPU_THREADS))
    pipeline = Pipeline(args.model, options, hub=args.hub)
    app = create_app(pipeline)
    if args.webui:
        webui.mount(app)
    else:
        pass
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
