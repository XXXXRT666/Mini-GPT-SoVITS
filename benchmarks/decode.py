# SPDX-License-Identifier: Apache-2.0
"""Time the prefill and the decoding of the GPT (text-to-semantic) model for one sentence, inside the engine that the server runs. Use the server's Python environment and an idle GPU."""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from threading import Event

import numpy as np
import torch
from workload import samples

from mini_gpt_sovits.pipeline import Pipeline, PipelineOptions
from mini_gpt_sovits.t2s.engine import PendingDraws, SentenceJob


TEXT = "清晨的阳光照进车厢，我们从海边出发，开始了这次漫长的旅行。"
WARMUP_REQUESTS = 5


class Sink:
    """Waits for the end of one request."""

    cancelled = False

    def __init__(self) -> None:
        self.done = Event()
        self.error: BaseException | None = None

    def audio(self, samples: np.ndarray, sample_rate: int) -> None:
        pass

    def finish(self, *, prompt_tokens: int, completion_tokens: int, finish_reason: str) -> None:
        self.done.set()

    def fail(self, error: BaseException) -> None:
        self.error = error
        self.done.set()

    def after_audio_sent(self, callback: Callable[[], None]) -> None:
        callback()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing zh/ and ref.wav")
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--max-rows", type=int, default=32)
    parser.add_argument("--kv-cache-tokens", type=int)
    parser.add_argument("--vocoder-batch-size", type=int, default=PipelineOptions.vocoder_batch_size)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    reference = samples(args.data, False)[0]
    options = PipelineOptions(
        device=args.device,
        max_rows=args.max_rows,
        kv_cache_tokens=args.kv_cache_tokens,
        vocoder_batch_size=args.vocoder_batch_size,
    )
    pipeline = Pipeline(args.model, options)
    engine = pipeline.engine
    submit, process = engine.submit, engine.process
    prompt_tokens, submitted = 0, 0.0
    rounds: list[tuple[float, int]] = []

    def timed_submit(jobs: list[SentenceJob], ready: torch.cuda.Event | None) -> None:
        nonlocal submitted
        if ready is not None:
            # The text and reference encoders must not count as prefill.
            ready.synchronize()
        submitted = time.perf_counter()
        submit(jobs)

    def timed_process(pending: PendingDraws) -> None:
        nonlocal prompt_tokens
        job = pending.jobs[0]
        before = len(job.outputs)
        process(pending)
        if len(job.outputs) > before:
            prompt_tokens = job.prompt_length
            rounds.append((time.perf_counter(), len(job.outputs)))

    engine.submit, engine.process = timed_submit, timed_process
    pipeline.start()
    tokens, prefill_times, step_times = [], [], []
    for index in range(WARMUP_REQUESTS + args.requests):
        rounds.clear()
        sink = Sink()
        body = {
            "input": TEXT,
            "ref_audio": reference.reference,
            "ref_text": reference.transcript,
            "split_sentences": False,
            "seed": index,
        }
        pipeline.submit(body, sink)
        sink.done.wait()
        if sink.error is not None:
            raise sink.error
        # The first round is the prefill, and the last may stop within its steps.
        (start, first), *_, (end, last), _ = rounds
        if index >= WARMUP_REQUESTS:
            tokens.append(last)
            prefill_times.append(start - submitted)
            step_times.append((end - start) / (last - first))
    pipeline.stop()
    prefill, step = statistics.median(prefill_times), statistics.median(step_times)
    result = {
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else args.device,
        "prompt_tokens": prompt_tokens,
        "prefill_tokens_per_s": round(prompt_tokens / prefill),
        "prefill_ms": round(prefill * 1e3, 2),
        "prefill_ms_range": [round(min(prefill_times) * 1e3, 2), round(max(prefill_times) * 1e3, 2)],
        "decoded_tokens": statistics.median(tokens),
        "decode_tokens_per_s": round(1 / step),
        "step_us": round(step * 1e6, 1),
        "step_us_range": [round(min(step_times) * 1e6, 1), round(max(step_times) * 1e6, 1)],
    }
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
