# SPDX-License-Identifier: Apache-2.0
"""Run the single-GPU Mini-GPT-SoVITS HTTP benchmarks against a fresh server per case."""

import argparse
import asyncio
import itertools
import json
import os
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from urllib.request import urlopen

import aiohttp
from workload import NEW_128_COUNT, NEW_COUNTS, WARMUP_COUNT, Sample, documents, samples


LEVELS = (1, 8, 16, 32, 64, 128)
CASES = ("wav", "stream", "new", "new128", "long")
WARMUP_SECONDS = 5
WINDOW_SECONDS = 25
DOCUMENT_REPEATS = {"short": 8, "1k": 3, "10k": 2}


@dataclass
class Request:
    sample_id: str
    start: float
    first: float
    end: float
    audio_bytes: int
    sample_rate: int


async def synthesize(http: aiohttp.ClientSession, sample: Sample, wav: bool, begin: float) -> Request:
    body: dict[str, str | bool | int] = {
        "input": sample.text,
        "ref_audio": sample.reference,
        "ref_text": sample.transcript,
        "language": "Chinese",
    }
    if wav:
        body.update(response_format="wav")
    else:
        body.update(response_format="pcm", stream=True, stream_format="audio")
    if sample.seed is not None:
        body["seed"] = sample.seed
    size = 0
    first = None
    start = time.perf_counter()
    async with http.post("/v1/audio/speech", json=body) as response:
        rate = int(response.headers["X-Sample-Rate"])
        if response.content_type != ("audio/wav" if wav else "audio/pcm") or rate not in (32000, 48000):
            raise ValueError(f"Unexpected audio format: {response.content_type}, {rate} Hz")
        if wav:
            header = await response.content.readexactly(44)
            if header[:4] != b"RIFF" or header[8:12] != b"WAVE" or int.from_bytes(header[24:28], "little") != rate:
                raise ValueError("Invalid WAV header")
        async for chunk in response.content.iter_any():
            if first is None and chunk:
                first = time.perf_counter()
            size += len(chunk)
    end = time.perf_counter()
    if first is None or not size or size % 2:
        raise ValueError(f"Invalid PCM length: {size}")
    if wav and size != int.from_bytes(header[40:], "little"):
        raise ValueError("Incomplete WAV response")
    return Request(sample.sample_id, start - begin, first - begin, end - begin, size, rate)


async def measure(
    http: aiohttp.ClientSession,
    inputs: list[Sample],
    concurrency: int,
    path: Path,
    *,
    wav: bool = False,
    timed: bool = False,
) -> None:
    indices = itertools.count() if timed else iter(range(len(inputs)))
    records = []

    async def worker() -> None:
        for index in indices:
            if timed and time.perf_counter() >= deadline:
                return
            sample = inputs[index % len(inputs)]
            records.append(await synthesize(http, sample, wav, begin))

    begin = time.perf_counter()
    deadline = begin + WARMUP_SECONDS + WINDOW_SECONDS
    async with asyncio.TaskGroup() as group:
        for _ in range(concurrency):
            group.create_task(worker())
    elapsed = time.perf_counter() - begin
    if timed:
        selected = [r for r in records if WARMUP_SECONDS <= r.end < WARMUP_SECONDS + WINDOW_SECONDS]
        wall = WINDOW_SECONDS
    else:
        selected = records
        wall = elapsed
    if not selected:
        raise RuntimeError(f"No completions in {path.name}")
    with path.open("x") as output:
        print(json.dumps(dict(wall=wall, elapsed=elapsed, concurrency=concurrency, timed=timed)), file=output)
        for record in records:
            print(json.dumps(asdict(record)), file=output)
    audio = sum(r.audio_bytes / (2 * r.sample_rate) for r in selected)
    print(f"{path}: {len(selected)} requests, {audio / wall:.1f}x", flush=True)


async def run_case(case: str, inputs: list[Sample], url: str, output: Path) -> None:
    async with aiohttp.ClientSession(
        url, connector=aiohttp.TCPConnector(limit=0), raise_for_status=True, timeout=aiohttp.ClientTimeout(total=600)
    ) as http:
        if case in ("wav", "stream"):
            for concurrency in LEVELS:
                await measure(http, inputs, concurrency, output / f"{concurrency}.jsonl", wav=case == "wav", timed=True)
        elif case in ("new", "new128"):
            await measure(http, inputs[:WARMUP_COUNT], 4, output / "warmup.jsonl")
            offset = WARMUP_COUNT
            counts = NEW_COUNTS if case == "new" else {128: NEW_128_COUNT}
            for concurrency, count in counts.items():
                await measure(http, inputs[offset : offset + count], concurrency, output / f"{concurrency}.jsonl")
                offset += count
        else:
            prompts = {
                name: replace(inputs[0], text=text, seed=11, sample_id=name) for name, text in documents().items()
            }
            await measure(http, [prompts["short"], prompts["1k"]], 1, output / "warmup.jsonl")
            for name, count in DOCUMENT_REPEATS.items():
                await measure(http, [prompts[name]] * count, 1, output / f"{name}.jsonl")


def stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def server(args: argparse.Namespace, case: str, output: Path) -> Iterator[str]:
    address = ("127.0.0.1", args.port)
    url = f"http://{address[0]}:{address[1]}"
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(address)
    smi = ["nvidia-smi", "-i", args.gpu, "--format=csv,noheader,nounits"]
    if subprocess.check_output([*smi, "--query-compute-apps=pid"]).strip():
        raise RuntimeError(f"GPU {args.gpu} is in use")
    uuid = subprocess.check_output([*smi, "--query-gpu=uuid"], text=True).strip()
    command = [
        args.server,
        "--model",
        args.model,
        "--host",
        address[0],
        "--port",
        str(args.port),
        "--log-level",
        "warning",
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    if case == "long":
        command.extend(["--max-rows", "128"])
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    with (output / "memory.csv").open("x") as memory, (output / "server.log").open("x") as log:
        monitor = subprocess.Popen([*smi, "--query-gpu=memory.used", "--loop-ms=100"], stdout=memory)
        try:
            start = time.perf_counter()
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                while True:
                    if process.poll() is not None or time.perf_counter() - start > 600:
                        raise RuntimeError(f"Server did not start, see {output / 'server.log'}")
                    try:
                        with urlopen(url + "/health", timeout=1):
                            break
                    except OSError:
                        time.sleep(0.1)
                ready = time.perf_counter() - start
                print(f"{args.model} {output.name} ready in {ready:.2f} s", flush=True)
                yield url
            finally:
                stop(process)
        finally:
            stop(monitor)
    peak = max(int(n) for n in (output / "memory.csv").read_text().splitlines() if n.isdigit())
    metadata = dict(model=args.model, gpu=uuid, case=case, startup_s=ready, peak_mib=peak)
    (output / "done.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu", required=True, help="Single idle physical GPU index or UUID from nvidia-smi")
    parser.add_argument("--data", type=Path, required=True, help="Directory containing zh/ and ref.wav")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="mini-gpt-sovits")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    args = parser.parse_args()
    for case in args.cases:
        new = case in ("new", "new128")
        inputs = samples(args.data, new)
        for repeat in range(1, 3 if new else 2):
            output = args.output / (f"{case}-{repeat}" if new else case)
            output.mkdir(parents=True)
            with server(args, case, output) as url:
                asyncio.run(run_case(case, inputs, url, output))


if __name__ == "__main__":
    main()
