# SPDX-License-Identifier: Apache-2.0
"""Check the request accounting without a GPU or model weights."""

import asyncio
import io
import json
import tempfile
import time
import unittest
import wave
from pathlib import Path

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
from benchmark import synthesize
from report import summarize
from workload import Sample


class TestBenchmark(unittest.TestCase):
    def test_wav_header_and_sample_rates(self) -> None:
        async def speech(request: web.Request) -> web.Response:
            wav = (await request.json())["response_format"] == "wav"
            rate = 32000 if wav else 48000
            data = bytes(2 * rate)
            if wav:
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as writer:
                    writer.setparams((1, 2, rate, 0, "NONE", ""))
                    writer.writeframes(data)
                data = buffer.getvalue()
            return web.Response(
                body=data, content_type="audio/wav" if wav else "audio/pcm", headers={"X-Sample-Rate": str(rate)}
            )

        async def run() -> None:
            app = web.Application()
            app.router.add_post("/v1/audio/speech", speech)
            async with TestServer(app) as server, aiohttp.ClientSession(str(server.make_url("/"))) as client:
                for wav, rate in [(True, 32000), (False, 48000)]:
                    response = await synthesize(client, Sample("hi", "ref", "prompt", "a"), wav, time.perf_counter())
                    self.assertEqual((response.sample_rate, response.audio_bytes), (rate, 2 * rate))
                    self.assertLessEqual(response.start, response.first)
                    self.assertLessEqual(response.first, response.end)

        asyncio.run(run())

    def test_fixed_window_and_pooled_new_references(self) -> None:
        def write(path: Path, wall: int, timed: bool, ends: list[float], latency: float) -> None:
            with path.open("w") as output:
                print(json.dumps(dict(timed=timed, wall=wall)), file=output)
                for end in ends:
                    record = dict(
                        sample_id="a", start=end - latency, first=end, end=end, audio_bytes=96000, sample_rate=48000
                    )
                    print(json.dumps(record), file=output)

        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "first", Path(folder) / "second"
            write(first, 25, True, [4.99, 5, 29.99, 30], 0.25)
            result = summarize([first])
            self.assertEqual((result.count, result.throughput), (2, 2 / 25))
            write(first, 1, False, [1], 0.25)
            write(second, 3, False, [1, 2], 0.5)
            result = summarize([first, second])
            self.assertEqual((result.throughput, result.first_ms), (3 / 4, 500))
            with self.assertRaises(ValueError):
                summarize([first], expected_count=2)
