# SPDX-License-Identifier: Apache-2.0
"""Rebuild the README tables from completed benchmark directories."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from benchmark import DOCUMENT_REPEATS, LEVELS, WARMUP_SECONDS, WINDOW_SECONDS, Request
from workload import NEW_128_COUNT, NEW_COUNTS


@dataclass
class Metrics:
    count: int
    throughput: float
    first_ms: float
    total_ms: float
    p95_ms: float
    rtf: float


def summarize(paths: list[Path], expected_count: int | None = None) -> Metrics:
    wall = 0.0
    requests = []
    for path in paths:
        with path.open() as file:
            header = json.loads(next(file))
            records = [Request(**json.loads(line)) for line in file]
        if header["timed"]:
            records = [r for r in records if WARMUP_SECONDS <= r.end < WARMUP_SECONDS + WINDOW_SECONDS]
        if not records or (expected_count is not None and len(records) != expected_count):
            raise ValueError(f"Incomplete run in {path}")
        wall += header["wall"]
        requests.extend(records)
    audio = sum(r.audio_bytes / (2 * r.sample_rate) for r in requests)
    first = sorted(r.first - r.start for r in requests)
    total = sorted(r.end - r.start for r in requests)
    # The fixed-reference client uses the upper middle observation for an even window.
    ttft = first[len(first) // 2] if header["timed"] else median(first)
    return Metrics(
        len(requests),
        audio / wall,
        1000 * ttft,
        1000 * median(total),
        1000 * total[int(0.95 * len(total))],
        sum(total) / audio,
    )


def model_tables(directory: Path) -> tuple[str, list[list[str]]]:
    runs = ("wav", "stream", "long", "new-1", "new-2", "new128-1", "new128-2")
    metadata = [json.loads((directory / run / "done.json").read_text()) for run in runs]
    if len({(m["model"], m["gpu"]) for m in metadata}) != 1:
        raise ValueError(f"Mixed models or GPUs in {directory}")
    wav = [summarize([directory / "wav" / f"{c}.jsonl"]) for c in LEVELS]
    stream = [summarize([directory / "stream" / f"{c}.jsonl"]) for c in LEVELS]
    new = []
    for c in LEVELS:
        case = "new128" if c == 128 else "new"
        paths = [directory / f"{case}-{repeat}" / f"{c}.jsonl" for repeat in (1, 2)]
        new.append(summarize(paths, NEW_128_COUNT if c == 128 else NEW_COUNTS[c]))
    short, medium, long = [summarize([directory / "long" / f"{name}.jsonl"], n) for name, n in DOCUMENT_REPEATS.items()]
    server = metadata[0]
    name = server["model"].split("@")[0].split("/")[-1].removeprefix("GPT-SoVITS-")
    labels = {"v2Pro": "V2 Pro", "v2ProPlus": "V2 ProPlus", "v5turbo": "V5turbo", "v5dev": "V5dev"}
    return labels.get(name, name), [
        [f"{r.throughput:,.1f}" for r in wav],
        [f"{r.throughput:,.1f}" for r in stream],
        [f"{r.first_ms:.0f}" for r in stream],
        [
            f"{short.first_ms:.1f}",
            f"{medium.first_ms:.1f}",
            f"{medium.total_ms / 1000:.3f}",
            f"{long.first_ms:.1f}",
            f"{long.total_ms / 1000:.2f}",
            f"{long.rtf:.5f}",
        ],
        [f"{r.throughput:,.1f}" for r in new],
        [f"{r.first_ms:.1f}" for r in new],
        [f"{r.total_ms:.1f}" for r in new],
        [f"{wav[-1].p95_ms:,.0f}", f"{server['startup_s']:.1f}", f"{server['peak_mib'] / 1024:.1f}"],
    ]


def markdown(directories: list[Path], chinese: bool) -> str:
    results = [model_tables(directory) for directory in directories]
    model = "模型" if chinese else "Model"
    concurrency = [f"C{c}" for c in LEVELS]
    times = (
        ["短句 TTFT ms", "1k TTFT ms", "1k 总耗时 s", "10k TTFT ms", "10k 总耗时 s", "10k RTF"]
        if chinese
        else ["Short TTFT ms", "1k TTFT ms", "1k total s", "10k TTFT ms", "10k total s", "10k RTF"]
    )
    resources = (
        ["C128 P95 延迟 ms", "启动时间 s", "峰值显存 GiB"]
        if chinese
        else ["C128 P95 latency ms", "Startup s", "Peak memory GiB"]
    )
    titles = [
        ("固定参考整句 WAV 吞吐 (×)", "Fixed reference, full WAV throughput (×)"),
        ("固定参考流式吞吐 (×)", "Fixed reference, streaming throughput (×)"),
        ("固定参考流式首包 p50 (ms)", "Fixed reference, streaming TTFT p50 (ms)"),
        ("单请求流式输出", "Single-request streaming"),
        ("新参考流式吞吐 (×)", "Streaming throughput with new references (×)"),
        ("新参考首包 p50 (ms)", "TTFT with new references, p50 (ms)"),
        ("新参考完整响应 p50 (ms)", "End-to-end latency with new references, p50 (ms)"),
        ("整句 WAV 延迟与资源占用", "Full WAV latency and resource use"),
    ]
    lines = []
    for index, (zh, en) in enumerate(titles):
        if index == 4:
            summary = "每条请求使用新的参考音频" if chinese else "A new reference clip for each request"
            lines.extend(["<details>", f"<summary>{summary}</summary>", ""])
        if index == 7:
            lines.extend(["</details>", ""])
        headers = times if index == 3 else resources if index == 7 else concurrency
        lines.extend([f"**{zh if chinese else en}**", "", f"| {model} | " + " | ".join(headers) + " |"])
        lines.append("|:---|" + "---:|" * len(headers))
        for name, values in results:
            lines.append(f"| {name} | " + " | ".join(values[index]) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="One completed output directory per model")
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    options = parser.parse_args()
    print(markdown(options.directories, options.lang == "zh"), end="")
