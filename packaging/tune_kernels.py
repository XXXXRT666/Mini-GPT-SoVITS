# SPDX-License-Identifier: Apache-2.0
"""Time the CUDA kernels on this GPU against the PyTorch and Triton paths they replace. With --sweep, also time other ways to cut the work into blocks, which compiles about 80 kernels first. All numbers go to a JSON file.

python packaging/tune_kernels.py --model v2ProPlus --sweep
"""

import argparse
import functools
import json
import os
import sys
import tempfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any

import torch

from mini_gpt_sovits import nn, pipeline
from mini_gpt_sovits.hf_config import GPTSoVITSConfig
from mini_gpt_sovits.sovits.config import SoVITSConfig
from mini_gpt_sovits.sovits.conv import Convolution, ResidualPairs, WarpTile, WarpWindow
from mini_gpt_sovits.sovits.synthesizer import SoVITSSynthesizer, VoiceReference
from mini_gpt_sovits.t2s import decode_layers, runner
from mini_gpt_sovits.t2s.kv_pool import KVPool
from mini_gpt_sovits.t2s.model import GPTSoVITSTextToSemanticModel
from mini_gpt_sovits.utils import cuda_kernels


sys.path.insert(0, str(Path(__file__).parent))

import compile_kernels  # noqa: E402


ROWS = (1, 2, 4, 8, 16, 32, 64)
SENTENCES = (1, 4, 8, 16)
CACHED_TOKENS = 300
CONTEXT = 1024
SEMANTIC_TOKENS = 120
MAX_SHARED_BYTES = 99 * 1024
SWITCH = "MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS"


def microseconds(stream: torch.cuda.Stream, run: Callable[[], object], repeats: int, rounds: int = 3) -> float:
    """The median over the rounds of the GPU time of one run."""
    times = []
    for _ in range(rounds):
        run()
        first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        stream.record_event(first)
        for _ in range(repeats):
            run()
        stream.record_event(last)
        last.synchronize()
        times.append(first.elapsed_time(last) * 1000 / repeats)
    return round(sorted(times)[rounds // 2], 1)


class Decoder:
    """Decode steps of random rows with CACHED_TOKENS tokens each."""

    def __init__(self, checkpoint: Path, stream: torch.cuda.Stream) -> None:
        device = stream.device
        config = GPTSoVITSConfig.from_pretrained(checkpoint)
        model = GPTSoVITSTextToSemanticModel(config)
        model.load_checkpoint(checkpoint)
        model = model.to(device=device, dtype=torch.float16).eval()
        most = max(ROWS)
        self.pool = KVPool(
            layers=config.num_hidden_layers,
            heads=config.num_attention_heads,
            head_dim=config.head_dim,
            slots=most * CONTEXT,
            rows=most,
            context_length=CONTEXT,
            dtype=torch.float16,
            device=device,
        )
        # note (XXXXRT666): only the decode graphs are timed.
        settings: Any = runner
        settings.PREFILL_ROW_CAPACITIES, settings.PREFILL_TOKEN_CAPACITIES = (1,), (384,)
        settings.sampler_graph_batch_sizes = lambda _: ROWS
        self.runner = runner.TextToSemanticRunner(model, self.pool, cuda_graphs=True, torch_compile=False)
        # note (XXXXRT666): slots lie scattered, as after a while of serving.
        order = torch.randperm(most * (CACHED_TOKENS + 1), device=device).to(torch.int32)
        self.pool.req_to_token[:most, : CACHED_TOKENS + 1] = order.view(most, -1)
        inputs = self.runner.decode_inputs
        inputs[0, :most] = torch.arange(most, device=device)
        inputs[1, :most] = torch.randint(0, 1024, (most,), device=device)
        inputs[2, :most] = CACHED_TOKENS + 1
        inputs[3, :most] = self.pool.req_to_token[:most, CACHED_TOKENS]

    def step(self, rows: int) -> None:
        run, graphs = self.runner, self.runner.row_graphs
        assert graphs is not None
        pool_rows, tokens, lengths, slots = run.decode_inputs[:, :rows]
        logits = run.graph_logits[:rows]
        if run.decode_layers is not None and rows <= decode_layers.MAX_DECODE_LAYER_ROWS:
            run.decode_layers.step(tokens, lengths, slots, pool_rows, self.pool, logits)
        else:
            run.decode_logits_rows(rows)
        graphs.sample(logits, pool_rows)

    def graph(self, rows: int) -> torch.cuda.CUDAGraph:
        run = self.runner
        if run.row_graphs is not None:
            return run.row_graphs.capture(functools.partial(self.step, rows))
        else:
            return (run.decode_graphs or run.general_decode_graphs)[rows]


def random_voice(device: torch.device) -> VoiceReference:
    return VoiceReference(
        key="random",
        spectrogram=torch.rand(1, 1025, 250, device=device),
        speaker_embedding=torch.randn(1, 20480, device=device),
        prompt_semantic_ids=None,
        prompt_phone_ids=None,
        mel=None,
    )


def time_path(checkpoint: Path, stream: torch.cuda.Stream) -> dict[str, Any]:
    """Decode steps and, for V2 Pro and ProPlus, vocoder batches of sentences of 4.8 s."""
    device = stream.device
    torch.cuda.reset_peak_memory_stats()
    decoder = Decoder(checkpoint, stream)
    steps = {}
    for rows in ROWS:
        graph = decoder.graph(rows)
        steps[rows] = microseconds(stream, graph.replay, 100)
    print("  decode step, us, by rows:", steps, flush=True)
    result: dict[str, Any] = {"step_us": steps}
    del decoder, graph
    options = json.loads((checkpoint / "sovits" / "config.json").read_text(encoding="utf-8"))
    if "upsample_rates" in options:
        config = SoVITSConfig(
            **{name: value for name, value in options.items() if name in SoVITSConfig.__annotations__}
        )
        vocoder = SoVITSSynthesizer.from_directory(
            checkpoint, config, device=device, dtype=torch.float16, max_batch_size=max(SENTENCES)
        )
        voice = random_voice(device)
        batches = {}
        for count in SENTENCES:
            decode = functools.partial(
                vocoder.decode,
                [torch.randint(0, 1024, (SEMANTIC_TOKENS - index,), device=device) for index in range(count)],
                [torch.randint(1, 300, (60,), device=device) for _ in range(count)],
                [voice] * count,
                speed=1.0,
                noise_scale=0.5,
                generators=[torch.Generator(device=device).manual_seed(index) for index in range(count)],
            )
            batches[count] = microseconds(stream, decode, 10)
        print("  vocoder batch, us, by sentences:", batches, flush=True)
        result["vocoder_us"] = batches
    else:
        pass
    result["peak_mib"] = torch.cuda.max_memory_allocated() >> 20
    return result


class Builder:
    """Compiles the variants of a sweep that the package does not ship, in parallel, into a folder of their own."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.nvrtc = folder, compile_kernels.load_nvrtc()
        self.missing: dict[Path, dict[str, Any]] = {}
        loader: Any = cuda_kernels
        loader.load_module = functools.cache(self.load)

    def load(self, target: cuda_kernels.Target, file: str, wgmma: int, defines: tuple[str, ...]) -> tuple[Any, bytes]:
        shipped = cuda_kernels.cubin_path(target, file, wgmma, defines)
        built = self.folder / shipped.name
        if shipped.exists() or built.exists():
            return cuda_kernels.load_cubin(shipped if shipped.exists() else built)
        else:
            variant = {"target": target.architecture, "file": file, "wgmma": wgmma, "defines": list(defines)}
            self.missing[built] = variant
            raise LookupError(file)

    def prepare(self, uses: list[Callable[[], object]]) -> None:
        """Compile what the uses ask for; each use stops at its first missing kernel, so go on until none is missing."""
        while True:
            self.missing = {}
            for use in uses:
                try:
                    use()
                except LookupError:
                    pass
            if not self.missing:
                return
            else:
                print(f"compiling {len(self.missing)} kernels", flush=True)
            with ThreadPoolExecutor() as pool:
                list(
                    pool.map(
                        lambda variant: compile_kernels.compile_variant(self.nvrtc, variant, self.folder),
                        self.missing.values(),
                    )
                )


def layouts(rows: int, target: cuda_kernels.Target) -> Iterator[decode_layers.Layout]:
    """Layouts whose attention block fits in shared memory; only targets with dependent launch have a window."""
    for head_rows, groups, units in product((1, 2, 4, 8), (1, 2), (32, 64)):
        if head_rows > max(rows, 1) or 8 * groups > max(rows, 8):
            pass
        elif not target.dependent:
            yield decode_layers.Layout(head_rows, 0, groups, units)
        elif head_rows <= 4:
            yield decode_layers.Layout(head_rows, 512 // head_rows, groups, units)
        else:
            pass


def sweep_layouts(checkpoint: Path, stream: torch.cuda.Stream, builder: Builder) -> list[dict[str, Any]]:
    decoder, chosen = Decoder(checkpoint, stream), decode_layers.layout
    layers = decoder.runner.decode_layers
    assert layers is not None
    limit, results = layers.prefetch_limit, []
    cases = [(rows, cut) for rows in (1, 8, 16, 32, 64) for cut in layouts(rows, layers.target)]

    def use(rows: int, cut: decode_layers.Layout) -> None:
        decode_layers.layout = lambda *_: cut
        decoder.step(rows)

    builder.prepare([functools.partial(use, *case) for case in cases])
    for rows, cut in cases:
        decode_layers.layout = lambda *_, cut=cut: cut
        best = microseconds(stream, decoder.graph(rows).replay, 100)
        mark = "  <- chosen" if cut == chosen(rows, layers.target) else ""
        print(f"  {rows:3d} rows {cut}: {best} us{mark}", flush=True)
        results.append({"rows": rows, "layout": [cut.head_rows, cut.window, cut.groups, cut.units], "us": best})
    decode_layers.layout = chosen
    if not layers.target.dependent:
        for bytes_ahead, rows in product((0, 1 << 20, 2 << 20, 1 << 30), (1, 8, 32)):
            layers.prefetch_limit = bytes_ahead
            best = microseconds(stream, decoder.graph(rows).replay, 100)
            print(f"  {rows:3d} rows, prefetch up to {bytes_ahead >> 10} KB: {best} us", flush=True)
            results.append({"rows": rows, "prefetch": bytes_ahead, "us": best})
        layers.prefetch_limit = limit
    else:
        pass
    return results


def warp_tiles(channels: int, halo: int, *, whole: bool) -> Iterator[tuple[int, int, int, int, int]]:
    """Cuts of 64 to 256 frames, for blocks of all channels or of an even part of them."""
    outputs = -(-channels // 16)
    for frame_warps, output_warps, frame_tiles, output_tiles in product((1, 2, 4), (1, 2, 3, 4, 6), (4, 8), (1, 2, 3)):
        warps, tiles, frames = frame_warps * output_warps, output_warps * output_tiles, frame_warps * frame_tiles * 8
        if (
            4 <= warps <= 16
            and 64 <= frames <= 256
            and (tiles == outputs or not whole and outputs % tiles == 0)
            and 4 <= frame_tiles * output_tiles <= 16
            and (frames + halo) * channels * 2 < MAX_SHARED_BYTES
        ):
            yield frame_warps, output_warps, frame_tiles, output_tiles, 3 if frame_tiles * output_tiles > 8 else 4
        else:
            pass


def sweep_tiles(stream: torch.cuda.Stream, builder: Builder) -> list[dict[str, Any]]:
    """Convolutions of 7 taps and dilation 3 on 4 sentences: one at a time from 256 channels on, else as residual pairs."""
    device, results, cases = stream.device, [], []
    for channels, rate in ((384, 10), (256, 10), (192, 80), (128, 80), (96, 160), (64, 160), (48, 320), (24, 640)):
        layers = [
            nn.Conv1d(channels, channels, 7, dilation=dilation, padding=3 * dilation).to(device, torch.float16)
            for dilation in (3, 1)
        ]
        for layer in layers:
            torch.nn.init.normal_(layer.weight, std=0.01)
        whole = channels < 256
        for tile in warp_tiles(channels, 18, whole=whole):
            make: Callable[[], ResidualPairs | Convolution]
            if whole:
                make = functools.partial(ResidualPairs, layers, WarpWindow(*tile, keep=False))
            else:
                make = functools.partial(
                    Convolution, layers[0].weight, layers[0].bias, tile=WarpTile(*tile), dilation=3, left=9, leaky=True
                )
            cases.append((channels, rate, tile, make))
    builder.prepare([make for *_, make in cases])
    for channels, rate, tile, make in cases:
        kernel, frames = make(), 240 * rate
        state = torch.randn(4, frames, channels, device=device, dtype=torch.float16)
        out, lengths = torch.empty_like(state), torch.full((4,), 240, dtype=torch.int32, device=device)
        if isinstance(kernel, ResidualPairs):
            run = functools.partial(kernel, state, out, lengths, rate=rate, slope=0.1)
        else:
            run = functools.partial(kernel, [state], out, lengths, rate=rate, slope_in=0.1)
        try:
            time = microseconds(stream, run, 20)
        except RuntimeError as error:
            # note (XXXXRT666): 256 threads of some cuts need more registers than an SM has.
            print(f"  {channels:3d} channels {tile}: {error}", flush=True)
        else:
            print(f"  {channels:3d} channels {tile}: {time} us", flush=True)
            results.append({"channels": channels, "tile": tile, "us": time})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="v2ProPlus", choices=("v2Pro", "v2ProPlus", "v5turbo", "v5dev"))
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("kernel_times.json"))
    options = parser.parse_args()
    device = torch.device("cuda", torch.cuda.current_device())
    properties, target = torch.cuda.get_device_properties(device), cuda_kernels.kernel_target(device)
    report: dict[str, Any] = {
        "gpu": properties.name,
        "capability": list(torch.cuda.get_device_capability(device)),
        "processors": properties.multi_processor_count,
        "memory_gib": round(properties.total_memory / (1 << 30), 1),
        "target": target.architecture,
        "torch": torch.__version__,
        "model": options.model,
    }
    print(report, flush=True)
    checkpoint = pipeline.resolve_checkpoint(f"XXXXRT/GPT-SoVITS-{options.model}", "huggingface")
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream), torch.inference_mode(), tempfile.TemporaryDirectory() as folder:
        for name, disabled in (("kernels", "0"), ("fallback", "1")):
            print(name, flush=True)
            os.environ[SWITCH] = disabled
            report[name] = time_path(checkpoint, stream)
            torch.cuda.empty_cache()
        os.environ[SWITCH] = "0"
        if options.sweep:
            builder = Builder(Path(folder))
            report["layouts"] = sweep_layouts(checkpoint, stream, builder)
            if not target.wgmma:
                report["tiles"] = sweep_tiles(stream, builder)
            else:
                pass
        else:
            pass
    options.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("wrote", options.output.resolve())


if __name__ == "__main__":
    main()
