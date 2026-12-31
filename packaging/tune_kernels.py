# SPDX-License-Identifier: Apache-2.0
"""Time the CUDA kernels on this GPU against the PyTorch and Triton paths they replace. With --sweep, also time other ways to cut the work into blocks, which compiles about 80 kernels first. All numbers go to a JSON file.

python packaging/tune_kernels.py --model v2ProPlus --sweep
"""

import argparse
import functools
import json
import os
import tempfile
from collections.abc import Callable, Iterator
from itertools import product
from pathlib import Path
from typing import Any

import torch

from mini_gpt_sovits import nn, pipeline
from mini_gpt_sovits.config import (
    CUDA_V5DEV_CACHE_THRESHOLD,
    CUDA_V5DEV_CACHE_WARMUP_STEPS,
    CUDA_V5DEV_FLOW_STEPS,
    DEFAULT_FLOW_STEPS,
    DEFAULT_GUIDANCE_RATES,
)
from mini_gpt_sovits.cuda_kernels import compiler, launcher
from mini_gpt_sovits.hf_config import GPTSoVITSConfig
from mini_gpt_sovits.sovits.config import SoVITSConfig
from mini_gpt_sovits.sovits.conv import Convolution, ResidualPairs, WarpTile, WarpWindow
from mini_gpt_sovits.sovits.synthesizer import SoVITSSynthesizer, VoiceReference
from mini_gpt_sovits.sovits_v5 import sampler
from mini_gpt_sovits.sovits_v5.block_cache import BlockCacheConfig
from mini_gpt_sovits.sovits_v5.synthesizer import SoVITSV5Config, SoVITSV5Synthesizer
from mini_gpt_sovits.t2s import decode_layers, runner
from mini_gpt_sovits.t2s.kv_pool import KVPool
from mini_gpt_sovits.t2s.model import GPTSoVITSTextToSemanticModel


ROWS = (1, 2, 4, 8, 16, 32, 64, 128)
SENTENCES = (1, 4, 8, 16)
V5_SENTENCES = (1, 2, 4, 8)
CACHED_TOKENS = 300
CONTEXT = 1024
SEMANTIC_TOKENS = 120
MAX_SHARED_BYTES = 99 * 1024
# note (XXXXRT666): the fields of sampler.WarpLayout.
WARP_CUTS = (
    (128, 1, 4, 4, 2, 4),
    (128, 1, 4, 4, 2, 2),
    (128, 1, 4, 4, 4, 4),
    (128, 1, 2, 2, 2, 4),
    (64, 1, 2, 4, 2, 4),
    (128, 2, 4, 4, 2, 4),
    (256, 1, 4, 2, 2, 4),
)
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
        self.runner = runner.TextToSemanticRunner(model, self.pool, cuda_graphs=True)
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
        prompt_semantic_ids=torch.randint(0, 1024, (125,), device=device),
        prompt_phone_ids=torch.randint(1, 300, (50,), device=device),
        mel=torch.randn(1, 100, 500, device=device) / 2,
    )


def load_vocoder(
    checkpoint: Path, options: dict[str, Any], device: torch.device
) -> tuple[SoVITSSynthesizer | SoVITSV5Synthesizer, dict[str, Any], tuple[int, ...]]:
    """The synthesizer, the sampling that its decode takes and the numbers of sentences to time."""
    version = options["version"]
    kind = SoVITSV5Config if version in DEFAULT_FLOW_STEPS else SoVITSConfig
    config = kind(**{name: value for name, value in options.items() if name in kind.__annotations__})
    load: dict[str, Any] = {"device": device, "dtype": torch.float16}
    if isinstance(config, SoVITSConfig):
        synthesizer = SoVITSSynthesizer.from_directory(checkpoint, config, max_batch_size=max(SENTENCES), **load)
        return synthesizer, {"noise_scale": 0.5}, SENTENCES
    else:
        guided = version == "v5dev"
        cache = BlockCacheConfig(
            mode="f1" if guided else "off",
            threshold=CUDA_V5DEV_CACHE_THRESHOLD,
            warmup_steps=CUDA_V5DEV_CACHE_WARMUP_STEPS,
            downsample=4,
        )
        sampling: dict[str, Any] = {
            "flow_steps": CUDA_V5DEV_FLOW_STEPS if guided else DEFAULT_FLOW_STEPS[version],
            "guidance_rate": DEFAULT_GUIDANCE_RATES[version],
            "block_cache_config": cache,
        }
        return (
            SoVITSV5Synthesizer.from_directory(
                checkpoint,
                config,
                max_batch_size=max(V5_SENTENCES),
                guidance_rate=sampling["guidance_rate"],
                block_cache_config=cache,
                **load,
            ),
            sampling,
            V5_SENTENCES,
        )


def time_path(checkpoint: Path, stream: torch.cuda.Stream) -> dict[str, Any]:
    """Decode steps and vocoder batches of sentences of 4.8 s."""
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
    vocoder, sampling, counts = load_vocoder(checkpoint, options, device)
    voice, batches = random_voice(device), {}
    for count in counts:
        decode = functools.partial(
            vocoder.decode,
            [torch.randint(0, 1024, (SEMANTIC_TOKENS - index,), device=device) for index in range(count)],
            [torch.randint(1, 300, (60,), device=device) for _ in range(count)],
            [voice] * count,
            speed=1.0,
            generators=[torch.Generator(device=device).manual_seed(index) for index in range(count)],
            **sampling,
        )
        batches[count] = microseconds(stream, decode, 10)
    print("  vocoder batch, us, by sentences:", batches, flush=True)
    result["vocoder_us"] = batches
    result["peak_mib"] = torch.cuda.max_memory_allocated() >> 20
    return result


class Builder:
    """Compiles the variants of a sweep that the package does not ship, in parallel, into a folder of their own."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.missing: dict[Path, compiler.Variant] = {}
        loader: Any = launcher
        loader.load_module = functools.cache(self.load)

    def load(self, target: launcher.Target, file: str, wgmma: int, defines: tuple[str, ...]) -> tuple[Any, bytes]:
        shipped = launcher.cubin_path(target, file, wgmma, defines)
        built = self.folder / shipped.name
        if shipped.exists() or built.exists():
            return launcher.load_cubin(shipped if shipped.exists() else built)
        else:
            self.missing[built] = compiler.Variant(target.architecture, file, wgmma, defines)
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
            jobs = [compiler.compile_job(variant, path) for path, variant in self.missing.items()]
            compiler.compile_jobs(jobs)


def layouts(rows: int, target: launcher.Target) -> Iterator[decode_layers.Layout]:
    """Layouts whose attention block fits in shared memory; only targets with dependent launch have a window."""
    for head_rows, groups, units in product((1, 2, 4, 8), (1, 2), (32, 64)):
        if head_rows > max(rows, 1) or 8 * groups > max(rows, 8):
            continue
        else:
            pass
        if target.dependent and head_rows <= 4:
            yield decode_layers.Layout(head_rows, decode_layers.attention_window(head_rows, target), groups, units)
        else:
            pass
        for heads in (1, 2):
            yield decode_layers.Layout(head_rows, 0, groups, units, heads)


def sweep_layouts(checkpoint: Path, stream: torch.cuda.Stream, builder: Builder) -> list[dict[str, Any]]:
    decoder, chosen = Decoder(checkpoint, stream), decode_layers.layout
    layers = decoder.runner.decode_layers
    assert layers is not None
    limit, results = layers.prefetch_limit, []
    cases = [(rows, cut) for rows in (1, 4, 8, 16, 32, 64, 128) for cut in layouts(rows, layers.target)]

    def use(rows: int, cut: decode_layers.Layout) -> None:
        decode_layers.layout = lambda *_: cut
        decoder.step(rows)

    builder.prepare([functools.partial(use, *case) for case in cases])
    for rows, cut in cases:
        decode_layers.layout = lambda *_, cut=cut: cut
        best = microseconds(stream, decoder.graph(rows).replay, 100)
        mark = "  <- chosen" if cut == chosen(rows, layers.target, layers.processors) else ""
        print(f"  {rows:3d} rows {cut}: {best} us{mark}", flush=True)
        results.append(
            {"rows": rows, "layout": [cut.head_rows, cut.window, cut.groups, cut.units, cut.heads], "us": best}
        )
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


def sweep_products(stream: torch.cuda.Stream, builder: Builder) -> list[dict[str, Any]]:
    """The large products of a V5 block by the number of tiles of 64 frames, in every cut of WARP_CUTS."""
    device, rows, row_tiles = stream.device, 16, 11
    half = functools.partial(torch.randn, device=device, dtype=torch.float16)
    source, out = (half(rows * row_tiles * sampler.TILE * 3072) for _ in range(2))
    weight, vector = half(3072 * 1024) / 32, torch.ones(3072, device=device, dtype=torch.float16)
    sums = torch.ones(rows * row_tiles * 64 * sampler.TILE * 2, device=device)
    phases, null = torch.ones(2048, 32, 2, device=device), torch.zeros(1, device=device)
    table = torch.tensor([[row_tiles * sampler.TILE, 0, 0, 0, 0, 0]] * rows, dtype=torch.int32, device=device)
    shapes = {"qkv": sampler.QUERY_KEY_VALUE, "up": sampler.EXPAND, "down": sampler.REDUCE}
    if launcher.kernel_target(device).fp8:
        shapes["qkv in FP8"] = sampler.QUERY_KEY_VALUE_FP8
    else:
        pass
    # note (XXXXRT666): any bytes will do as FP8 weights, except infinities and NaNs, which could take another path.
    weight_fp8 = torch.randint(0, 0x60, weight.shape, dtype=torch.uint8, device=device)
    results, cases = [], []
    for name, shape in shapes.items():
        for tiles, cut in product((9, 33, 132), WARP_CUTS):
            # note (XXXXRT666): FP8 weights are read 32 inputs at a time, so the same bytes ahead are half the units.
            layout = sampler.WarpLayout(*cut[:-1], cut[-1] // (2 if shape.fp8 else 1))
            listed = torch.tensor([tiles, *range(tiles)], dtype=torch.int32, device=device)
            gated, scaled = ((vector if on else null) for on in (shape.finish == sampler.GATED, shape.normalized))
            hidden = out if shape.finish == sampler.GATED else null
            arguments = (
                source,
                weight_fp8 if shape.fp8 else weight,
                vector,
                out,
                hidden,
                gated,
                sums,
                32,
                scaled,
                scaled,
                sums,
                listed,
                table,
            )
            grid = -(-tiles // layout.groups), shape.outputs // layout.outputs

            def launch(shape=shape, layout=layout, grid=grid, arguments=arguments) -> None:
                sampler.product_kernel(shape, layout)(grid, *arguments, phases, row_tiles, 1.0)

            cases.append((name, tiles, cut, launch))
    builder.prepare([launch for *_, launch in cases])
    for name, tiles, cut, launch in cases:
        try:
            time = microseconds(stream, launch, 50)
        except RuntimeError as error:
            print(f"  {name} {tiles:3d} tiles {cut}: {error}", flush=True)
        else:
            print(f"  {name} {tiles:3d} tiles {cut}: {time} us", flush=True)
            results.append({"product": name, "tiles": tiles, "cut": cut, "us": time})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="v2ProPlus", choices=("v2Pro", "v2ProPlus", "v5turbo", "v5dev"))
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("kernel_times.json"))
    options = parser.parse_args()
    device = torch.device("cuda", torch.cuda.current_device())
    properties, target = torch.cuda.get_device_properties(device), launcher.kernel_target(device)
    report: dict[str, Any] = {
        "gpu": properties.name,
        "capability": list(torch.cuda.get_device_capability(device)),
        "processors": launcher.processor_count(device),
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
            if target.wgmma:
                pass
            elif options.model in DEFAULT_FLOW_STEPS:
                report["products"] = sweep_products(stream, builder)
            else:
                report["tiles"] = sweep_tiles(stream, builder)
        else:
            pass
    options.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("wrote", options.output.resolve())


if __name__ == "__main__":
    main()
