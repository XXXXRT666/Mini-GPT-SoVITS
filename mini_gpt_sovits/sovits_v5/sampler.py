# SPDX-License-Identifier: Apache-2.0
"""The V5 flow sampler in CUDA kernels.

A voice is prepared once: the transformer runs over the reference and its own noised copy, and keeps the keys and values of the reference. A sentence then runs its target frames alone and attends to them. The kernels are in dit.cu, which also describes the tiles that every buffer is made of."""

from __future__ import annotations

import ctypes
import functools
import struct
from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F

from mini_gpt_sovits.cuda_kernels.launcher import (
    Kernel,
    kernel_target,
    pack_fp8_fragments,
    pack_fragments,
    processor_count,
)
from mini_gpt_sovits.sovits.synthesizer import sample_noise
from mini_gpt_sovits.sovits_v5.block_cache import BlockCacheConfig
from mini_gpt_sovits.sovits_v5.dit import (
    BLOCK_COUNT,
    FP8_DTYPE,
    FP8_MAX,
    HEAD_CHANNELS,
    HIDDEN_CHANNELS,
    TEXT_CHANNELS,
    DiffusionTransformer,
    SelfAttention,
    compute_rotary_phases,
)
from mini_gpt_sovits.sovits_v5.dit_embeddings import (
    CONVNEXT_KERNEL_SIZE,
    GLOBAL_RESPONSE_NORM_EPSILON,
    POSITION_GROUPS,
    POSITION_KERNEL_SIZE,
    TEXT_MAX_POSITIONS,
    TextEmbedding,
)
from mini_gpt_sovits.sovits_v5.mel import MEL_CHANNELS
from mini_gpt_sovits.utils.lru_cache import TensorLruCache


SOURCE = "dit.cu"
TILE = 64
REFERENCE_FRAMES = 500
CHUNK_FRAMES = 640
TAIL_FRAMES = 32
NOISE_TEMPERATURE = 0.875
# note (XXXXRT666): a row is the tile before the target, then its tail of the last chunk and up to 640 new frames.
ROW_TILES = 1 + (CHUNK_FRAMES + TAIL_FRAMES + TILE - 1) // TILE
VOICE_TILES = (REFERENCE_FRAMES + TILE - 1) // TILE
VOICE_ROW_TILES = 1 + (2 * REFERENCE_FRAMES + TILE - 1) // TILE
# note (XXXXRT666): four neighbouring steps share the keys and values that the third of them has, which costs no quality and a quarter of the memory.
STEPS_PER_VOICE_SET = 4
# note (XXXXRT666): longer schedules spread their steps over these, so that a voice never takes more memory than with the 16 steps of V5dev.
MAX_VOICE_SETS = 4
# note (XXXXRT666): the modulations take 0.3 MiB a step.
MAX_SCHEDULES = 8
SCHEDULE_CACHE_BYTES = 256 * 1024 * 1024
# note (XXXXRT666): smaller guidance rates are treated as no guidance, so no unconditional pass runs
MIN_GUIDANCE_RATE = 1e-5
# note (XXXXRT666): the mel goes through products of 128 channels, the last 28 of them zeros.
PADDED_MEL = 128
CACHE_SLICES = 8
# note (XXXXRT666): the 32-bit words of a Row in dit.cu.
ROW_FIELDS = 6
NEAR_FRAMES = POSITION_KERNEL_SIZE - 1
TEXT_REACH = CONVNEXT_KERNEL_SIZE // 2
PLAIN, GELU, GATED, ROTARY, ADDED = range(5)
# note (XXXXRT666): without wgmma dit.cu sums the products of this many inputs in FP16, and the attention inputs stay below the bound (118 at most, see dit.py).
FP16_SUMMED_INPUTS = 128
FP8_INPUT_BOUND = 128
# note (XXXXRT666): most of them are the largest number of tiles whose blocks have an SM each on a GPU with 132.
CAPACITIES = (5, 8, 11, 16, 22, 33, 44, 66, 88, 132, 176)
# note (XXXXRT666): the SMs of an H200, for which the limits of the layouts below are written.
MEASURED_PROCESSORS = 132


@dataclass(frozen=True)
class Layout:
    """How a launch divides a product: channels a block, warpgroups of a tile each, the shared memory slots and how far ahead of the layer norm they fill."""

    outputs: int
    groups: int
    ring: int
    ahead: int = 0

    @property
    def wgmma(self) -> int:
        return self.outputs

    @property
    def sum_channels(self) -> int:
        """The channels that one of a token's sums is over."""
        return self.outputs

    def threads(self, normalized: bool) -> int:
        return self.groups * 128 + (self.groups * 64 if normalized else 32)

    def defines(self, normalized: bool) -> tuple[str, ...]:
        return f"WG={self.groups}", f"RING={self.ring}", *((f"LEAD={self.ahead}",) if normalized else ())


@dataclass(frozen=True)
class WarpLayout:
    """The same without wgmma: channels and tiles a block, how many warps divide the channels, how many times 16 tokens each of them has, the slots of the input and how many units of 16 inputs, or 32 with FP8, the weights are ahead."""

    outputs: int
    groups: int
    output_warps: int
    token_tiles: int
    ring: int
    ahead: int
    wgmma: ClassVar[int] = 0

    @property
    def sum_channels(self) -> int:
        return self.outputs // self.output_warps

    def threads(self, normalized: bool) -> int:
        return self.groups * (4 // self.token_tiles) * self.output_warps * 32

    def defines(self, normalized: bool) -> tuple[str, ...]:
        return (
            f"WG={self.groups}",
            f"RING={self.ring}",
            f"WO={self.output_warps}",
            f"MA={self.token_tiles}",
            f"UN={self.ahead}",
        )


def pick[Cut](cuts: tuple[tuple[int, Cut], ...], tiles: int, processors: int) -> Cut:
    """The first cut whose limit holds these tiles. Most limits are the largest number of tiles whose blocks have an SM each, so they scale with the SMs of the GPU. Only 132 SMs have been measured."""
    return next(cut for limit, cut in cuts if tiles * MEASURED_PROCESSORS <= limit * processors)


@dataclass(frozen=True)
class Shape:
    """A product of dit.cu, and its layouts by the most tiles each is good for on an H200, with and without wgmma."""

    inputs: int
    outputs: int
    finish: int
    wgmma_layouts: tuple[tuple[int, Layout], ...]
    warp_layouts: tuple[tuple[int, WarpLayout], ...]
    normalized: bool = False
    fp8: bool = False

    @property
    def layouts(self) -> tuple[tuple[int, Layout | WarpLayout], ...]:
        return self.wgmma_layouts if kernel_target().wgmma else self.warp_layouts

    def layout(self, tiles: int) -> Layout | WarpLayout:
        return pick(self.layouts, tiles, processor_count())


ANY = 1 << 30
WARP_LAYOUTS = ((ANY, WarpLayout(128, 1, 4, 4, 2, 4)),)
QUERY_KEY_VALUE = Shape(
    1024,
    3072,
    ROTARY,
    ((11, Layout(256, 1, 4, 1)), (ANY, Layout(256, 2, 4, 1))),
    WARP_LAYOUTS,
    normalized=True,
)
QUERY_KEY_VALUE_FP8 = Shape(
    1024,
    3072,
    ROTARY,
    ((11, Layout(256, 1, 6, 2)), (ANY, Layout(256, 1, 4, 1))),
    ((32, WarpLayout(128, 1, 2, 2, 2, 2)), (ANY, WarpLayout(256, 1, 4, 2, 2, 2))),
    normalized=True,
    fp8=True,
)
GATED_LAYOUTS = (
    (16, Layout(128, 1, 8)),
    (33, Layout(256, 1, 5)),
    (66, Layout(256, 2, 4)),
    (88, Layout(128, 1, 4)),
    (ANY, Layout(256, 2, 4)),
)
ATTENTION_OUT = Shape(1024, 1024, GATED, GATED_LAYOUTS, WARP_LAYOUTS)
EXPAND = Shape(
    1024,
    2048,
    GELU,
    ((8, Layout(128, 1, 6, 2)), (16, Layout(256, 1, 4, 1)), (ANY, Layout(256, 2, 4, 1))),
    WARP_LAYOUTS,
    normalized=True,
)
REDUCE = Shape(2048, 1024, GATED, GATED_LAYOUTS, WARP_LAYOUTS)
ENTER = Shape(PADDED_MEL, 1024, ADDED, ((ANY, Layout(128, 1, 2)),), WARP_LAYOUTS)
LEAVE = Shape(1024, PADDED_MEL, PLAIN, ((ANY, Layout(128, 1, 6, 2)),), WARP_LAYOUTS, normalized=True)
# note (XXXXRT666): warpgroups a block, slots and taps a slot, by the most tiles on an H200.
POSITION_LAYOUTS = ((36, (1, 3, 4)), (ANY, (2, 3, 2)))
# note (XXXXRT666): without wgmma, how many units of 16 inputs the weights are ahead.
WARP_POSITION_AHEAD = ((22, 4), (ANY, 2))


@functools.cache
def position_kernel(tiles: int, last: bool) -> tuple[Kernel, int]:
    """The kernel for that many tiles, and how many of them a block takes."""
    if kernel_target().wgmma:
        groups, ring, span = pick(POSITION_LAYOUTS, tiles, processor_count())
        layout: tuple[str, ...]
        layout = f"RING={ring}", f"SPAN={span}"
        threads, wgmma = groups * 128 + 32, HIDDEN_CHANNELS // POSITION_GROUPS
    else:
        groups, layout = 1, (f"UN={pick(WARP_POSITION_AHEAD, tiles, processor_count())}",)
        threads, wgmma = groups * 128, 0
    defines = "TAPS=32", f"LAST={int(last)}", f"WG={groups}", *layout
    return Kernel(SOURCE, "position", *defines, threads=threads, wgmma=wgmma), groups


@functools.cache
def product_kernel(shape: Shape, layout: Layout | WarpLayout) -> Kernel:
    return Kernel(
        SOURCE,
        "project",
        f"INPUTS={shape.inputs}",
        f"OUTPUTS={shape.outputs}",
        f"OUT={layout.outputs}",
        f"NORM={int(shape.normalized)}",
        f"FINISH={shape.finish}",
        f"FP8={int(shape.fp8)}",
        *layout.defines(shape.normalized),
        threads=layout.threads(shape.normalized),
        wgmma=layout.wgmma,
    )


def by_unit(fragments: torch.Tensor, width: int) -> torch.Tensor:
    """pack_fragments of [outputs, inputs] to [blocks of width outputs, units of 16 inputs, width / 16, 32, 8]."""
    return fragments.unflatten(0, (-1, width // 16)).transpose(1, 2).contiguous()


class Product:
    """One weight matrix, packed once for every width that a block of its layouts has."""

    def __init__(self, shape: Shape, weight: torch.Tensor, bias: torch.Tensor, scale: float = 1.0) -> None:
        outputs, inputs = weight.shape
        weight = F.pad(weight, (0, shape.inputs - inputs, 0, shape.outputs - outputs))
        self.shape = shape
        self.bias = F.pad(bias, (0, shape.outputs - outputs))
        self.scale = scale
        widths = {layout.outputs for _, layout in shape.layouts}
        if kernel_target().wgmma:
            channels = 16 if shape.fp8 else 8
            self.weights = {
                width: weight.view(-1, width, shape.inputs // 64, 64 // channels, channels)
                .permute(0, 2, 3, 1, 4)
                .contiguous()
                for width in widths
            }
        else:
            fragments = pack_fp8_fragments(weight) if shape.fp8 else pack_fragments(weight)
            self.weights = {width: by_unit(fragments, width) for width in widths}


def quantized_projection(attention: SelfAttention) -> Product:
    """The queries, keys and values of an attention that has FP8 weights."""
    assert attention.fused_projection is not None and attention.fp8_projection is not None
    weight, bias = attention.fused_projection
    if kernel_target().wgmma:
        quantized, _, scale = attention.fp8_projection
        return Product(QUERY_KEY_VALUE_FP8, quantized.t().contiguous(), bias, float(scale))
    else:
        # note (XXXXRT666): no FP16 sum overflows with this scale. The weights of V5turbo and V5dev still span enough of E4M3 to lose no more than with the largest scale (2.6%).
        weight = weight.float()
        most = weight.abs().unflatten(1, (-1, FP16_SUMMED_INPUTS)).sum(2).amax()
        scale = most * FP8_INPUT_BOUND / torch.finfo(torch.float16).max
        quantized = (weight / scale).clamp_(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
        return Product(QUERY_KEY_VALUE_FP8, quantized, bias, float(scale))


@dataclass(frozen=True)
class Place:
    """What a launch works on: at most `capacity` tiles, listed in `tiles`, of the rows in `rows`."""

    capacity: int
    row_tiles: int
    rows: torch.Tensor
    tiles: torch.Tensor


@dataclass(frozen=True)
class Schedule:
    """One way to integrate: the modulations of its steps, the row distance between a sentence and its copy without guidance (0 when unguided), how many sets of keys and values a voice needs, how many blocks run on every step, and the captured graphs: of the steps by their number of tiles and of what comes before them by the number of sentences."""

    flow_steps: int
    guidance_rate: float
    branches: int
    apart: int
    voice_sets: int
    block_modulations: list[list[list[torch.Tensor]]]
    final_modulations: list[list[torch.Tensor]]
    front_blocks: int
    graphs: dict[int, torch.cuda.CUDAGraph]
    start_graphs: dict[int, torch.cuda.CUDAGraph]


@dataclass(frozen=True)
class Context:
    """What the first `frames` frames of a voice leave to the frames after them: for each block of the text embedding the last inputs of its convolution [blocks, 3, 512] and the squared norms so far [blocks, 1024], and the last inputs of the position convolutions [branches, 30, 1024]."""

    frames: int
    left: torch.Tensor
    squares: torch.Tensor
    near: torch.Tensor


@dataclass(frozen=True)
class Voice:
    """Keys and values [branches, sets, blocks, tiles, strips, 64, 8] and the contexts of a first and of a later chunk."""

    keys: torch.Tensor
    first: Context
    later: Context


def tiled(states: torch.Tensor, tiles: int) -> torch.Tensor:
    """[rows, frames, channels] to [rows, tiles, channels / 8, 64, 8]."""
    rows, frames, channels = states.shape
    states = F.pad(states, (0, 0, 0, tiles * TILE - frames))
    return states.view(rows, tiles, TILE, channels // 8, 8).transpose(2, 3)


def embed_text(
    embedding: TextEmbedding,
    conditioning: torch.Tensor,
    valid_mask: torch.Tensor | None,
    starts: torch.Tensor,
    context: tuple[torch.Tensor, torch.Tensor] | None,
    kept_frames: tuple[int, ...] = (),
) -> tuple[torch.Tensor, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """Text embedding of [rows, frames, channels], of which row i follows starts[i] frames seen before.

    Those have left a context, the first two tensors of a Context with a row for every sentence. kept_frames asks for the contexts after that many of the frames given here."""
    rows, frames, channels = conditioning.shape
    positions = starts[:, None] + torch.arange(frames, device=conditioning.device)
    positions = positions.clamp(max=TEXT_MAX_POSITIONS - 1)
    states = conditioning + embedding.sinusoidal_positions[positions].to(conditioning.dtype)
    kept: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {count: [] for count in kept_frames}
    empty = states.new_zeros(rows, TEXT_REACH, channels)
    for index, block in enumerate(embedding.text_blocks):
        if valid_mask is not None:
            states = states * valid_mask
        else:
            pass
        left = context[0][:, index] if context is not None else empty
        mixed = F.conv1d(
            torch.cat((left, states, empty), 1).transpose(1, 2),
            block.dwconv.weight,
            block.dwconv.bias,
            groups=channels,
        ).transpose(1, 2)
        mixed = F.gelu(block.pwconv1(block.norm(mixed)))
        if valid_mask is not None:
            mixed = mixed * valid_mask
        else:
            pass
        squares = mixed.float().square()
        for count, blocks in kept.items():
            before = torch.cat((empty, states[:, :count]), 1)[:, -TEXT_REACH:]
            blocks.append((before, squares[:, :count].sum(1)))
        total = squares.sum(1, keepdim=True)
        if context is not None:
            total = total + context[1][:, index, None]
        else:
            pass
        norms = total.sqrt()
        relative = (norms / (norms.mean(-1, keepdim=True) + GLOBAL_RESPONSE_NORM_EPSILON)).to(mixed.dtype)
        mixed = block.grn.gamma * (mixed * relative) + block.grn.beta + mixed
        states = states + block.pwconv2(mixed)
    contexts = {
        count: (torch.stack([left for left, _ in blocks], 1), torch.stack([squares for _, squares in blocks], 1))
        for count, blocks in kept.items()
    }
    return states, contexts


class FlowSampler:
    """The packed weights and the buffers of the transformer. Schedules that are captured run all their steps in one CUDA graph."""

    @torch.inference_mode()
    def __init__(
        self,
        estimator: DiffusionTransformer,
        *,
        max_rows: int,
        cache: BlockCacheConfig,
    ) -> None:
        """max_rows counts a guided sentence twice."""
        self.estimator = estimator
        self.cache = cache
        # note (XXXXRT666): guidance needs two rows, whatever the batch size.
        self.max_rows = rows = max(2, max_rows)
        weight = estimator.proj_out.weight
        self.device, self.dtype = weight.device, weight.dtype
        self.schedules = TensorLruCache[Schedule](max_bytes=SCHEDULE_CACHE_BYTES, max_items=MAX_SCHEDULES)
        self.pack_weights()
        tiles = max(rows * ROW_TILES, 2 * VOICE_ROW_TILES)
        half = functools.partial(torch.zeros, dtype=torch.float16, device=self.device)
        strips = HIDDEN_CHANNELS // 8
        self.condition = half(tiles, strips, TILE, 8)
        self.entered = half(tiles, strips, TILE, 8)
        self.convolved = half(tiles, strips, TILE, 8)
        self.hidden = half(tiles, strips, TILE, 8)
        self.projected = half(tiles, 3 * strips, TILE, 8)
        self.attended = half(tiles, strips, TILE, 8)
        self.expanded = half(tiles, 2 * strips, TILE, 8)
        self.velocity = half(tiles, PADDED_MEL // 8, TILE, 8)
        self.noisy = half(tiles, PADDED_MEL // 8, TILE, 8)
        self.mel = torch.zeros(tiles, PADDED_MEL // 8, TILE, 8, device=self.device)
        frames, blocks = (ROW_TILES - 1) * TILE, estimator.text_embed.text_blocks
        self.features = half(rows, frames, TEXT_CHANNELS)
        self.tail_mel = half(rows, TAIL_FRAMES, MEL_CHANNELS)
        self.noise = torch.zeros(rows, MEL_CHANNELS, frames, device=self.device)
        self.left = half(rows, len(blocks), TEXT_REACH, TEXT_CHANNELS)
        self.squares = torch.zeros(rows, len(blocks), blocks[0].pwconv1.out_features, device=self.device)
        self.near = half(rows, 2, NEAR_FRAMES, HIDDEN_CHANNELS)
        gated = [layout for shape in (ATTENTION_OUT, REDUCE) for _, layout in shape.layouts]
        parts = max(POSITION_GROUPS, *(HIDDEN_CHANNELS // layout.sum_channels for layout in gated))
        self.sums = torch.zeros(tiles, parts, TILE, 2, device=self.device)
        if cache.mode != "off":
            self.front, self.middle_added, self.front_added = (half(tiles, strips, TILE, 8) for _ in range(3))
            self.change = torch.zeros(tiles, 2, device=self.device)
            self.work_list = torch.zeros(1 + tiles, dtype=torch.int32, device=self.device)
            self.compare, self.choose, self.settle = (
                Kernel(SOURCE, name, "CACHE=1") for name in ("compare", "choose", "settle")
            )
        else:
            pass
        self.phases = torch.view_as_real(
            compute_rotary_phases(REFERENCE_FRAMES + ROW_TILES * TILE, self.device)
        ).contiguous()
        self.null = ctypes.c_void_p(0)
        # note (XXXXRT666): the rows, the tiles, and the tiles with the one before each target, for the first convolution.
        self.control = torch.zeros(ROW_FIELDS * rows + 2 * (1 + tiles), dtype=torch.int32, device=self.device)
        self.row_table, self.tile_list, self.near_list = self.control.split((ROW_FIELDS * rows, 1 + tiles, 1 + tiles))
        wgmma = kernel_target().wgmma
        self.attend = Kernel(
            SOURCE,
            "attend",
            "QUERIES=1",
            "RING=2",
            threads=160 if wgmma else 128,
            wgmma=HEAD_CHANNELS if wgmma else 0,
        )
        self.integrate = Kernel(SOURCE, "integrate", "STEP=1")

    @torch.inference_mode()
    def schedule(self, flow_steps: int, guidance_rate: float) -> Schedule:
        key = flow_steps, guidance_rate
        schedule = self.schedules.get(key)
        if schedule is None:
            modulations = self.estimator.step_modulations(flow_steps, self.device)
            branches = 2 if guidance_rate > MIN_GUIDANCE_RATE else 1
            schedule = Schedule(
                flow_steps,
                guidance_rate,
                branches,
                # note (XXXXRT666): the same for every batch, since the graphs hold it.
                self.max_rows // 2 if branches == 2 else 0,
                min(MAX_VOICE_SETS, -(-flow_steps // STEPS_PER_VOICE_SET)),
                [[list(block) for block in step] for step in modulations.blocks.contiguous()],
                [list(step) for step in modulations.final.contiguous()],
                self.cache.front_block_count(flow_steps),
                {},
                {},
            )
            self.schedules.put(key, schedule)
        else:
            pass
        return schedule

    def pack_weights(self) -> None:
        estimator = self.estimator
        mel_weight = estimator.input_embed.proj.weight[:, :MEL_CHANNELS]
        self.enter = Product(ENTER, mel_weight, mel_weight.new_zeros(HIDDEN_CHANNELS))
        self.leave = Product(LEAVE, estimator.proj_out.weight, estimator.proj_out.bias)
        self.blocks: list[tuple[Product, Product, Product, Product]] = []
        for block in estimator.transformer_blocks:
            assert block.attn.fused_projection is not None
            weight, bias = block.attn.fused_projection
            if block.attn.fp8_projection is not None:
                projection = quantized_projection(block.attn)
            else:
                projection = Product(QUERY_KEY_VALUE, weight, bias)
            (up, _), _, down = block.ff.ff
            out = block.attn.to_out[0]
            self.blocks.append(
                (
                    projection,
                    Product(ATTENTION_OUT, out.weight, out.bias),
                    Product(EXPAND, up.weight, up.bias),
                    Product(REDUCE, down.weight, down.bias),
                )
            )
        self.convolutions = []
        for index in (0, 2):
            convolution = estimator.input_embed.conv_pos_embed.conv1d[index]
            # note (XXXXRT666): 31 taps and one of zeros, an even number for the kernel.
            channels = HIDDEN_CHANNELS // POSITION_GROUPS
            weight = convolution.weight.view(POSITION_GROUPS, channels, channels, POSITION_KERNEL_SIZE)
            weight = F.pad(weight, (0, 1)).transpose(2, 3)
            if kernel_target().wgmma:
                weight = weight.unflatten(3, (-1, 8)).permute(0, 2, 3, 1, 4).contiguous()
            else:
                weight = by_unit(pack_fragments(weight.reshape(POSITION_GROUPS * channels, -1)), channels)
            self.convolutions.append((weight, convolution.bias))

    def project(
        self,
        product: Product,
        place: Place,
        source: torch.Tensor,
        out: torch.Tensor,
        *,
        hidden: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
        shift: torch.Tensor | None = None,
        parts: int = 0,
    ) -> int:
        """Returns the number of parts in which the sums of each token were left for the next layer norm."""
        shape = product.shape
        layout = shape.layout(place.capacity)
        product_kernel(shape, layout)(
            (-(-place.capacity // layout.groups), shape.outputs // layout.outputs),
            source,
            product.weights[layout.outputs],
            product.bias,
            out,
            hidden if hidden is not None else self.null,
            gate if gate is not None else self.null,
            self.sums,
            parts,
            scale if scale is not None else self.null,
            shift if shift is not None else self.null,
            self.sums,
            place.tiles,
            place.rows,
            self.phases,
            place.row_tiles,
            product.scale,
        )
        return shape.outputs // layout.sum_channels

    def embed(self, place: Place, near: Place) -> int:
        """Noisy mel and condition through the position convolutions into self.entered."""
        self.project(self.enter, place, self.noisy, self.entered, hidden=self.condition)
        for index, (source, out, where) in enumerate(
            ((self.entered, self.convolved, near), (self.convolved, self.entered, place))
        ):
            weight, bias = self.convolutions[index]
            kernel, groups = position_kernel(where.capacity, index == 1)
            grid = -(-where.capacity // groups), POSITION_GROUPS
            kernel(grid, source, weight, bias, out, self.entered, self.sums, where.tiles, where.rows, where.row_tiles)
        return POSITION_GROUPS

    def run_block(
        self,
        schedule: Schedule,
        place: Place,
        step: int,
        index: int,
        parts: int,
        source: torch.Tensor,
        out: torch.Tensor,
        keys: torch.Tensor | None = None,
    ) -> int:
        """One block from source to out, which may be the same. keys [rows, tiles, strips, 64, 8] receives the keys and values of a voice."""
        shift, scale, gate, late_shift, late_scale, late_gate = schedule.block_modulations[step][index]
        projection, attention_out, up, down = self.blocks[index]
        self.project(projection, place, source, self.projected, scale=scale, shift=shift, parts=parts)
        if keys is not None:
            rows, tiles = keys.shape[:2]
            projected = self.projected[: rows * place.row_tiles].unflatten(0, (rows, -1))
            keys.copy_(projected[:, 1 : 1 + tiles, HIDDEN_CHANNELS // 8 :])
        else:
            pass
        voice_set = step * schedule.voice_sets // schedule.flow_steps
        offset = (voice_set * BLOCK_COUNT + index) * VOICE_TILES * 2 * HIDDEN_CHANNELS * TILE * 2
        self.attend(
            (place.capacity, HIDDEN_CHANNELS // HEAD_CHANNELS),
            self.projected,
            self.attended,
            ctypes.c_void_p(offset),
            place.tiles,
            place.rows,
            place.row_tiles,
        )
        parts = self.project(attention_out, place, self.attended, out, hidden=source, gate=gate)
        self.project(up, place, out, self.expanded, scale=late_scale, shift=late_shift, parts=parts)
        return self.project(down, place, self.expanded, out, hidden=out, gate=late_gate)

    def run_blocks(self, schedule: Schedule, place: Place, step: int, parts: int) -> int:
        """All blocks from self.entered to self.hidden, or what they added last time for the rows whose front blocks add almost the same."""
        source = self.entered
        work = place
        front_blocks = schedule.front_blocks
        # note (XXXXRT666): the buffers still hold what an earlier chunk left, so the first step fills them whatever the setting
        full_steps = max(1, self.cache.warmup_steps)
        for index in range(BLOCK_COUNT):
            if index == front_blocks > 0:
                # note (XXXXRT666): the kernels take the sampled frames of each tile, and a longer stride would leave none to compare
                stride = min(self.cache.downsample, TILE)
                shared = place.tiles, place.rows, place.row_tiles, stride
                self.compare((place.capacity,), self.entered, self.front, self.front_added, self.change, *shared)
                self.choose(
                    (1,),
                    self.change,
                    place.rows,
                    self.work_list,
                    self.max_rows,
                    place.row_tiles,
                    int(step < full_steps),
                    self.cache.threshold,
                )
                work = Place(place.capacity, place.row_tiles, place.rows, self.work_list)
            else:
                pass
            out = self.front if index < front_blocks else self.hidden
            parts = self.run_block(schedule, work, step, index, parts, source, out)
            source = out
        if front_blocks > 0:
            self.settle(
                (place.capacity, CACHE_SLICES),
                self.entered,
                self.front,
                self.hidden,
                self.middle_added,
                self.front_added,
                self.sums,
                *shared,
            )
            return CACHE_SLICES
        else:
            return parts

    def start(self, schedule: Schedule, rows: int) -> None:
        """Condition, noise and the frames before the target, out of what sample() has uploaded for the first `rows` sentences."""
        estimator = self.estimator
        frames = self.features.shape[1]
        # note (XXXXRT666): the first columns of a row that upload_rows writes.
        tokens, seen, still = self.row_table.view(-1, ROW_FIELDS)[:rows, :3].unbind(1)
        index = torch.arange(frames, device=self.device)
        going_on = (index < still[:, None])[..., None]
        text, _ = embed_text(
            estimator.text_embed,
            self.features[:rows],
            (index < tokens[:, None])[..., None],
            seen,
            (self.left[:rows], self.squares[:rows]),
        )
        prompt = self.tail_mel[:rows] * going_on[:, :TAIL_FRAMES]
        prompt = F.pad(prompt, (0, 0, 0, frames - TAIL_FRAMES))
        noise = self.noise[:rows].transpose(1, 2) * NOISE_TEMPERATURE * ~going_on
        noise = tiled(F.pad(noise, (0, PADDED_MEL - MEL_CHANNELS)), ROW_TILES - 1)
        near = F.pad(self.near[:rows], (0, 0, TILE - NEAR_FRAMES, 0))
        for branch in range(schedule.branches):
            first = branch * schedule.apart * ROW_TILES
            condition, entered, noisy = (
                buffer[first : first + rows * ROW_TILES].unflatten(0, (rows, -1))
                for buffer in (self.condition, self.entered, self.noisy)
            )
            states = estimator.input_embed.project_condition(prompt if branch == 0 else torch.zeros_like(prompt), text)
            condition[:, 1:] = tiled(states, ROW_TILES - 1)
            entered[:, 0] = tiled(near[:, branch], 1)[:, 0]
            noisy[:, 1:] = noise.to(self.dtype)
        self.mel[: rows * ROW_TILES].unflatten(0, (rows, -1))[:, 1:] = noise

    def run_steps(self, schedule: Schedule, capacity: int) -> None:
        place = Place(capacity, ROW_TILES, self.row_table, self.tile_list)
        near = Place(capacity + min(capacity, self.max_rows), ROW_TILES, self.row_table, self.near_list)
        for step in range(schedule.flow_steps):
            parts = self.run_blocks(schedule, place, step, self.embed(place, near))
            scale, shift = schedule.final_modulations[step]
            self.project(self.leave, place, self.hidden, self.velocity, scale=scale, shift=shift, parts=parts)
            self.integrate(
                (place.capacity,),
                self.velocity,
                self.mel,
                self.noisy,
                place.tiles,
                place.rows,
                place.row_tiles,
                schedule.apart,
                1 / schedule.flow_steps,
                schedule.guidance_rate,
            )

    @torch.inference_mode()
    def capture(self, schedule: Schedule) -> None:
        """One graph for every number of tiles in CAPACITIES that a batch can reach, and one to start every power of two of sentences."""
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        pool = torch.cuda.graph_pool_handle()
        most = self.max_rows * (ROW_TILES - 1)
        for capacity in (*(size for size in CAPACITIES if size < most), most):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=pool, capture_error_mode="thread_local"):
                self.run_steps(schedule, capacity)
            schedule.graphs[capacity] = graph
        sentences = self.max_rows // schedule.branches
        for rows in (*(1 << power for power in range((sentences - 1).bit_length())), sentences):
            # note (XXXXRT666): the libraries behind PyTorch's operators set themselves up on their first call, which a capture does not allow.
            self.start(schedule, rows)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream, pool=pool, capture_error_mode="thread_local"):
                self.start(schedule, rows)
            schedule.start_graphs[rows] = graph

    def upload_rows(self, rows: list[tuple[int, int, int, int, int]], row_tiles: int) -> int:
        """Upload (row, tokens, prefix, still tokens, address of the voice) of every row and the lists of their tiles, and return the number of tiles."""
        table = bytearray(self.row_table.numel() * 4)
        tiles: list[int] = []
        near: list[int] = []
        for row, tokens, prefix, still, address in rows:
            struct.pack_into("<iiiiQ", table, row * ROW_FIELDS * 4, tokens, prefix, still, 0, address)
            first = row * row_tiles
            own = range(first + 1, first + 1 + -(-tokens // TILE))
            tiles.extend(own)
            near.append(first)
            near.extend(own)
        values = torch.zeros(self.control.shape, dtype=torch.int32)
        values[: self.row_table.numel()] = torch.frombuffer(table, dtype=torch.int32)
        for start, items in ((self.row_table.numel(), tiles), (self.row_table.numel() + self.tile_list.numel(), near)):
            values[start : start + 1 + len(items)] = torch.tensor([len(items), *items], dtype=torch.int32)
        self.control.copy_(values, non_blocking=True)
        return len(tiles)

    @torch.inference_mode()
    def prepare_voice(self, schedule: Schedule, features: torch.Tensor, mel: torch.Tensor) -> Voice:
        """features [1, 512, frames] and normalized mel [1, 100, frames] of a reference of at most 500 frames."""
        estimator = self.estimator
        dtype, branches = self.dtype, schedule.branches
        frames = mel.shape[-1]
        assert 0 < frames <= REFERENCE_FRAMES, frames
        # note (XXXXRT666): the reference is followed by a noised copy of itself, since its keys and values differ when nothing is left to generate. Without the copy V5dev loses 0.005 of speaker similarity.
        conditioning = features.transpose(1, 2).to(dtype).repeat(1, 2, 1)
        clean = mel.transpose(1, 2)
        prompt = torch.cat((clean, torch.zeros_like(clean)), 1).to(dtype)
        kept_frames = frames, max(0, frames - TAIL_FRAMES)
        start = torch.zeros(1, dtype=torch.long, device=self.device)
        text, contexts = embed_text(estimator.text_embed, conditioning, None, start, None, kept_frames)
        condition = [estimator.input_embed.project_condition(prompt, text)]
        if branches == 2:
            condition.append(estimator.input_embed.project_condition(torch.zeros_like(prompt), text))
        else:
            pass
        states = torch.cat(condition)
        row_tiles = VOICE_ROW_TILES
        used_tiles = self.upload_rows([(row, 2 * frames, 0, 0, 0) for row in range(branches)], row_tiles)
        place = Place(used_tiles, row_tiles, self.row_table, self.tile_list)
        used = branches * row_tiles
        for buffer in (self.condition, self.entered, self.convolved):
            buffer[:used].zero_()
        self.condition[:used].unflatten(0, (branches, -1))[:, 1:] = tiled(states, row_tiles - 1)
        noise = torch.randn(
            clean.shape, device=self.device, generator=torch.Generator(device=self.device).manual_seed(0)
        )
        sets, steps = schedule.voice_sets, schedule.flow_steps
        keys = torch.zeros(
            branches,
            sets,
            BLOCK_COUNT,
            VOICE_TILES,
            2 * HIDDEN_CHANNELS // 8,
            TILE,
            8,
            dtype=torch.float16,
            device=self.device,
        )
        for index in range(sets):
            step = (2 * index + 1) * steps // (2 * sets)
            time = step / steps
            noisy = torch.zeros(1, 2 * frames, PADDED_MEL, device=self.device)
            noisy[:, frames:, :MEL_CHANNELS] = (1 - time) * NOISE_TEMPERATURE * noise + time * clean
            self.noisy[:used].unflatten(0, (branches, -1))[:, 1:] = tiled(noisy, row_tiles - 1).to(dtype)
            parts = self.embed(place, place)
            for block in range(BLOCK_COUNT):
                source = self.hidden if block else self.entered
                parts = self.run_block(schedule, place, step, block, parts, source, self.hidden, keys[:, index, block])
        padded = F.pad(states, (0, 0, NEAR_FRAMES, 0))
        first, later = (
            Context(count, left[0], squares[0], padded[:, count : count + NEAR_FRAMES].clone())
            for count, (left, squares) in contexts.items()
        )
        return Voice(keys, first, later)

    @torch.inference_mode()
    def sample(
        self,
        schedule: Schedule,
        voices: list[Voice],
        features: torch.Tensor,
        lengths: list[int],
        generators: list[torch.Generator | None],
        previous: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Mel [rows, 100, frames] of target features [rows, 512, frames]. previous holds the features and the mel of the last chunk's end, which this one goes on from."""
        rows, _, frames = features.shape
        tail = previous[0].shape[-1] if previous is not None else 0
        contexts = [voice.later if tail else voice.first for voice in voices]
        self.features[:rows, tail : tail + frames].copy_(features.transpose(1, 2))
        if previous is not None:
            self.features[:rows, :tail].copy_(previous[0].transpose(1, 2))
            self.tail_mel[:rows].copy_(previous[1].transpose(1, 2))
        else:
            pass
        torch.stack([context.left for context in contexts], out=self.left[:rows])
        torch.stack([context.squares for context in contexts], out=self.squares[:rows])
        torch.stack([context.near for context in contexts], out=self.near[:rows, : schedule.branches])
        tokens = [tail + length for length in lengths]
        self.noise[:rows, :, : tail + frames].copy_(sample_noise(MEL_CHANNELS, tokens, generators, self.device))
        used_tiles = self.upload_rows(
            [
                (branch * schedule.apart + row, tokens[row], contexts[row].frames, tail, voice.keys[branch].data_ptr())
                for branch in range(schedule.branches)
                for row, voice in enumerate(voices)
            ],
            ROW_TILES,
        )
        if schedule.graphs:
            next(graph for capacity, graph in schedule.start_graphs.items() if capacity >= rows).replay()
            next(graph for capacity, graph in schedule.graphs.items() if capacity >= used_tiles).replay()
        else:
            self.start(schedule, rows)
            self.run_steps(schedule, used_tiles)
        mel = self.mel[: rows * ROW_TILES].unflatten(0, (rows, -1))[:, 1:].transpose(2, 3)
        return mel.reshape(rows, -1, PADDED_MEL)[:, tail : tail + frames, :MEL_CHANNELS].transpose(1, 2)

    def synthesize(
        self,
        schedule: Schedule,
        voices: list[Voice],
        features: torch.Tensor,
        *,
        lengths: list[int],
        generators: list[torch.Generator | None],
    ) -> torch.Tensor:
        """Normalized mel [rows, 100, frames] of target features [rows, 512, frames], sorted longest first."""
        rows, _, frames = features.shape
        assert features.shape[1] == TEXT_CHANNELS and rows * schedule.branches <= self.max_rows, features.shape
        mel = torch.zeros(rows, MEL_CHANNELS, frames, device=self.device)
        previous: tuple[torch.Tensor, torch.Tensor] | None = None
        for start in range(0, frames, CHUNK_FRAMES):
            end = min(start + CHUNK_FRAMES, frames)
            counts = [min(length, end) - start for length in lengths if length > start]
            active = len(counts)
            chunk = features[:active, :, start:end]
            if previous is not None:
                previous = previous[0][:active], previous[1][:active]
            else:
                pass
            made = self.sample(schedule, voices[:active], chunk, counts, generators[:active], previous)
            mel[:active, :, start:end] = made
            # note (XXXXRT666): later chunks go on from this chunk's last frames, which take the place of the reference's.
            previous = chunk[..., -TAIL_FRAMES:], made[..., -TAIL_FRAMES:]
        return mel
