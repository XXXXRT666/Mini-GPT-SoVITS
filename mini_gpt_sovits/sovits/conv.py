# SPDX-License-Identifier: Apache-2.0
"""Channels-last FP16 convolutions (conv.cu, resblock.cu), and the HiFi-GAN generator as a chain of them."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, ClassVar, Literal

import torch
import torch.nn.functional as F

from mini_gpt_sovits import nn
from mini_gpt_sovits.cuda_kernels.launcher import NULL, Kernel, Target, kernel_target, pack_fragments


if TYPE_CHECKING:
    from mini_gpt_sovits.sovits.decoder import Generator, ResidualBlock


STRIP_CHANNELS = 8
UNIT_CHANNELS = 16
TILE_FRAMES = 64
WARPGROUP_THREADS = 128


@dataclass(frozen=True)
class Tile:
    """How conv.cu cuts a convolution into blocks: warpgroups along the frames, 64-frame tiles of a warpgroup and 8-channel tiles of a block. Weights come ahead units of 16 input channels at a time, and ring of those chunks stay in shared memory."""

    groups: int
    frame_tiles: int
    channel_tiles: int
    ahead: int
    ring: int

    @property
    def frames(self) -> int:
        return self.groups * self.frame_tiles * TILE_FRAMES

    @property
    def channels(self) -> int:
        return self.channel_tiles * STRIP_CHANNELS

    @property
    def threads(self) -> int:
        return self.groups * WARPGROUP_THREADS

    @property
    def wgmma(self) -> int:
        return self.channels

    @property
    def defines(self) -> dict[str, int]:
        return {
            "WG": self.groups,
            "MW": self.frame_tiles,
            "NW": self.channel_tiles,
            "UN": self.ahead,
            "RING": self.ring,
        }


@dataclass(frozen=True)
class WarpTile:
    """How conv.cu cuts a convolution on GPUs without wgmma: frame_warps by output_warps warps to a block, each with frame_tiles tiles of 8 frames and output_tiles tiles of 16 output channels. ahead is as in Tile."""

    frame_warps: int
    output_warps: int
    frame_tiles: int
    output_tiles: int
    ahead: int
    wgmma: ClassVar[int] = 0

    @property
    def frames(self) -> int:
        return self.frame_warps * self.frame_tiles * 8

    @property
    def channels(self) -> int:
        return self.output_warps * self.output_tiles * 16

    @property
    def threads(self) -> int:
        return self.frame_warps * self.output_warps * 32

    @classmethod
    def for_shape(cls, outputs: int, inputs: int, target: Target) -> WarpTile:
        """64 frames by up to 192 channels, in less than 100 KB with the widest halo of the generators. Narrower windows are faster on an H200, but read the weights more often than the L2 cache of a GeForce GPU can serve."""
        tiles = -(-outputs // 16)
        # note (XXXXRT666): the first two are for residual blocks, on a 4090 and a 5090.
        if outputs == inputs and tiles == 24:
            return cls(frame_warps=2, output_warps=4, frame_tiles=4, output_tiles=3, ahead=3)
        elif outputs == inputs and tiles == 16 and target.dependent:
            return cls(frame_warps=4, output_warps=2, frame_tiles=4, output_tiles=2, ahead=4)
        elif tiles <= 3:
            return cls(frame_warps=2, output_warps=tiles, frame_tiles=8, output_tiles=1, ahead=4)
        else:
            output_warps = next(warps for warps in (6, 4, 3, 2) if tiles % (2 * warps) == 0)
            frame_tiles = 2 if inputs > 512 else 4
            return cls(frame_warps=2, output_warps=output_warps, frame_tiles=frame_tiles, output_tiles=2, ahead=4)

    @property
    def defines(self) -> dict[str, int]:
        return {
            "WF": self.frame_warps,
            "WO": self.output_warps,
            "MF": self.frame_tiles,
            "MO": self.output_tiles,
            "UN": self.ahead,
        }


@dataclass(frozen=True)
class Window:
    """How resblock.cu cuts a residual block: as Tile along the frames, with all channels in a block. keep holds a pair's input in shared memory next to its half step."""

    groups: int
    frame_tiles: int
    ahead: int
    ring: int
    keep: bool

    @property
    def frames(self) -> int:
        return self.groups * self.frame_tiles * TILE_FRAMES

    @property
    def threads(self) -> int:
        return self.groups * WARPGROUP_THREADS

    @property
    def defines(self) -> dict[str, int]:
        return {"FG": self.groups, "MW": self.frame_tiles, "UN": self.ahead, "RING": self.ring}


@dataclass(frozen=True)
class WarpWindow(WarpTile):
    """How resblock.cu cuts a residual block on GPUs without wgmma: as WarpTile, with all channels in a block."""

    keep: bool


def pack_weight(weight: torch.Tensor, *, channels: int, ahead: int) -> torch.Tensor:
    """[out, in, taps] to [block, unit, 2 strips, channels, 8 inputs] in the order of unit_strips, the units padded to whole chunks of ahead."""
    outputs, inputs, taps = weight.shape
    strips = weight.permute(0, 2, 1).reshape(outputs, taps, inputs // STRIP_CHANNELS, STRIP_CHANNELS)
    pairs = inputs // UNIT_CHANNELS
    units = strips[:, :, : pairs * 2].reshape(outputs, taps * pairs, 2, STRIP_CHANNELS)
    if strips.shape[2] % 2:
        odd = F.pad(strips[:, :, -1], (0, 0, 0, taps % 2))
        units = torch.cat([units, odd.reshape(outputs, -1, 2, STRIP_CHANNELS)], 1)
    else:
        pass
    units = F.pad(units, (0, 0, 0, 0, 0, -units.shape[1] % ahead, 0, -outputs % channels))
    return units.unflatten(0, (-1, channels)).permute(0, 2, 3, 1, 4).to(torch.float16).contiguous()


def pack_tiles(weight: torch.Tensor, *, channels: int, ahead: int) -> torch.Tensor:
    """As pack_weight, but each unit as [channels / 16, 32 lanes, 8], the A fragments of mma.sync."""
    packed = pack_weight(weight, channels=channels, ahead=ahead)
    return pack_fragments(packed.transpose(2, 3).flatten(-2).flatten(0, 2)).view(*packed.shape[:2], -1, 32, 8)


def weight_and_bias(layer: nn.Conv1d) -> tuple[torch.Tensor, torch.Tensor]:
    assert layer.bias is not None
    return layer.weight, layer.bias


class Convolution:
    """One convolution of conv.cu: its packed weights and what the kernel does with the sums."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        tile: Tile | WarpTile,
        dilation: int = 1,
        left: int = 0,
        sources: Literal[1, 3] = 1,
        leaky: bool = False,
        activate: bool = False,
        residual: bool = False,
        finish: Literal["PLAIN", "GATE", "SAMPLE", "WAVE"] = "PLAIN",
        norm: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """weight is [out, in, taps]; tile is how GPUs with wgmma cut it; left is the number of frames it reads before the current one. leaky and activate apply a leaky ReLU to the input and the output, residual adds a tensor to the output, and norm (gain, shift) first takes the layer norm of the sum of two inputs."""
        self.outputs, self.inputs, taps = weight.shape
        if isinstance(tile, Tile) and not kernel_target().wgmma:
            tile = WarpTile.for_shape(self.outputs, self.inputs, kernel_target())
        else:
            pass
        self.tile = tile
        bias = weight.new_zeros(self.outputs) if bias is None else bias
        if finish in ("GATE", "SAMPLE"):
            # note (XXXXRT666): a block takes matching channels of both halves.
            half = tile.channels // 2
            order = torch.arange(self.outputs, device=weight.device).view(2, -1, half).transpose(0, 1).flatten()
            weight, bias = weight[order], bias[order]
        else:
            pass
        pack = pack_weight if tile.wgmma else pack_tiles
        self.weight = pack(weight, channels=tile.channels, ahead=tile.ahead)
        self.blocks = self.weight.shape[0]
        self.bias = F.pad(bias, (0, self.blocks * tile.channels - self.outputs)).to(torch.float16)
        self.norm = self.bias if norm is None else torch.cat(norm).to(torch.float16)
        options = {
            "CI": self.inputs,
            "TAPS": taps,
            "DIL": dilation,
            "LEFT": left,
            "SRC": sources,
            "LEAKY": int(leaky),
            "ACT_OUT": int(activate),
            "RESIDUAL": int(residual),
            "NORM_IN": int(norm is not None),
            "FINISH": finish,
            **tile.defines,
        }
        self.kernel = Kernel(
            "conv.cu",
            "conv",
            *(f"{name}={value}" for name, value in options.items()),
            threads=tile.threads,
            wgmma=tile.wgmma,
        )

    def __call__(
        self,
        sources: list[torch.Tensor],
        out: torch.Tensor,
        lengths: torch.Tensor,
        *,
        rate: int = 1,
        residual: torch.Tensor | None = None,
        extra: torch.Tensor | None = None,
        kept: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        scale: float = 1.0,
        slope_in: float = 1.0,
        slope_out: float = 1.0,
    ) -> None:
        """Tensors are [rows, frames, channels] views whose frames may lie further apart than their channels; a row holds lengths[row] * rate frames. extra is the conditioning of GATE or the noise of SAMPLE, kept receives the normalized input, and bias [rows, channels] replaces the layer's."""
        first, second, third = sources if len(sources) == 3 else (sources[0], sources[-1], sources[0])
        rows, frames = first.shape[:2]
        self.kernel(
            (-(-frames // self.tile.frames), self.blocks, rows),
            first,
            second,
            third,
            first if residual is None else residual,
            first if extra is None else extra,
            NULL if kept is None else kept,
            out,
            self.weight,
            self.bias if bias is None else bias,
            self.norm,
            lengths,
            rate,
            frames,
            self.outputs,
            first.stride(1),
            second.stride(1),
            0 if kept is None else kept.stride(1),
            0 if residual is None else residual.stride(1),
            out.stride(1),
            0 if extra is None else extra.stride(-2),
            0 if bias is None else bias.stride(0),
            scale,
            slope_in,
            slope_out,
        )


class ResidualPairs:
    """Consecutive (dilated convolution, convolution, residual) pairs of a residual block in one launch of resblock.cu."""

    def __init__(self, layers: list[nn.Conv1d], window: Window | WarpWindow) -> None:
        channels, _, taps = layers[0].weight.shape
        dilations = [layer.dilation[0] for layer in layers]
        if isinstance(window, Window):
            wgmma = channels
            packed = [pack_weight(layer.weight, channels=channels, ahead=window.ahead) for layer in layers]
        else:
            wgmma = 0
            packed = [pack_tiles(layer.weight, channels=window.channels, ahead=window.ahead) for layer in layers]
        self.weight = torch.cat(packed)
        self.bias = torch.cat([weight_and_bias(layer)[1] for layer in layers]).to(torch.float16)
        # note (XXXXRT666): each convolution after the first loses its halo from the window.
        self.frames = window.frames - (taps - 1) * sum(dilations[1:])
        options = {
            "C": channels,
            "TAPS": taps,
            "DILS": ",".join(map(str, dilations)),
            "KEEP": int(window.keep),
            **window.defines,
        }
        self.kernel = Kernel(
            "resblock.cu",
            "resblock",
            *(f"{name}={value}" for name, value in options.items()),
            threads=window.threads,
            wgmma=wgmma,
        )

    def __call__(
        self, state: torch.Tensor, out: torch.Tensor, lengths: torch.Tensor, *, rate: int, slope: float
    ) -> None:
        rows, frames = state.shape[:2]
        grid = -(-frames // self.frames), rows
        self.kernel(grid, state, out, self.weight, self.bias, lengths, rate, frames, slope)


def convolution_tile(outputs: int, inputs: int) -> Tile:
    """The fastest block of each shape in the released generators (H200)."""
    wide = 24 if outputs % 192 == 0 else 16
    if inputs >= 512:
        return Tile(groups=1, frame_tiles=1, channel_tiles=wide, ahead=4, ring=3)
    elif inputs >= 256 and outputs > inputs:
        return Tile(groups=2, frame_tiles=1, channel_tiles=wide, ahead=4, ring=3)
    elif inputs >= 256:
        return Tile(groups=1, frame_tiles=2, channel_tiles=16, ahead=6, ring=3)
    elif inputs >= 128:
        return Tile(groups=2, frame_tiles=1, channel_tiles=16 if outputs % 96 else 12, ahead=4, ring=3)
    elif inputs >= 64:
        return Tile(groups=1, frame_tiles=2, channel_tiles=outputs // STRIP_CHANNELS, ahead=4, ring=3)
    else:
        return Tile(groups=2, frame_tiles=2, channel_tiles=outputs // STRIP_CHANNELS, ahead=4, ring=3)


def warp_window(channels: int, target: Target) -> tuple[WarpWindow, int]:
    """As residual_window, for GPUs without wgmma: the fastest on a 5090, or on a 4090 without dependent launch."""
    if channels >= 192:
        tile = 2, 6, 8, 2, 3
    elif channels >= 128:
        tile = 4, 4, 4, 2, 4
    elif channels >= 96:
        tile = 4, 3, 8, 2, 3
    elif channels >= 64:
        tile = (4, 2, 4, 2, 4) if target.dependent else (2, 2, 8, 2, 3)
    elif channels >= 48:
        tile = 4, 1, 4, 3, 3
    elif channels > 16:
        tile = 4, 1, 8, 2, 3
    else:
        tile = 4, 1, 8, 1, 4
    return WarpWindow(*tile, keep=False), 1


def residual_window(channels: int, taps: int) -> tuple[Window | WarpWindow, int] | None:
    """The fastest window of a fused residual block and the pairs it takes at once (H200). From 256 channels on, one convolution a launch is faster."""
    if channels >= 256:
        return None
    elif not kernel_target().wgmma:
        return warp_window(channels, kernel_target())
    elif channels >= 128:
        return Window(groups=2, frame_tiles=1, ahead=4, ring=3, keep=False), 1
    elif channels >= 64:
        return Window(groups=2, frame_tiles=2, ahead=6, ring=3, keep=False), 1
    elif channels >= 32:
        return Window(groups=2, frame_tiles=4 if taps > 3 else 2, ahead=9, ring=3, keep=False), 1
    elif taps > 7:
        return Window(groups=2, frame_tiles=4, ahead=9, ring=2, keep=True), 3
    elif taps > 3:
        return Window(groups=2, frame_tiles=4, ahead=6, ring=6, keep=True), 3
    else:
        return Window(groups=1, frame_tiles=4, ahead=6, ring=4, keep=True), 3


class SeparatePair:
    """A dilated convolution and the one after it as two launches."""

    def __init__(self, dilated: nn.Conv1d, plain: nn.Conv1d) -> None:
        tile = convolution_tile(*dilated.weight.shape[:2])
        self.dilated = Convolution(
            dilated.weight,
            dilated.bias,
            tile=tile,
            dilation=dilated.dilation[0],
            left=dilated.padding[0],
            leaky=True,
            activate=True,
        )
        self.plain = Convolution(plain.weight, plain.bias, tile=tile, left=plain.padding[0], residual=True)

    def __call__(
        self, state: torch.Tensor, out: torch.Tensor, lengths: torch.Tensor, *, rate: int, slope: float
    ) -> None:
        half = torch.empty_like(state)
        self.dilated([state], half, lengths, rate=rate, slope_in=slope, slope_out=slope)
        self.plain([half], out, lengths, rate=rate, residual=state)


def residual_steps(block: ResidualBlock) -> Iterable[SeparatePair | ResidualPairs]:
    pairs = list(zip(block.convs1, block.convs2, strict=True))
    channels, _, taps = pairs[0][0].weight.shape
    choice = residual_window(channels, taps)
    if choice is None:
        return [SeparatePair(*pair) for pair in pairs]
    else:
        window, count = choice
        return [ResidualPairs([layer for pair in group for layer in pair], window) for group in batched(pairs, count)]


def upsampling_weight(layer: nn.ConvTranspose1d) -> tuple[torch.Tensor, int]:
    """A transposed convolution as an ordinary one whose outputs are the stride new frames of each input frame: its weight [stride * out, in, taps] and the frames it reads before the current one."""
    weight = layer.weight  # [in, out, kernel]
    inputs, outputs, size = weight.shape
    stride, padding = layer.stride[0], layer.padding[0]
    last, first = (size - 1 - padding) // stride, -((stride - 1 + padding) // stride)
    result = weight.new_zeros(stride, outputs, inputs, last - first + 1)
    for phase in range(stride):
        for tap in range(last - first + 1):
            position = stride * (last - tap) + phase + padding
            if 0 <= position < size:
                result[phase, :, :, tap] = weight[:, :, position].T
            else:
                pass
    return result.flatten(0, 1), last


class UpsamplingStage:
    """An upsampling convolution over the mean of the blocks before it, then the residual blocks that share its output."""

    def __init__(self, upsample: nn.ConvTranspose1d, blocks: Iterable[ResidualBlock], sources: Literal[1, 3]) -> None:
        weight, left = upsampling_weight(upsample)
        self.stride = upsample.stride[0]
        self.upsample = Convolution(
            weight,
            None if upsample.bias is None else upsample.bias.repeat(self.stride),
            tile=convolution_tile(*weight.shape[:2]),
            left=left,
            sources=sources,
            leaky=True,
        )
        self.scale = 1 / sources
        self.blocks = [residual_steps(block) for block in blocks]

    def __call__(
        self, sources: list[torch.Tensor], lengths: torch.Tensor, *, rate: int, slope: float
    ) -> list[torch.Tensor]:
        rows, frames = sources[0].shape[:2]
        wide = sources[0].new_empty(rows, frames, self.upsample.outputs)
        self.upsample(sources, wide, lengths, rate=rate, scale=self.scale, slope_in=slope)
        hidden = wide.view(rows, frames * self.stride, -1)
        outputs = []
        for steps in self.blocks:
            state = hidden
            for step in steps:
                following = torch.empty_like(hidden)
                step(state, following, lengths, rate=rate * self.stride, slope=slope)
                state = following
            outputs.append(state)
        return outputs


class WaveformChain:
    """The HiFi-GAN generator as one chain of launches. Only residual states and activated half steps leave a block."""

    def __init__(self, generator: Generator, *, slope: float, final_slope: float) -> None:
        self.slope, self.final_slope = slope, final_slope
        pre, post, branches = generator.conv_pre, generator.conv_post, generator.blocks_per_upsample
        self.pre = Convolution(
            F.pad(pre.weight, (0, 0, 0, -pre.weight.shape[1] % STRIP_CHANNELS)),
            pre.bias,
            tile=Tile(1, 1, channel_tiles=16 if pre.weight.shape[0] % 96 else 12, ahead=4, ring=3),
            left=pre.padding[0],
        )
        self.stages = [
            UpsamplingStage(upsample, generator.resblocks[index * branches :][:branches], 3 if index else 1)
            for index, upsample in enumerate(generator.ups)
        ]
        self.post = Convolution(
            post.weight,
            post.bias,
            tile=Tile(groups=2, frame_tiles=2, channel_tiles=1, ahead=4, ring=3),
            left=post.padding[0],
            sources=3,
            leaky=True,
            finish="WAVE",
        )

    @staticmethod
    def supports(generator: Generator) -> bool:
        """conv.cu averages one or three branches of an FP16 generator."""
        return generator.blocks_per_upsample == 3 and generator.conv_pre.weight.dtype == torch.float16

    def __call__(self, latent: torch.Tensor, timbre_bias: torch.Tensor | None, lengths: torch.Tensor) -> torch.Tensor:
        """Latent [rows, frames, channels] and timbre bias [rows, channels, 1] to waveform [rows, 1, samples]; nothing is written past lengths [rows]."""
        rows, frames, _ = latent.shape
        hidden = latent.new_empty(rows, frames, self.pre.outputs)
        bias = None if timbre_bias is None else self.pre.bias[: self.pre.outputs] + timbre_bias[:, :, 0]
        self.pre([latent], hidden, lengths, bias=bias)
        sources, rate = [hidden], 1
        for stage in self.stages:
            sources = stage(sources, lengths, rate=rate, slope=self.slope)
            rate *= stage.stride
        waveform = latent.new_empty(rows, frames * rate, 1)
        self.post(sources, waveform, lengths, rate=rate, scale=1 / 3, slope_in=self.final_slope)
        return waveform.transpose(1, 2)
