# SPDX-License-Identifier: Apache-2.0
"""Channels-last HiFi-GAN residual convolutions for NVIDIA inference."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from mini_gpt_sovits.utils.channels_last_conv import channels_last_conv1d

lazy import triton
lazy from mini_gpt_sovits.sovits.waveform_triton import (
    mask_and_activate_kernel,
    narrow_convolution_kernel,
    residual_activation_kernel,
    conv_post_tanh_kernel,
)

ELEMENTS_PER_PROGRAM = 1024
WAVEFORM_TILE_FRAMES = 128
WIDE_WAVEFORM_TILE_FRAMES = 256
CONV_POST_TILE_FRAMES = 256
CONV_POST_KERNEL_SIZE = 7
NARROW_CHANNELS = (16, 24, 32, 48, 64)
CONV_POST_CHANNELS = (8, 16, 24, 32)


def pack_narrow_weight(layer: nn.Conv1d) -> torch.Tensor | None:
    """Pre-transpose FP16 narrow residual weights once so narrow_convolution_kernel loads contiguous columns."""
    weight = layer.weight
    channels = weight.shape[0]
    if (
        not weight.is_cuda
        or weight.dtype != torch.float16
        or channels not in NARROW_CHANNELS
    ):
        return None
    else:
        pass
    # note (XXXXRT666): channels_last_weight gives [out, in, tap] with (out, tap, in) strides.
    transposed = weight.permute(2, 1, 0).contiguous()
    columns = triton.next_power_of_2(channels)
    if channels != columns:
        taps = weight.shape[2]
        return F.pad(
            transposed.reshape(taps * channels, channels), (0, columns - channels)
        ).contiguous()
    else:
        return transposed


def pack_conv_post_weight(layer: nn.Conv1d) -> torch.Tensor | None:
    """Pre-transpose the final 7-tap projection weight [1, C, 7] to contiguous [7, C] for conv_post_tanh_kernel."""
    weight = layer.weight
    if (
        not weight.is_cuda
        or weight.dtype != torch.float16
        or weight.shape[0] != 1
        or weight.shape[1] not in CONV_POST_CHANNELS
        or weight.shape[2] != CONV_POST_KERNEL_SIZE
    ):
        return None
    else:
        return weight[0].transpose(0, 1).contiguous()


def mask_and_activate(
    hidden: torch.Tensor,
    valid_lengths: torch.Tensor,
    slope: float,
) -> torch.Tensor:
    """Zero padded tail frames of hidden in place and return leaky_relu(masked, slope) in one pass."""
    batch, frames, channels = hidden.shape
    activated = torch.empty_like(hidden)
    grid = (triton.cdiv(frames * channels, ELEMENTS_PER_PROGRAM), batch)
    mask_and_activate_kernel[grid](
        hidden,
        activated,
        valid_lengths,
        frames,
        channels,
        slope,
        ELEMENTS_PER_PROGRAM,
    )
    return activated


def fused_conv_post_tanh(
    hidden: torch.Tensor,
    conv_post: nn.Conv1d,
    packed_weight: torch.Tensor | None,
    valid_lengths: torch.Tensor,
    valid_frames: int,
) -> torch.Tensor:
    """Apply the final 7-tap waveform projection, tanh and valid-length mask in one pass."""
    batch, padded_frames, channels = hidden.shape
    weight = (
        packed_weight if packed_weight is not None else pack_conv_post_weight(conv_post)
    )
    if (
        weight is not None
        and hidden.is_cuda
        and hidden.dtype == torch.float16
        and channels in CONV_POST_CHANNELS
        and conv_post.kernel_size[0] == CONV_POST_KERNEL_SIZE
        and conv_post.out_channels == 1
    ):
        output = hidden.new_empty((batch, 1, valid_frames))
        grid = (triton.cdiv(valid_frames, CONV_POST_TILE_FRAMES), batch)
        conv_post_tanh_kernel[grid](
            hidden,
            weight,
            conv_post.bias,
            valid_lengths,
            output,
            padded_frames,
            valid_frames,
            channels,
            triton.next_power_of_2(channels),
            CONV_POST_TILE_FRAMES,
            CONV_POST_KERNEL_SIZE,
            conv_post.bias is not None,
            num_warps=4,
        )
        return output
    else:
        waveform = (
            F.conv2d(
                hidden.transpose(1, 2).unsqueeze(2),
                conv_post.weight.unsqueeze(2),
                conv_post.bias,
                padding=(0, conv_post.padding[0]),
            )
            .squeeze(2)
            .tanh()[:, :, :valid_frames]
        )
        mask = (
            torch.arange(valid_frames, device=hidden.device)
            < valid_lengths[:, None, None]
        )
        return waveform * mask


def residual_convolution(
    inputs: torch.Tensor,
    layer: nn.Conv1d,
    mask: torch.Tensor | None,
    residual: torch.Tensor | None,
    next_convolution: nn.Conv1d | None,
    slope: float,
    accumulated: torch.Tensor | None = None,
    *,
    frames: int | None = None,
    valid_lengths: torch.Tensor | None = None,
    packed_weight: torch.Tensor | None = None,
    output_scale: float = 1.0,
    output_leaky_slope: float = 0.0,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return the residual sum and the next convolution's activated, phase-padded input."""
    batch, input_frames, channels = inputs.shape
    if frames is None:
        frames = mask.shape[1] if mask is not None else input_frames
    else:
        pass
    if accumulated is not None:
        total = accumulated
    else:
        total = torch.empty_like(residual) if residual is not None else None
    use_valid_lengths = valid_lengths is not None
    mask_pitch = mask.stride(0) if mask is not None and mask.shape[0] > 1 else 0
    apply_output_scale = (
        residual is not None
        and next_convolution is None
        and (output_scale != 1.0 or output_leaky_slope > 0.0)
    )
    if inputs.dtype == torch.float16 and channels in NARROW_CHANNELS:
        activated = torch.empty_like(inputs) if next_convolution is not None else None
        taps = layer.kernel_size[0]
        dilation = layer.dilation[0]
        dilated = dilation > 1
        columns = triton.next_power_of_2(channels)
        if channels == columns:
            mode = 0
            weight_tensor = (
                packed_weight
                if packed_weight is not None
                else pack_narrow_weight(layer)
            )
            assert weight_tensor is not None
            rows = (
                WIDE_WAVEFORM_TILE_FRAMES
                if (channels == 16 and taps >= 7) or (channels == 32 and dilated)
                else WAVEFORM_TILE_FRAMES
            )
            tile = columns
            stages = 4 if channels == 16 and taps <= 3 else 3
            warps = 4
        elif channels == 48:
            mode = 1
            weight_tensor = (
                packed_weight
                if packed_weight is not None
                else pack_narrow_weight(layer)
            )
            assert weight_tensor is not None
            rows = WAVEFORM_TILE_FRAMES
            tile = 64
            stages = 2 if dilated else 3
            warps = 4 if dilated else 8
        else:
            mode = 2
            weight_tensor = (
                packed_weight
                if packed_weight is not None
                else pack_narrow_weight(layer)
            )
            assert weight_tensor is not None
            if taps >= 11 or dilated:
                rows = WIDE_WAVEFORM_TILE_FRAMES
                warps = 8
            elif taps <= 3:
                rows = 64
                warps = 4
            else:
                rows = WAVEFORM_TILE_FRAMES
                warps = 4
            tile = 32
            stages = 2
        grid = (triton.cdiv(frames, rows), batch)
        narrow_convolution_kernel[grid](
            inputs,
            weight_tensor,
            layer.bias,
            mask,
            valid_lengths,
            residual,
            total,
            activated,
            frames,
            mask_pitch,
            dilation,
            output_scale,
            channels,
            taps,
            slope,
            rows,
            columns,
            tile,
            stages,
            mode,
            dilated,
            use_valid_lengths,
            accumulated is not None,
            apply_output_scale,
            output_leaky_slope,
            num_warps=warps,
        )
        return total, activated
    elif layer.dilation[0] == 1:
        update = (
            F.conv2d(
                inputs.transpose(1, 2).unsqueeze(2),
                layer.weight.unsqueeze(2),
                padding=(0, layer.padding[0]),
            )
            .squeeze(2)
            .transpose(1, 2)
        )
    else:
        update = channels_last_conv1d(
            inputs, layer, layer.weight, None, inputs.shape[1] - 2 * layer.padding[0]
        )
    dilation = 1 if next_convolution is None else next_convolution.dilation[0]
    left = next_convolution.padding[0] if dilation > 1 else 0
    padded = triton.cdiv(frames + 2 * left, dilation) * dilation
    activated = (
        update.new_empty((batch, padded, channels))
        if next_convolution is not None
        else None
    )
    grid = (triton.cdiv(padded * channels, ELEMENTS_PER_PROGRAM), batch)
    residual_activation_kernel[grid](
        update,
        layer.bias,
        mask,
        valid_lengths,
        residual,
        total,
        activated,
        frames,
        padded,
        left,
        update.stride(0),
        mask_pitch,
        output_scale,
        channels,
        slope,
        ELEMENTS_PER_PROGRAM,
        use_valid_lengths,
        accumulated is not None,
        apply_output_scale,
        output_leaky_slope,
    )
    return total, activated


def fused_residual_block(
    hidden: torch.Tensor,
    activated: torch.Tensor,
    mask: torch.Tensor | None,
    dilated: nn.ModuleList,
    regular: nn.ModuleList,
    slope: float,
    accumulated: torch.Tensor | None,
    *,
    valid_lengths: torch.Tensor | None = None,
    packed_weights: dict[int, torch.Tensor | None] | None = None,
    output_scale: float = 1.0,
    output_leaky_slope: float = 0.0,
) -> torch.Tensor:
    """Use one kernel between adjacent convolutions, including the padding for the next dilation."""
    frames = hidden.shape[1]
    for index, (first, second) in enumerate(zip(dilated, regular, strict=True)):
        _, activated = residual_convolution(
            activated,
            first,
            mask,
            None,
            second,
            slope,
            frames=frames,
            valid_lengths=valid_lengths,
            packed_weight=(
                None if packed_weights is None else packed_weights.get(id(first))
            ),
        )
        assert activated is not None
        following = dilated[index + 1] if index + 1 < len(dilated) else None
        is_last = following is None
        hidden, activated = residual_convolution(
            activated,
            second,
            mask,
            hidden,
            following,
            slope,
            accumulated if is_last else None,
            frames=frames,
            valid_lengths=valid_lengths,
            packed_weight=(
                None if packed_weights is None else packed_weights.get(id(second))
            ),
            output_scale=output_scale if is_last else 1.0,
            output_leaky_slope=output_leaky_slope if is_last else 0.0,
        )
        assert hidden is not None
    return hidden


@dataclass(kw_only=True)
class WaveformGraph:
    """One frame bucket for a fixed batch size. Results must outlive the next replay."""

    graph: torch.cuda.CUDAGraph
    latent: torch.Tensor
    timbre_bias: torch.Tensor | None
    lengths: torch.Tensor
    waveform: torch.Tensor

    def replay(
        self,
        latent: torch.Tensor,
        timbre_bias: torch.Tensor | None,
        frame_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        frames = latent.shape[-1]
        if frame_lengths is None:
            self.lengths.fill_(frames)
        else:
            self.lengths.copy_(frame_lengths)
        self.latent[..., :frames].copy_(latent)
        self.latent[..., frames:].zero_()
        if self.timbre_bias is not None:
            assert timbre_bias is not None
            self.timbre_bias.copy_(timbre_bias)
        else:
            pass
        self.graph.replay()
        samples_per_frame = self.waveform.shape[-1] // self.latent.shape[-1]
        return self.waveform[..., : frames * samples_per_frame].clone()
