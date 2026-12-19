# SPDX-License-Identifier: Apache-2.0
"""Triton rotary and gated LayerNorm kernels of the V5 diffusion transformer."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def rotary_kernel(
    projected: tl.tensor,
    phases: tl.tensor,
    FRAMES: tl.constexpr,
    WIDTH: tl.constexpr,
    HEAD: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    batch = tl.program_id(1)
    elements = tl.arange(0, TILE * HEAD * 2)
    frames = tl.program_id(0) * TILE + elements // (HEAD * 2)
    channel = elements % HEAD
    # note (XXXXRT666): the checkpoint rotates just the first Q and K heads, so leave V and the rest of each projection in place.
    offsets = (
        (batch * FRAMES + frames) * (WIDTH * 3)
        + (elements // HEAD % 2) * WIDTH
        + channel
    )
    valid = frames < FRAMES
    values = tl.load(projected + offsets, mask=valid, other=0.0).to(tl.float32)
    angles = tl.load(phases + frames * HEAD + channel, mask=valid, other=0.0)
    real, imag = tl.split(tl.reshape(values, (TILE * HEAD, 2)))
    cosine, sine = tl.split(tl.reshape(angles, (TILE * HEAD, 2)))
    rotated = tl.join(real * cosine - imag * sine, real * sine + imag * cosine)
    tl.store(
        projected + offsets, tl.reshape(rotated, (TILE * HEAD * 2,)), mask=valid
    )


@triton.jit
def gated_layer_norm_kernel(
    residual: tl.tensor,
    update: tl.tensor,
    gate: tl.tensor,
    scale: tl.tensor,
    shift: tl.tensor,
    output: tl.tensor,
    normalized: tl.tensor,
    WIDTH: tl.constexpr,
    EPSILON: tl.constexpr,
) -> None:
    columns = tl.arange(0, WIDTH)
    offsets = tl.program_id(0) * WIDTH + columns
    skip = tl.load(residual + offsets).to(tl.float32)
    delta = tl.load(update + offsets).to(tl.float32)
    gain = tl.load(gate + columns).to(tl.float32)
    # note (XXXXRT666): the next normalization sees the same rounded residual that the skip path retains.
    values = (skip + gain * delta).to(tl.float16)
    tl.store(output + offsets, values)
    rounded = values.to(tl.float32)
    centered = rounded - tl.sum(rounded, axis=0) / WIDTH
    inverse_std = tl.rsqrt(tl.sum(centered * centered, axis=0) / WIDTH + EPSILON)
    weight = tl.load(scale + columns).to(tl.float32)
    bias = tl.load(shift + columns).to(tl.float32)
    tl.store(normalized + offsets, centered * inverse_std * weight + bias)
