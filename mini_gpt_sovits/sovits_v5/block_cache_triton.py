# SPDX-License-Identifier: Apache-2.0
"""Triton kernels that measure the front blocks' residual change and pick the rows to recompute."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=[
        "samples",
        "stride",
        "front_pitch",
        "input_pitch",
        "mask_pitch",
        "slots",
    ]
)
def residual_partials_kernel(
    front: tl.tensor,
    inputs: tl.tensor,
    previous: tl.tensor,
    mask: tl.tensor,
    residual: tl.tensor,
    partials: tl.tensor,
    samples: tl.tensor,
    stride: tl.tensor,
    front_pitch: tl.tensor,
    input_pitch: tl.tensor,
    mask_pitch: tl.tensor,
    slots: tl.tensor,
    CHANNELS: tl.constexpr,
) -> None:
    index = tl.program_id(0)
    row = index // samples
    frame = (index % samples) * stride
    columns = tl.arange(0, CHANNELS)
    offsets = frame * CHANNELS + columns
    # note (XXXXRT666): the front graph can have more frames per row than its input.
    after = tl.load(front + row * front_pitch + offsets).to(tl.float32)
    before = tl.load(inputs + row * input_pitch + offsets).to(tl.float32)
    value = after - before
    if mask is not None:
        valid = tl.load(mask + row * mask_pitch + frame)
        value = tl.where(valid, value, 0.0)
    else:
        pass
    flat = index * CHANNELS + columns
    cached = tl.load(previous + flat)
    tl.store(residual + flat, value)
    tl.store(partials + index, tl.sum(tl.abs(value - cached), axis=0))
    tl.store(partials + slots + index, tl.sum(tl.abs(cached), axis=0))


@triton.jit(do_not_specialize=["samples", "rows", "threshold"])
def cache_rows_kernel(
    partials: tl.tensor,
    decisions: tl.tensor,
    indices: tl.tensor,
    samples: tl.tensor,
    rows: tl.tensor,
    threshold: tl.tensor,
    EPSILON: tl.constexpr,
    ROWS: tl.constexpr,
    SAMPLES: tl.constexpr,
) -> None:
    row = tl.arange(0, ROWS)
    sample = tl.arange(0, SAMPLES)
    valid = (row[:, None] < rows) & (sample[None, :] < samples)
    offsets = row[:, None] * samples + sample[None, :]
    delta = tl.sum(tl.load(partials + offsets, mask=valid, other=0.0), axis=1)
    norm = tl.sum(
        tl.load(partials + rows * samples + offsets, mask=valid, other=0.0), axis=1
    )
    reuse = delta / (norm + EPSILON) < threshold
    tl.store(decisions + row, reuse, mask=row < rows)
    count = tl.cumsum((~reuse).to(tl.int32), axis=0)
    tl.store(indices + count - 1, row, mask=(row < rows) & ~reuse)
