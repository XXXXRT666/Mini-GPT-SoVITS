# SPDX-License-Identifier: Apache-2.0
"""Triton kernels of the channels-last HiFi-GAN residual convolutions."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit(do_not_specialize=["frames"])
def mask_and_activate_kernel(
    hidden: tl.tensor,
    activated: tl.tensor,
    valid_lengths: tl.tensor,
    frames: tl.tensor,
    CHANNELS: tl.constexpr,
    SLOPE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    batch = tl.program_id(1).to(tl.int64)
    positions = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = frames * CHANNELS
    inside = positions < total
    valid_len = tl.load(valid_lengths + batch)
    frame = positions // CHANNELS
    keep = frame < valid_len
    offset = batch * total + positions
    value = tl.load(hidden + offset, mask=inside, other=0.0)
    # note (XXXXRT666): valid frames already hold the right residual in hidden; only write zeros past valid_len.
    if (tl.program_id(0) * BLOCK + BLOCK - 1) // CHANNELS >= valid_len:
        tl.store(hidden + offset, 0.0, mask=inside & (~keep))
    else:
        pass
    masked = tl.where(keep, value, 0.0).to(value.dtype)
    output = tl.where(
        masked >= 0.0,
        masked,
        (masked.to(tl.float32) * SLOPE).to(value.dtype),
    )
    tl.store(activated + offset, output, mask=inside)


@triton.jit(do_not_specialize=["frames", "mask_pitch", "dilation", "output_scale"])
def narrow_convolution_kernel(
    inputs: tl.tensor,
    weight: tl.tensor,
    bias: tl.tensor,
    mask: tl.tensor,
    valid_lengths: tl.tensor,
    residual: tl.tensor,
    total: tl.tensor,
    activation: tl.tensor,
    frames: tl.tensor,
    mask_pitch: tl.tensor,
    dilation: tl.tensor,
    output_scale: tl.tensor,
    CHANNELS: tl.constexpr,
    TAPS: tl.constexpr,
    SLOPE: tl.constexpr,
    ROWS: tl.constexpr,
    COLUMNS: tl.constexpr,
    TILE: tl.constexpr,
    STAGES: tl.constexpr,
    MODE: tl.constexpr,
    DILATED: tl.constexpr,
    USE_VALID_LENGTHS: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    APPLY_OUTPUT_SCALE: tl.constexpr,
    OUTPUT_SLOPE: tl.constexpr,
) -> None:
    batch = tl.program_id(1).to(tl.int64)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    column = tl.arange(0, COLUMNS)
    base = batch * frames * CHANNELS
    offset = base + row[:, None] * CHANNELS + column[None, :]
    inside = (row[:, None] < frames) & (column[None, :] < CHANNELS)
    if USE_VALID_LENGTHS:
        valid_len = tl.load(valid_lengths + batch)
        # note (XXXXRT666): The generator masks the residual before the first block. A tile wholly past the row's end stays zero through every block.
        if tl.program_id(0) * ROWS >= valid_len:
            if total is not None:
                tl.store(total + offset, 0.0, mask=inside)
            else:
                pass
            if activation is not None:
                tl.store(activation + offset, 0.0, mask=inside)
            else:
                pass
            return
        else:
            pass
    else:
        pass
    sums = tl.full((ROWS, COLUMNS), 0.0, tl.float32)
    half_taps: tl.constexpr = TAPS // 2
    total_k: tl.constexpr = TAPS * CHANNELS
    # note (XXXXRT666): MODE 0 reads pre-transposed [K, C, C] per tap; MODE 1 reads pre-transposed [K * C, COLUMNS] packed tiles; MODE 2 keeps static unrolled tiles for 24-channel weights.
    if MODE == 0:
        for tap in tl.range(0, TAPS, num_stages=STAGES):
            frame = row + (tap - half_taps) * dilation
            values = tl.load(
                inputs + base + frame[:, None] * CHANNELS + column[None, :],
                mask=(frame[:, None] >= 0) & (frame[:, None] < frames),
                other=0.0,
            )
            weights = tl.load(
                weight
                + (tap * COLUMNS + column[:, None]) * COLUMNS
                + column[None, :]
            )
            sums = tl.dot(values, weights, sums)
    elif MODE == 1:
        row_base = (row[:, None] - half_taps * dilation) * CHANNELS
        for start in tl.range(0, total_k, TILE, num_stages=STAGES):
            inner = start + tl.arange(0, TILE)
            source = row_base + inner[None, :]
            if DILATED:
                source += (inner[None, :] // CHANNELS) * CHANNELS * (dilation - 1)
            else:
                pass
            source = tl.max_contiguous(tl.multiple_of(source, (1, 8)), (1, 8))
            valid = inner < total_k
            values = tl.load(
                inputs + base + source,
                mask=(source >= 0) & (source < frames * CHANNELS) & valid[None, :],
                other=0.0,
            )
            weights = tl.load(
                weight + inner[:, None] * COLUMNS + column[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            sums = tl.dot(values, weights, sums)
    else:
        row_base = (row[:, None] - half_taps * dilation) * CHANNELS
        for start in tl.static_range(0, total_k, TILE):
            inner = start + tl.arange(0, TILE)
            if DILATED:
                source = (
                    row_base
                    + inner[None, :]
                    + (inner[None, :] // CHANNELS) * CHANNELS * (dilation - 1)
                )
            else:
                source = row_base + inner[None, :]
            source = tl.max_contiguous(tl.multiple_of(source, (1, 8)), (1, 8))
            valid = inner < total_k
            values = tl.load(
                inputs + base + source,
                mask=(source >= 0) & (source < frames * CHANNELS) & valid[None, :],
                other=0.0,
            )
            weights = tl.load(
                weight + inner[:, None] * COLUMNS + column[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            sums = tl.dot(values, weights, sums)
    if USE_VALID_LENGTHS:
        keep = row < valid_len
    else:
        keep = (
            tl.load(mask + batch * mask_pitch + row, mask=row < frames, other=0.0)
            != 0.0
        )
    biases = tl.load(bias + column, mask=column < CHANNELS, other=0.0)
    update = (sums.to(tl.float16) + biases[None, :]).to(tl.float16)
    update = tl.where(keep[:, None], update, 0.0).to(tl.float16)
    if residual is not None:
        skip = tl.load(residual + offset, mask=inside, other=0.0)
        update = (update + skip).to(tl.float16)
        if ACCUMULATE:
            update = (update + tl.load(total + offset, mask=inside, other=0.0)).to(
                tl.float16
            )
        else:
            pass
        if APPLY_OUTPUT_SCALE:
            stored = (update.to(tl.float32) * output_scale).to(tl.float16)
            if OUTPUT_SLOPE > 0.0:
                stored = tl.where(
                    stored >= 0.0,
                    stored,
                    (stored.to(tl.float32) * OUTPUT_SLOPE).to(tl.float16),
                )
            else:
                pass
            tl.store(total + offset, stored, mask=inside)
        else:
            tl.store(total + offset, update, mask=inside)
    else:
        pass
    if activation is not None:
        activated = tl.where(update >= 0.0, update, update.to(tl.float32) * SLOPE)
        tl.store(activation + offset, activated, mask=inside)
    else:
        pass


@triton.jit(
    do_not_specialize=[
        "frames",
        "padded_frames",
        "left",
        "input_pitch",
        "mask_pitch",
        "output_scale",
    ]
)
def residual_activation_kernel(
    update: tl.tensor,
    bias: tl.tensor,
    mask: tl.tensor,
    valid_lengths: tl.tensor,
    residual: tl.tensor,
    total: tl.tensor,
    activation: tl.tensor,
    frames: tl.tensor,
    padded_frames: tl.tensor,
    left: tl.tensor,
    input_pitch: tl.tensor,
    mask_pitch: tl.tensor,
    output_scale: tl.tensor,
    CHANNELS: tl.constexpr,
    SLOPE: tl.constexpr,
    BLOCK: tl.constexpr,
    USE_VALID_LENGTHS: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    APPLY_OUTPUT_SCALE: tl.constexpr,
    OUTPUT_SLOPE: tl.constexpr,
) -> None:
    batch = tl.program_id(1).to(tl.int64)
    positions = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    frame = positions // CHANNELS - left
    inside = (frame >= 0) & (frame < frames)
    if USE_VALID_LENGTHS:
        keep = inside & (frame < tl.load(valid_lengths + batch))
    else:
        keep = (
            tl.load(mask + batch * mask_pitch + frame, mask=inside, other=0.0) != 0
        )
    shifted = positions - left * CHANNELS
    value = tl.load(update + batch * input_pitch + shifted, mask=inside, other=0.0)
    # note (XXXXRT666): keep both rounding points of cuDNN bias addition followed by the masked residual.
    value = (value + tl.load(bias + positions % CHANNELS)).to(value.dtype)
    value = tl.where(keep, value, 0.0).to(value.dtype)
    if residual is not None:
        offset = batch * frames * CHANNELS + shifted
        skip = tl.load(residual + offset, mask=inside, other=0.0)
        value = (value + skip).to(value.dtype)
        if ACCUMULATE:
            value = (value + tl.load(total + offset, mask=inside, other=0.0)).to(
                value.dtype
            )
        else:
            pass
        if APPLY_OUTPUT_SCALE:
            stored = (value.to(tl.float32) * output_scale).to(value.dtype)
            if OUTPUT_SLOPE > 0.0:
                stored = tl.where(
                    stored >= 0.0,
                    stored,
                    (stored.to(tl.float32) * OUTPUT_SLOPE).to(value.dtype),
                )
            else:
                pass
            tl.store(total + offset, stored, mask=inside)
        else:
            tl.store(total + offset, value, mask=inside)
    else:
        pass
    if activation is not None:
        activated = tl.where(value >= 0.0, value, value.to(tl.float32) * SLOPE)
        tl.store(
            activation + batch * padded_frames * CHANNELS + positions,
            activated,
            mask=positions < padded_frames * CHANNELS,
        )
    else:
        pass


@triton.jit(do_not_specialize=["padded_frames", "valid_frames"])
def conv_post_tanh_kernel(
    inputs: tl.tensor,
    weight: tl.tensor,
    bias: tl.tensor,
    valid_lengths: tl.tensor,
    output: tl.tensor,
    padded_frames: tl.tensor,
    valid_frames: tl.tensor,
    CHANNELS: tl.constexpr,
    COLUMNS: tl.constexpr,
    ROWS: tl.constexpr,
    TAPS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
) -> None:
    batch = tl.program_id(1).to(tl.int64)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    column = tl.arange(0, COLUMNS)
    column_valid = column < CHANNELS
    valid_len = tl.load(valid_lengths + batch)
    if tl.program_id(0) * ROWS >= valid_len:
        tl.store(output + batch * valid_frames + row, 0.0, mask=row < valid_frames)
        return
    else:
        pass
    input_base = batch * padded_frames * CHANNELS
    accumulator = tl.zeros((ROWS,), dtype=tl.float32)
    for tap in tl.static_range(0, TAPS):
        frame = row + (tap - TAPS // 2)
        frame_valid = (frame >= 0) & (frame < padded_frames)
        values = tl.load(
            inputs + input_base + frame[:, None] * CHANNELS + column[None, :],
            mask=frame_valid[:, None] & column_valid[None, :],
            other=0.0,
        ).to(tl.float32)
        weights = tl.load(
            weight + tap * CHANNELS + column, mask=column_valid, other=0.0
        ).to(tl.float32)
        accumulator += tl.sum(values * weights[None, :], axis=1)
    if HAS_BIAS:
        accumulator += tl.load(bias).to(tl.float32)
    else:
        pass
    wave = libdevice.tanh(accumulator).to(tl.float16)
    wave = tl.where(row < valid_len, wave, 0.0).to(tl.float16)
    tl.store(output + batch * valid_frames + row, wave, mask=row < valid_frames)
