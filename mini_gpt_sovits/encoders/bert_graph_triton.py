# SPDX-License-Identifier: Apache-2.0
"""Triton add and LayerNorm kernel of the BERT graphs."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def bert_add_layer_norm_kernel(
    update_pointer: tl.tensor,
    residual_pointer: tl.tensor,
    weight_pointer: tl.tensor,
    bias_pointer: tl.tensor,
    output_pointer: tl.tensor,
    HIDDEN_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EPSILON: tl.constexpr,
) -> None:
    row_index = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    valid = columns < HIDDEN_SIZE
    offsets = row_index * HIDDEN_SIZE + columns
    update = tl.load(update_pointer + offsets, mask=valid, other=0.0).to(tl.float32)
    residual = tl.load(residual_pointer + offsets, mask=valid, other=0.0).to(
        tl.float32
    )
    summed = update + residual
    mean = tl.sum(summed, axis=0) / HIDDEN_SIZE
    centered = tl.where(valid, summed - mean, 0.0)
    inverse_std = tl.rsqrt(
        tl.sum(centered * centered, axis=0) / HIDDEN_SIZE + EPSILON
    )
    weight = tl.load(weight_pointer + columns, mask=valid, other=0.0).to(tl.float32)
    bias = tl.load(bias_pointer + columns, mask=valid, other=0.0).to(tl.float32)
    normalized = (centered * inverse_std * weight + bias).to(tl.float16)
    tl.store(output_pointer + offsets, normalized, mask=valid)
