# SPDX-License-Identifier: Apache-2.0
"""Triton kernels of the semantic decoder: prefix and one-token attention, projections, Split-K and burst bookkeeping."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice


HAS_GDC = hasattr(tl.extra.cuda, "gdc_wait") and hasattr(tl.extra.cuda, "gdc_launch_dependents")  # type: ignore[attr-defined]


@triton.jit(do_not_specialize=["slots"])
def prefix_attention_kernel(
    projected: tl.tensor,
    keys: tl.tensor,
    values: tl.tensor,
    slots: tl.tensor,
    starts: tl.tensor,
    lengths: tl.tensor,
    phones: tl.tensor,
    output: tl.tensor,
    HEAD_COUNT: tl.constexpr,
    WIDTH: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    row = tl.program_id(1) // HEAD_COUNT
    head = tl.program_id(1) % HEAD_COUNT
    first = tl.program_id(0) * TILE
    length = tl.load(lengths + row)
    if first >= length:
        return
    else:
        pass
    start = tl.load(starts + row)
    phone_count = tl.load(phones + row)
    hidden: tl.constexpr = HEAD_COUNT * WIDTH
    channels = head * WIDTH + tl.arange(0, WIDTH)
    queries = first + tl.arange(0, TILE)
    valid = queries < length
    source = projected + (start + queries[:, None]) * (3 * hidden) + channels[None, :]
    query = tl.load(source, mask=valid[:, None], other=0.0)
    key = tl.load(source + hidden, mask=valid[:, None], other=0.0)
    value = tl.load(source + 2 * hidden, mask=valid[:, None], other=0.0)
    locations = tl.load(slots + start + queries, mask=valid, other=0)
    positions = locations[:, None] * hidden + channels[None, :]
    tl.store(keys + positions, key, mask=valid[:, None])
    tl.store(values + positions, value, mask=valid[:, None])

    # note (XXXXRT666): phone queries see the whole phone prefix. Later semantic queries see only the prefix and their causal history.
    end = tl.minimum(length, tl.maximum(first + TILE, phone_count))
    maximum = tl.full((TILE,), -float("inf"), tl.float32)
    total = tl.full((TILE,), 0.0, tl.float32)
    accumulator = tl.full((TILE, WIDTH), 0.0, tl.float32)
    for block in tl.range(0, end, TILE, num_stages=2):
        columns = block + tl.arange(0, TILE)
        pointer = projected + (start + columns[:, None]) * (3 * hidden) + channels[None, :]
        k = tl.load(pointer + hidden, mask=columns[:, None] < length, other=0.0)
        v = tl.load(pointer + 2 * hidden, mask=columns[:, None] < length, other=0.0)
        scores = tl.dot(query, tl.trans(k)) * SCALE_LOG2
        allowed = (columns[None, :] < length) & (
            (columns[None, :] < phone_count) | (columns[None, :] <= queries[:, None])
        )
        scores = tl.where(allowed, scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, 1))
        rescale = tl.exp2(maximum - next_max)
        weights = tl.exp2(scores - next_max[:, None])
        accumulator = tl.dot(weights.to(tl.float16), v, accumulator * rescale[:, None])
        total = total * rescale + tl.sum(weights, 1)
        maximum = next_max
    destination = (start + queries[:, None]) * hidden + channels[None, :]
    tl.store(output + destination, accumulator / total[:, None], mask=valid[:, None])


@triton.jit
def projection_kernel(
    inputs: tl.tensor,
    weight: tl.tensor,
    bias: tl.tensor,
    output: tl.tensor,
    IN: tl.constexpr,
    OUT: tl.constexpr,
    ROWS: tl.constexpr,
    EVICT: tl.constexpr,
) -> None:
    rows = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    columns = tl.program_id(0) * 2 + tl.arange(0, 2)
    inner = tl.arange(0, IN)
    x = tl.load(inputs + rows[:, None] * IN + inner[None, :])
    w = tl.load(weight + columns[:, None] * IN + inner[None, :], eviction_policy=EVICT)
    values = tl.sum(x[:, None, :].to(tl.float32) * w[None, :, :].to(tl.float32), 2)
    values += tl.load(bias + columns)[None, :]
    tl.store(output + rows[:, None] * OUT + columns[None, :], values)


@triton.jit
def normalized_projection_kernel(
    residual: tl.tensor,
    update: tl.tensor,
    gain: tl.tensor,
    shift: tl.tensor,
    weight: tl.tensor,
    bias: tl.tensor,
    normalized: tl.tensor,
    output: tl.tensor,
    EPSILON: tl.constexpr,
    INPUTS: tl.constexpr,
    OUTPUTS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLUMNS: tl.constexpr,
    RELU: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    columns = tile * BLOCK_COLUMNS + tl.arange(0, BLOCK_COLUMNS)
    inner = tl.arange(0, INPUTS)
    positions = rows[:, None] * INPUTS + inner[None, :]
    active = rows[:, None] < ROWS
    weights = tl.load(
        weight + columns[:, None] * INPUTS + inner[None, :],
        eviction_policy="evict_first" if BLOCK_ROWS == 1 else "",
    )
    x = tl.load(residual + positions, mask=active, other=0.0)
    y = tl.load(update + positions, mask=active, other=0.0)
    scale = tl.load(gain + inner)
    offset = tl.load(shift + inner)
    # note (XXXXRT666): the residual sum and the input to the projection round separately to FP16.
    values = (x + y).to(tl.float16).to(tl.float32)
    centered = values - (tl.sum(values, 1) / INPUTS)[:, None]
    variance = tl.sum(centered * centered, 1) / INPUTS
    unit = centered * libdevice.rsqrt(variance[:, None] + EPSILON)
    hidden = (unit * scale[None, :] + offset[None, :]).to(tl.float16)
    # note (XXXXRT666): every tile needs these values, but only one writes the residual for the next sublayer.
    tl.store(normalized + positions, hidden, mask=active & (tile == 0))
    if BLOCK_ROWS == 1:
        projected = tl.sum(
            hidden[:, None, :].to(tl.float32) * weights[None, :, :].to(tl.float32),
            2,
        )
    else:
        projected = tl.dot(hidden, tl.trans(weights))
    projected += tl.load(bias + columns)[None, :]
    if RELU:
        projected = tl.maximum(projected, 0.0)
    else:
        pass
    tl.store(output + rows[:, None] * OUTPUTS + columns[None, :], projected, mask=active)


@triton.jit
def embed_decode_kernel(
    tokens: tl.tensor,
    lengths: tl.tensor,
    pool_rows: tl.tensor,
    phone_counts: tl.tensor,
    audio_embedding: tl.tensor,
    position_table: tl.tensor,
    position_alpha: tl.tensor,
    output: tl.tensor,
    offsets_out: tl.tensor,
    MAX_ROW: tl.constexpr,
    REQ_STRIDE: tl.constexpr,
    MAX_POS: tl.constexpr,
    HIDDEN: tl.constexpr,
    USE_GDC: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    columns = tl.arange(0, HIDDEN)
    alpha = tl.load(position_alpha).to(tl.float32)
    if USE_GDC:
        tl.extra.cuda.gdc_wait()  # type: ignore[attr-defined]
    else:
        pass
    token = tl.load(tokens + row)
    position = tl.load(lengths + row) - 1
    clamped_row = tl.minimum(tl.load(pool_rows + row), MAX_ROW)
    tl.store(offsets_out + row, clamped_row * REQ_STRIDE)
    phone_count = tl.load(phone_counts + clamped_row)
    audio_position = tl.minimum(tl.maximum(position - phone_count, 0), MAX_POS - 1)
    audio_vec = tl.load(audio_embedding + token * HIDDEN + columns)
    pos_vec = tl.load(position_table + audio_position * HIDDEN + columns)
    scaled_pos = (alpha * pos_vec.to(tl.float32)).to(tl.float16)
    tl.store(
        output + row * HIDDEN + columns,
        (audio_vec.to(tl.float32) + scaled_pos.to(tl.float32)).to(tl.float16),
    )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()  # type: ignore[attr-defined]
    else:
        pass


@triton.jit
def decode_attention_kernel(
    projected: tl.tensor,
    keys: tl.tensor,
    values: tl.tensor,
    slots: tl.tensor,
    offsets: tl.tensor,
    lengths: tl.tensor,
    indices: tl.tensor,
    output: tl.tensor,
    HEAD_COUNT: tl.constexpr,
    WIDTH: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUP: tl.constexpr,
    STAGES: tl.constexpr,
    USE_GDC: tl.constexpr,
) -> None:
    row = tl.program_id(0) // (HEAD_COUNT // GROUP)
    head = tl.program_id(0) % (HEAD_COUNT // GROUP)
    channels = head * (WIDTH * GROUP) + tl.arange(0, WIDTH * GROUP)
    hidden: tl.constexpr = HEAD_COUNT * WIDTH
    slot = tl.load(slots + row)
    result = output + row * hidden + channels
    if slot == 0:
        # note (XXXXRT666): graph padding rows share slot zero and have no committed KV.
        tl.store(result, 0.0)
        if USE_GDC:
            tl.extra.cuda.gdc_launch_dependents()  # type: ignore[attr-defined]
        else:
            pass
        return
    else:
        pass
    start = tl.load(offsets + row)
    length = tl.load(lengths + row)
    if USE_GDC:
        tl.extra.cuda.gdc_wait()  # type: ignore[attr-defined]
    else:
        pass
    source = projected + row * (3 * hidden) + channels
    query = tl.load(source)
    key = tl.load(source + hidden)
    value = tl.load(source + 2 * hidden)
    # note (XXXXRT666): the scheduler already appended slot to this row's index. Only this program reads and writes the new heads.
    tl.store(keys + slot * hidden + channels, key)
    tl.store(values + slot * hidden + channels, value)
    tl.debug_barrier()
    total = tl.full((GROUP,), 0.0, tl.float32)
    maximum = tl.full((GROUP,), -float("inf"), tl.float32)
    accumulator = tl.full((GROUP, WIDTH), 0.0, tl.float32)
    for first in tl.range(0, length, BLOCK, num_stages=STAGES):
        positions = first + tl.arange(0, BLOCK)
        valid = positions < length
        loc = tl.load(indices + start + positions, mask=valid, other=0)
        addresses = loc[:, None] * hidden + channels[None, :]
        k = tl.load(keys + addresses, mask=valid[:, None], other=0.0)
        v = tl.load(values + addresses, mask=valid[:, None], other=0.0)
        products = tl.reshape(query[None, :] * k, (BLOCK, GROUP, WIDTH))
        scores = tl.sum(products.to(tl.float32), 2) * SCALE_LOG2
        scores = tl.where(valid[:, None], scores, -float("inf"))
        next_max = tl.maximum(maximum, tl.max(scores, 0))
        rescale = tl.exp2(maximum - next_max)
        weights = tl.exp2(scores - next_max[None, :])
        values_by_head = tl.reshape(v, (BLOCK, GROUP, WIDTH))
        accumulator = accumulator * rescale[:, None] + tl.sum(weights[:, :, None] * values_by_head, 0)
        total = total * rescale + tl.sum(weights, 0)
        maximum = next_max
    tl.store(result, tl.reshape(accumulator / total[:, None], (WIDTH * GROUP,)))
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()  # type: ignore[attr-defined]
    else:
        pass


@triton.jit
def splitk_gemm_kernel(
    inputs: tl.tensor,
    weight: tl.tensor,
    partials: tl.tensor,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLITS: tl.constexpr,
    USE_GDC: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_m = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k_per_split: tl.constexpr = K // SPLITS
    k_start = pid_s * k_per_split
    if USE_GDC:
        tl.extra.cuda.gdc_wait()  # type: ignore[attr-defined]
    else:
        pass
    accumulator = tl.zeros((BM, BN), dtype=tl.float32)
    for ko in tl.range(0, k_per_split, BK, num_stages=3):
        rk = k_start + ko + tl.arange(0, BK)
        a = tl.load(
            inputs + rm[:, None] * K + rk[None, :],
            mask=rm[:, None] < M,
            other=0.0,
        )
        b = tl.load(weight + rn[:, None] * K + rk[None, :])
        accumulator = tl.dot(a, tl.trans(b), accumulator)
    tl.store(
        partials + (pid_s * M + rm[:, None]) * N + rn[None, :],
        accumulator,
        mask=rm[:, None] < M,
    )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()  # type: ignore[attr-defined]
    else:
        pass


@triton.jit
def reduce_residual_norm_kernel(
    residual: tl.tensor,
    partials: tl.tensor,
    bias: tl.tensor,
    gain: tl.tensor,
    shift: tl.tensor,
    normalized: tl.tensor,
    EPSILON: tl.constexpr,
    IN_DIM: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    USE_GDC: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    inner = tl.arange(0, IN_DIM)
    accumulator = tl.load(bias + inner).to(tl.float32)
    scale = tl.load(gain + inner)
    offset = tl.load(shift + inner)
    if USE_GDC:
        tl.extra.cuda.gdc_wait()  # type: ignore[attr-defined]
    else:
        pass
    for split in tl.static_range(0, SPLITS):
        accumulator += tl.load(partials + (split * ROWS + row) * IN_DIM + inner)
    update = accumulator.to(tl.float16)
    x = tl.load(residual + row * IN_DIM + inner)
    values = (x + update).to(tl.float16).to(tl.float32)
    centered = values - tl.sum(values, 0) / IN_DIM
    inverse_std = libdevice.rsqrt(tl.sum(centered * centered, 0) / IN_DIM + EPSILON)
    hidden = (centered * inverse_std * scale + offset).to(tl.float16)
    tl.store(normalized + row * IN_DIM + inner, hidden)
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()  # type: ignore[attr-defined]
    else:
        pass


@triton.jit
def batched_gemm_kernel(
    inputs: tl.tensor,
    weight: tl.tensor,
    bias: tl.tensor,
    output: tl.tensor,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    RELU: tl.constexpr,
    USE_GDC: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    bias_values = tl.load(bias + rn)[None, :].to(tl.float32)
    if USE_GDC:
        tl.extra.cuda.gdc_wait()  # type: ignore[attr-defined]
    else:
        pass
    accumulator = tl.zeros((BM, BN), dtype=tl.float32)
    for ko in tl.range(0, K, BK, num_stages=3):
        rk = ko + tl.arange(0, BK)
        a = tl.load(
            inputs + rm[:, None] * K + rk[None, :],
            mask=rm[:, None] < M,
            other=0.0,
        )
        b = tl.load(weight + rn[:, None] * K + rk[None, :])
        accumulator = tl.dot(a, tl.trans(b), accumulator)
    accumulator += bias_values
    if RELU:
        accumulator = tl.maximum(accumulator, 0.0)
    else:
        pass
    tl.store(
        output + rm[:, None] * N + rn[None, :],
        accumulator.to(tl.float16),
        mask=rm[:, None] < M,
    )
    if USE_GDC:
        tl.extra.cuda.gdc_launch_dependents()  # type: ignore[attr-defined]
    else:
        pass


@triton.jit(
    do_not_specialize=[
        "burst_slots",
        "count",
        "burst_steps",
        "req_to_token_stride",
    ]
)
def write_burst_slots_kernel(
    req_to_token: tl.tensor,
    req_pool_indices: tl.tensor,
    seq_lens: tl.tensor,
    burst_slots: tl.tensor,
    count: tl.tensor,
    burst_steps: tl.tensor,
    req_to_token_stride: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.arange(0, BLOCK)
    valid = row < count
    pool_row = tl.load(req_pool_indices + row, mask=valid, other=0).to(tl.int64)
    base_length = tl.load(seq_lens + row, mask=valid, other=0).to(tl.int64)
    for step in range(0, burst_steps):
        slot = tl.load(burst_slots + row * burst_steps + step, mask=valid, other=0).to(tl.int32)
        tl.store(
            req_to_token + pool_row * req_to_token_stride + base_length + step,
            slot,
            mask=valid,
        )


@triton.jit(
    do_not_specialize=[
        "burst_slots",
        "count",
        "capacity",
        "burst_steps",
        "decode_inputs_stride",
        "scratch_pool_row",
        "eos_token_id",
    ]
)
def prepare_burst_decode_kernel(
    req_pool_indices: tl.tensor,
    input_ids: tl.tensor,
    seq_lens: tl.tensor,
    burst_slots: tl.tensor,
    row_finished: tl.tensor,
    generated_counts: tl.tensor,
    max_new_tokens: tl.tensor,
    decode_inputs: tl.tensor,
    count: tl.tensor,
    capacity: tl.tensor,
    burst_steps: tl.tensor,
    decode_inputs_stride: tl.tensor,
    scratch_pool_row: tl.tensor,
    eos_token_id: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.arange(0, BLOCK)
    in_capacity = row < capacity
    in_batch = row < count
    pool_row = tl.load(req_pool_indices + row, mask=in_batch, other=0).to(tl.int64)
    finished = tl.load(row_finished + pool_row, mask=in_batch, other=1).to(tl.int32) != 0
    generated = tl.load(generated_counts + pool_row, mask=in_batch, other=0)
    limit = tl.load(max_new_tokens + pool_row, mask=in_batch, other=0)
    token_id = tl.load(input_ids + row, mask=in_batch, other=0).to(tl.int64)
    # note (XXXXRT666): An asynchronous prefill can emit EOS before the host retires its row.
    active = in_batch & (~finished) & (generated < limit) & (token_id != eos_token_id)
    # note (XXXXRT666): seq_lens was already incremented by burst_steps before launch, so step 0 attends over seq_lens - burst_steps + 1 positions.
    step_length = tl.load(seq_lens + row, mask=in_batch, other=burst_steps).to(tl.int64) - burst_steps + 1
    slot0 = tl.load(burst_slots + row * burst_steps, mask=in_batch, other=0).to(tl.int64)
    tl.store(
        decode_inputs + row,
        tl.where(active, pool_row, scratch_pool_row),
        mask=in_capacity,
    )
    tl.store(
        decode_inputs + decode_inputs_stride + row,
        tl.where(active, token_id, 0),
        mask=in_capacity,
    )
    tl.store(
        decode_inputs + 2 * decode_inputs_stride + row,
        tl.where(active, step_length, 1),
        mask=in_capacity,
    )
    tl.store(
        decode_inputs + 3 * decode_inputs_stride + row,
        tl.where(active, slot0, 0),
        mask=in_capacity,
    )


@triton.jit(
    do_not_specialize=[
        "burst_slots",
        "count",
        "step",
        "burst_steps",
        "decode_inputs_stride",
        "scratch_pool_row",
        "eos_token_id",
    ]
)
def advance_burst_decode_kernel(
    decode_inputs: tl.tensor,
    next_token_ids: tl.tensor,
    burst_slots: tl.tensor,
    burst_tokens: tl.tensor,
    last_tokens: tl.tensor,
    row_finished: tl.tensor,
    generated_counts: tl.tensor,
    max_new_tokens: tl.tensor,
    count: tl.tensor,
    step: tl.tensor,
    burst_steps: tl.tensor,
    decode_inputs_stride: tl.tensor,
    scratch_pool_row: tl.tensor,
    eos_token_id: tl.tensor,
    BLOCK: tl.constexpr,
) -> None:
    row = tl.arange(0, BLOCK)
    in_batch = row < count
    pool_row = tl.load(decode_inputs + row, mask=in_batch, other=scratch_pool_row).to(tl.int64)
    active = in_batch & (pool_row != scratch_pool_row)
    token_id = tl.load(next_token_ids + row, mask=in_batch, other=0).to(tl.int64)
    tl.store(
        burst_tokens + row * burst_steps + step,
        tl.where(active, token_id, -1),
        mask=in_batch,
    )
    tl.store(last_tokens + row, token_id, mask=active)
    generated = tl.load(generated_counts + pool_row, mask=active, other=0)
    limit = tl.load(max_new_tokens + pool_row, mask=active, other=0)
    finished_now = active & ((token_id == eos_token_id) | (generated >= limit))
    tl.store(row_finished + pool_row, 1, mask=finished_now)
    if step + 1 < burst_steps:
        next_length = (
            tl.load(
                decode_inputs + 2 * decode_inputs_stride + row,
                mask=active,
                other=1,
            ).to(tl.int64)
            + 1
        )
        next_slot = tl.load(burst_slots + row * burst_steps + (step + 1), mask=active, other=0).to(tl.int64)
        still_active = active & (~finished_now)
        tl.store(
            decode_inputs + row,
            tl.where(still_active, pool_row, scratch_pool_row),
            mask=active,
        )
        tl.store(
            decode_inputs + decode_inputs_stride + row,
            tl.where(still_active, token_id, 0),
            mask=active,
        )
        tl.store(
            decode_inputs + 2 * decode_inputs_stride + row,
            tl.where(still_active, next_length, 1),
            mask=active,
        )
        tl.store(
            decode_inputs + 3 * decode_inputs_stride + row,
            tl.where(still_active, next_slot, 0),
            mask=active,
        )
    else:
        pass
