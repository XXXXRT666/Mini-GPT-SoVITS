# SPDX-License-Identifier: Apache-2.0
"""Prefix attention, one-token attention and linear projections for the semantic decoder."""

from __future__ import annotations

import math

import torch
from torch import nn

from mini_gpt_sovits.hf_config import GPTSoVITSConfig
from mini_gpt_sovits.platform import current_platform

lazy import triton
lazy from mini_gpt_sovits.t2s.decode_triton import (
    HAS_GDC,
    prefix_attention_kernel,
    projection_kernel,
    normalized_projection_kernel,
    embed_decode_kernel,
    decode_attention_kernel,
    splitk_gemm_kernel,
    reduce_residual_norm_kernel,
    batched_gemm_kernel,
    write_burst_slots_kernel,
    prepare_burst_decode_kernel,
    advance_burst_decode_kernel,
)

HEADS = 16
HEAD_DIM = 32
PREFILL_TILE = 64
MAX_GEMV_ROWS = 4
# note (XXXXRT666): beyond 64 rows the H200 projection saves more work by normalizing each input just once.
MAX_FUSED_PROJECTION_ROWS = 64
# note (XXXXRT666): GDC wait/signal helps Hopper Split-K decode up to 64 rows; at 128 rows plain PDL without GDC is slightly faster.
MAX_GDC_ROWS = 64
SPLITK_OUT_SPLITS = 4
SPLITK_DOWN_SPLITS = 8
# note (XXXXRT666): Buffers cover the largest burst. Small batches use fewer steps to limit work past EOS.
DECODE_BURST_STEPS = 6
# note (XXXXRT666): num_warps=4 already runs 128 threads per CTA, so flooring BLOCK at 128 compiles one binary for all batch sizes up to 128.
BURST_BLOCK_MIN = 128


def has_triton_gdc() -> bool:
    """Whether Triton runs here and has the grid dependency control intrinsics (wait and launch dependents)."""
    return current_platform.has_triton() and HAS_GDC


def supports_fused_attention(config: GPTSoVITSConfig, device: torch.device) -> bool:
    """The Triton kernels cover the released decoder shape: 16 heads of 32 channels and a 2048-wide feed-forward."""
    return (
        device.type == "cuda"
        and current_platform.has_triton()
        and config.hidden_size == HEADS * HEAD_DIM
        and config.intermediate_size == 2048
        and config.num_attention_heads == config.num_key_value_heads == HEADS
        and config.head_dim == HEAD_DIM
    )


def write_prefix_attention(
    projected: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    slots: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    phones: torch.Tensor,
    output: torch.Tensor,
    capacity: int,
) -> None:
    """Write valid outputs and KV for packed or graph-padded prompts with independent row starts."""
    grid = (triton.cdiv(capacity, PREFILL_TILE), lengths.numel() * HEADS)
    prefix_attention_kernel[grid](
        projected,
        keys,
        values,
        slots,
        starts,
        lengths,
        phones,
        output,
        HEADS,
        HEAD_DIM,
        HEAD_DIM**-0.5 * math.log2(math.e),
        PREFILL_TILE,
        num_warps=2,
    )


def supports_pdl(device: torch.device) -> bool:
    """True on Hopper SM90+ NVIDIA GPUs where Triton supports programmatic dependent launch."""
    return (
        device.type == "cuda"
        and current_platform.has_triton()
        and torch.cuda.get_device_capability(device)[0] >= 9
    )


def embed_decode_fused(
    tokens: torch.Tensor,
    lengths: torch.Tensor,
    pool_rows: torch.Tensor,
    phone_counts: torch.Tensor,
    audio_embedding: torch.Tensor,
    position_table: torch.Tensor,
    position_alpha: torch.Tensor,
    *,
    max_row: int,
    req_stride: int,
    launch_pdl: bool = False,
    use_gdc: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute decode embeddings and request KV table offsets in one launch."""
    rows = tokens.shape[0]
    hidden_size = audio_embedding.shape[1]
    output = audio_embedding.new_empty((rows, hidden_size))
    offsets = torch.empty((rows,), dtype=torch.int64, device=tokens.device)
    if launch_pdl:
        embed_decode_kernel[(rows,)](
            tokens,
            lengths,
            pool_rows,
            phone_counts,
            audio_embedding,
            position_table,
            position_alpha,
            output,
            offsets,
            max_row,
            req_stride,
            position_table.shape[0],
            hidden_size,
            use_gdc,
            num_warps=4,
            launch_pdl=True,
        )
    else:
        embed_decode_kernel[(rows,)](
            tokens,
            lengths,
            pool_rows,
            phone_counts,
            audio_embedding,
            position_table,
            position_alpha,
            output,
            offsets,
            max_row,
            req_stride,
            position_table.shape[0],
            hidden_size,
            False,
            num_warps=4,
        )
    return output, offsets


def decode_projection(
    inputs: torch.Tensor,
    layer: nn.Linear,
    *,
    launch_pdl: bool = False,
) -> torch.Tensor:
    """Use GEMV for small decode batches and the regular linear layer for larger matrices."""
    rows = inputs.shape[0]
    if rows > MAX_GEMV_ROWS:
        return layer(inputs)
    else:
        pass
    # note (XXXXRT666): for four rows on H200, reusing each weight for two inputs beat streaming it four times.
    tile = 2 if rows == MAX_GEMV_ROWS else 1
    output = inputs.new_empty(rows, layer.out_features)
    evict = "evict_first" if tile == 1 else ""
    if launch_pdl:
        projection_kernel[(layer.out_features // 2, rows // tile)](
            inputs,
            layer.weight,
            layer.bias,
            output,
            layer.in_features,
            layer.out_features,
            tile,
            evict,
            num_warps=2,
            launch_pdl=True,
        )
    else:
        projection_kernel[(layer.out_features // 2, rows // tile)](
            inputs,
            layer.weight,
            layer.bias,
            output,
            layer.in_features,
            layer.out_features,
            tile,
            evict,
            num_warps=2,
        )
    return output


def batched_decode_projection(
    inputs: torch.Tensor,
    layer: nn.Linear,
    *,
    relu: bool = False,
    launch_pdl: bool = False,
    use_gdc: bool = False,
) -> torch.Tensor:
    """Tile-tuned FP16 Triton GEMM for batched AR decode projections."""
    rows, in_features = inputs.shape
    out_features = layer.out_features
    block_m = 16
    block_n = 32 if rows <= 32 else 64
    block_k = 128
    output = inputs.new_empty((rows, out_features))
    grid = (out_features // block_n, triton.cdiv(rows, block_m))
    if launch_pdl:
        batched_gemm_kernel[grid](
            inputs,
            layer.weight,
            layer.bias,
            output,
            rows,
            in_features,
            out_features,
            block_m,
            block_n,
            block_k,
            relu,
            use_gdc,
            num_warps=4,
            launch_pdl=True,
        )
    else:
        batched_gemm_kernel[grid](
            inputs,
            layer.weight,
            layer.bias,
            output,
            rows,
            in_features,
            out_features,
            block_m,
            block_n,
            block_k,
            relu,
            False,
            num_warps=4,
        )
    return output


def splitk_residual_norm(
    residual: torch.Tensor,
    inputs: torch.Tensor,
    layer: nn.Linear,
    norm: nn.LayerNorm,
    partials: torch.Tensor,
    *,
    splits: int,
    launch_pdl: bool = False,
    use_gdc: bool = False,
) -> torch.Tensor:
    """Deterministic Split-K projection followed by fused partial reduction, residual add, and LayerNorm."""
    rows, in_features = inputs.shape
    out_features = layer.out_features
    block_m = 16
    block_n = 32
    block_k = 128
    normalized = residual.new_empty((rows, out_features))
    split_grid = (out_features // block_n, splits, triton.cdiv(rows, block_m))
    if launch_pdl:
        splitk_gemm_kernel[split_grid](
            inputs,
            layer.weight,
            partials,
            rows,
            in_features,
            out_features,
            block_m,
            block_n,
            block_k,
            splits,
            use_gdc,
            num_warps=4,
            launch_pdl=True,
        )
        reduce_residual_norm_kernel[(rows,)](
            residual,
            partials,
            layer.bias,
            norm.weight,
            norm.bias,
            normalized,
            norm.eps,
            out_features,
            rows,
            splits,
            use_gdc,
            num_warps=4,
            launch_pdl=True,
        )
    else:
        splitk_gemm_kernel[split_grid](
            inputs,
            layer.weight,
            partials,
            rows,
            in_features,
            out_features,
            block_m,
            block_n,
            block_k,
            splits,
            False,
            num_warps=4,
        )
        reduce_residual_norm_kernel[(rows,)](
            residual,
            partials,
            layer.bias,
            norm.weight,
            norm.bias,
            normalized,
            norm.eps,
            out_features,
            rows,
            splits,
            False,
            num_warps=4,
        )
    return normalized


def normalized_projection(
    residual: torch.Tensor,
    update: torch.Tensor,
    norm: nn.LayerNorm,
    projection: nn.Linear,
    *,
    relu: bool = False,
    launch_pdl: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the next residual and projection together for captured one-token decode."""
    rows, inputs = residual.shape
    if rows == 1:
        block_rows, block_columns, warps = 1, 2, 2
    elif rows <= MAX_GEMV_ROWS:
        block_rows, block_columns, warps = 1, 4, 2
    elif rows <= 16:
        block_rows, block_columns, warps = 16, 16, 4
    elif rows <= 32:
        block_rows, block_columns, warps = 16, 32, 4
    else:
        block_rows, block_columns, warps = 16, 64, 4
    outputs = projection.out_features
    normalized = torch.empty_like(residual)
    projected = residual.new_empty((rows, outputs))
    grid = (outputs // block_columns, triton.cdiv(rows, block_rows))
    if launch_pdl:
        normalized_projection_kernel[grid](
            residual,
            update,
            norm.weight,
            norm.bias,
            projection.weight,
            projection.bias,
            normalized,
            projected,
            norm.eps,
            inputs,
            outputs,
            rows,
            block_rows,
            block_columns,
            relu,
            num_warps=warps,
            launch_pdl=True,
        )
    else:
        normalized_projection_kernel[grid](
            residual,
            update,
            norm.weight,
            norm.bias,
            projection.weight,
            projection.bias,
            normalized,
            projected,
            norm.eps,
            inputs,
            outputs,
            rows,
            block_rows,
            block_columns,
            relu,
            num_warps=warps,
        )
    return normalized, projected


def decode_attention(
    projected: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    slots: torch.Tensor,
    offsets: torch.Tensor,
    lengths: torch.Tensor,
    indices: torch.Tensor,
    *,
    launch_pdl: bool = False,
    use_gdc: bool = False,
) -> torch.Tensor:
    """Attend once over each independent row and append its new key and value to the NHD pool."""
    rows = projected.shape[0]
    output = projected.new_empty(rows, HEADS * HEAD_DIM)
    # note (XXXXRT666): on H200 pairing two 64-byte heads aligns each KV read to a 128-byte cache line from 16 rows onward.
    if rows < 16:
        block, group, stages, warps = 512, 1, 2, 8
    else:
        block, group, stages, warps = 128, 2, 3, 4
    grid = (rows * HEADS // group,)
    if launch_pdl:
        decode_attention_kernel[grid](
            projected,
            keys,
            values,
            slots,
            offsets,
            lengths,
            indices,
            output,
            HEADS,
            HEAD_DIM,
            HEAD_DIM**-0.5 * math.log2(math.e),
            block,
            group,
            stages,
            use_gdc,
            num_warps=warps,
            launch_pdl=True,
        )
    else:
        decode_attention_kernel[grid](
            projected,
            keys,
            values,
            slots,
            offsets,
            lengths,
            indices,
            output,
            HEADS,
            HEAD_DIM,
            HEAD_DIM**-0.5 * math.log2(math.e),
            block,
            group,
            stages,
            False,
            num_warps=warps,
        )
    return output


def burst_block_size(rows: int) -> int:
    """Single-CTA block size for burst metadata kernels."""
    return max(BURST_BLOCK_MIN, triton.next_power_of_2(max(1, rows)))


def write_burst_slots(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    burst_slots: torch.Tensor,
) -> None:
    """Write burst_steps allocated KV slots per row into req_to_token in one launch."""
    count, burst_steps = burst_slots.shape
    block = burst_block_size(count)
    write_burst_slots_kernel[(1,)](
        req_to_token,
        req_pool_indices,
        seq_lens,
        burst_slots,
        count,
        burst_steps,
        req_to_token.stride(0),
        block,
        num_warps=4,
    )


def prepare_burst_decode(
    req_pool_indices: torch.Tensor,
    input_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    burst_slots: torch.Tensor,
    row_finished: torch.Tensor,
    generated_counts: torch.Tensor,
    max_new_tokens: torch.Tensor,
    decode_inputs: torch.Tensor,
    capacity: int,
    scratch_pool_row: int,
    eos_token_id: int,
) -> None:
    """Initialize graph decode_inputs for step 0 of a multi-step burst, masking already-finished and padded rows."""
    count, burst_steps = burst_slots.shape
    block = burst_block_size(capacity)
    prepare_burst_decode_kernel[(1,)](
        req_pool_indices,
        input_ids,
        seq_lens,
        burst_slots,
        row_finished,
        generated_counts,
        max_new_tokens,
        decode_inputs,
        count,
        capacity,
        burst_steps,
        decode_inputs.stride(0),
        scratch_pool_row,
        eos_token_id,
        block,
        num_warps=4,
    )


def advance_burst_decode(
    decode_inputs: torch.Tensor,
    next_token_ids: torch.Tensor,
    burst_slots: torch.Tensor,
    burst_tokens: torch.Tensor,
    last_tokens: torch.Tensor,
    row_finished: torch.Tensor,
    generated_counts: torch.Tensor,
    max_new_tokens: torch.Tensor,
    count: int,
    step: int,
    burst_steps: int,
    scratch_pool_row: int,
    eos_token_id: int,
) -> None:
    """Record the drawn token, retire EOS or capped rows on-device, and advance decode_inputs to the next burst step."""
    block = burst_block_size(count)
    advance_burst_decode_kernel[(1,)](
        decode_inputs,
        next_token_ids,
        burst_slots,
        burst_tokens,
        last_tokens,
        row_finished,
        generated_counts,
        max_new_tokens,
        count,
        step,
        burst_steps,
        decode_inputs.stride(0),
        scratch_pool_row,
        eos_token_id,
        block,
        num_warps=4,
    )


def warm_burst_decode_kernels(
    req_to_token: torch.Tensor,
    row_finished: torch.Tensor,
    generated_counts: torch.Tensor,
    max_new_tokens: torch.Tensor,
    decode_inputs: torch.Tensor,
    next_token_ids: torch.Tensor,
    burst_tokens: torch.Tensor,
    last_tokens: torch.Tensor,
    *,
    max_batch_size: int,
    scratch_pool_row: int,
    eos_token_id: int,
) -> None:
    """Compile the out-of-graph burst-decode Triton kernels for every reachable block size without writing state."""
    if not current_platform.has_triton() or decode_inputs.device.type != "cuda":
        return
    else:
        pass
    device = decode_inputs.device
    dummy_indices = torch.zeros((1,), dtype=torch.int64, device=device)
    dummy_burst_slots = torch.zeros(
        (1, DECODE_BURST_STEPS), dtype=torch.int64, device=device
    )
    block = BURST_BLOCK_MIN
    limit = burst_block_size(max_batch_size)
    while block <= limit:
        write_burst_slots_kernel[(1,)](
            req_to_token,
            dummy_indices,
            dummy_indices,
            dummy_burst_slots,
            0,
            DECODE_BURST_STEPS,
            req_to_token.stride(0),
            block,
            num_warps=4,
        )
        prepare_burst_decode_kernel[(1,)](
            dummy_indices,
            dummy_indices,
            dummy_indices,
            dummy_burst_slots,
            row_finished,
            generated_counts,
            max_new_tokens,
            decode_inputs,
            0,
            0,
            DECODE_BURST_STEPS,
            decode_inputs.stride(0),
            scratch_pool_row,
            eos_token_id,
            block,
            num_warps=4,
        )
        advance_burst_decode_kernel[(1,)](
            decode_inputs,
            next_token_ids,
            dummy_burst_slots,
            burst_tokens,
            last_tokens,
            row_finished,
            generated_counts,
            max_new_tokens,
            0,
            0,
            DECODE_BURST_STEPS,
            decode_inputs.stride(0),
            scratch_pool_row,
            eos_token_id,
            block,
            num_warps=4,
        )
        block *= 2
