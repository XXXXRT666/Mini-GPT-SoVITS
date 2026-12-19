# SPDX-License-Identifier: Apache-2.0
"""Seeded draws: MurmurHash3 of (seed, position, vocabulary id) as Gumbel noise, after SGLang's murmur_hash and multinomial_with_seed (Apache-2.0)."""

from __future__ import annotations

import torch

from mini_gpt_sovits.platform import current_platform

UINT32_MASK = 0xFFFFFFFF


def rotate_left(value: torch.Tensor, shift: int) -> torch.Tensor:
    return ((value << shift) | (value >> (32 - shift))) & UINT32_MASK


def torch_murmur3_mix(hashed: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    key = (key * 0xCC9E2D51) & UINT32_MASK
    key = rotate_left(key, 15)
    key = (key * 0x1B873593) & UINT32_MASK
    hashed = hashed ^ key
    hashed = rotate_left(hashed, 13)
    return (hashed * 5 + 0xE6546B64) & UINT32_MASK


def torch_murmur_hash32(
    seeds: torch.Tensor, positions: torch.Tensor, columns: torch.Tensor
) -> torch.Tensor:
    """int64 [rows, columns] holding the uint32 hashes, in int64 arithmetic for devices without Triton."""
    seeds = seeds.to(torch.int64)[:, None]
    hashed = torch.zeros_like(seeds)
    hashed = torch_murmur3_mix(hashed, seeds & UINT32_MASK)
    hashed = torch_murmur3_mix(hashed, (seeds >> 32) & UINT32_MASK)
    hashed = torch_murmur3_mix(hashed, positions.to(torch.int64)[:, None] & UINT32_MASK)
    hashed = torch_murmur3_mix(hashed, columns.to(torch.int64)[None, :] & UINT32_MASK)
    hashed = hashed ^ 16
    hashed = hashed ^ (hashed >> 16)
    hashed = (hashed * 0x85EBCA6B) & UINT32_MASK
    hashed = hashed ^ (hashed >> 13)
    hashed = (hashed * 0xC2B2AE35) & UINT32_MASK
    return hashed ^ (hashed >> 16)


def multinomial_with_seed(
    log_probabilities: torch.Tensor, seeds: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """One id per row [rows, 1], drawn by the Gumbel-max trick with noise from the row's seed and position."""
    rows, columns = log_probabilities.shape
    column_ids = torch.arange(columns, device=log_probabilities.device)
    if current_platform.has_triton() and log_probabilities.is_cuda:
        hashed = triton_murmur_hash32(seeds.to(torch.uint64), positions, column_ids)
    else:
        hashed = torch_murmur_hash32(seeds, positions, column_ids)
    # note (XXXXRT666): float64 keeps the Gumbel noise stable; both ends are clamped so a hash of 0 or 2**32 - 1 stays finite.
    noise = hashed.to(torch.float64) / UINT32_MASK
    noise.log_().clamp_(min=torch.finfo(noise.dtype).min, max=-(2.0**-32)).neg_()
    noise.log_().neg_()
    noise.add_(log_probabilities.to(torch.float64))
    return torch.argmax(noise, dim=1, keepdim=True)


if current_platform.has_triton():
    import triton
    import triton.language as tl


    @triton.jit
    def rotl32(x, r: tl.constexpr) -> tl.uint32:
        x = x.to(tl.uint64)
        return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


    @triton.jit
    def fmix32(h: tl.uint32) -> tl.uint32:
        h ^= h >> 16
        h = (h * 0x85EBCA6B) & 0xFFFFFFFF
        h ^= h >> 13
        h = (h * 0xC2B2AE35) & 0xFFFFFFFF
        h ^= h >> 16
        return h


    @triton.jit
    def murmur3_mix(h: tl.uint32, k: tl.uint32) -> tl.uint32:
        c1: tl.uint32 = 0xCC9E2D51
        c2: tl.uint32 = 0x1B873593
        r1: tl.constexpr = 15
        r2: tl.constexpr = 13
        mm: tl.uint32 = 5
        nn: tl.uint32 = 0xE6546B64

        k = (k * c1) & 0xFFFFFFFF
        k = rotl32(k, r1)
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
        h = rotl32(h, r2)
        h = (h * mm + nn) & 0xFFFFFFFF
        return h

    @triton.jit
    def murmur_hash32_kernel(
        seed_ptr, positions_ptr, col_indices_ptr, output_ptr, num_rows, num_cols, BLOCK_SIZE: tl.constexpr
    ):
        pid_row = tl.program_id(0)
        pid_col = tl.program_id(1)
        col_offsets = pid_col * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < num_cols
        seed = tl.load(seed_ptr + pid_row).to(tl.uint64)
        pos = tl.load(positions_ptr + pid_row).to(tl.uint32)
        col = tl.load(col_indices_ptr + col_offsets, mask=mask, other=0).to(tl.uint32)
        h: tl.uint32 = 0
        k: tl.uint32 = (seed & 0xFFFFFFFF).to(tl.uint32)
        h = murmur3_mix(h, k)
        k = ((seed >> 32) & 0xFFFFFFFF).to(tl.uint32)
        h = murmur3_mix(h, k)
        h = murmur3_mix(h, pos)
        h = murmur3_mix(h, col)
        h ^= 16
        h = fmix32(h)
        tl.store(output_ptr + pid_row * num_cols + col_offsets, h, mask=mask)

    def triton_murmur_hash32(
        seeds: torch.Tensor, positions: torch.Tensor, columns: torch.Tensor
    ) -> torch.Tensor:
        rows = seeds.shape[0]
        count = columns.shape[0]
        hashed = torch.empty((rows, count), dtype=torch.uint32, device=seeds.device)
        block = 1024
        murmur_hash32_kernel[(rows, triton.cdiv(count, block))](
            seeds, positions, columns, hashed, rows, count, BLOCK_SIZE=block
        )
        return hashed
