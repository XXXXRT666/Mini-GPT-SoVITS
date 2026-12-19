# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS draws for the 1,025-token semantic vocabulary: repetition penalty, top-p, temperature and top-k in one kernel per row."""

from __future__ import annotations

import torch
lazy import triton

lazy from mini_gpt_sovits.t2s.top_k_triton import draw_top_k_kernel


TOP_K_LIMIT = 16
SEMANTIC_VOCAB_SIZE = 1025


def draw_top_k(
    logits: torch.Tensor,
    slots: torch.Tensor,
    seen: torch.Tensor,
    parameters: torch.Tensor,
    top_ks: torch.Tensor,
    seeds: torch.Tensor,
    seeded: torch.Tensor,
    counts: torch.Tensor,
    races: torch.Tensor | None,
    output: torch.Tensor,
    eos_token_id: int,
    *,
    rng_counter: torch.Tensor | None = None,
    launch_pdl: bool = False,
    use_gdc: bool = False,
) -> None:
    """Advance each live sampler slot and write the next ids into a captured batch buffer."""
    use_races = races is not None
    race_buffer = races if races is not None else logits
    counter_buffer = rng_counter if rng_counter is not None else counts
    if launch_pdl:
        draw_top_k_kernel[(slots.numel(),)](
            logits,
            slots,
            seen,
            parameters,
            top_ks,
            seeds,
            seeded,
            counts,
            race_buffer,
            counter_buffer,
            output,
            SEMANTIC_VOCAB_SIZE,
            eos_token_id,
            counts.numel(),
            triton.next_power_of_2(SEMANTIC_VOCAB_SIZE),
            TOP_K_LIMIT,
            use_races,
            use_gdc,
            num_warps=8,
            launch_pdl=True,
        )
    else:
        draw_top_k_kernel[(slots.numel(),)](
            logits,
            slots,
            seen,
            parameters,
            top_ks,
            seeds,
            seeded,
            counts,
            race_buffer,
            counter_buffer,
            output,
            SEMANTIC_VOCAB_SIZE,
            eos_token_id,
            counts.numel(),
            triton.next_power_of_2(SEMANTIC_VOCAB_SIZE),
            TOP_K_LIMIT,
            use_races,
            False,
            num_warps=8,
        )
