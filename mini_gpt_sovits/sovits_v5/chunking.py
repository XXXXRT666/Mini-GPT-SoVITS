# SPDX-License-Identifier: Apache-2.0
"""Chunked SoVITS V5 mel synthesis: each chunk is prompted by the reference and the previous chunk's tail."""

from __future__ import annotations

import torch

from mini_gpt_sovits.sovits_v5.block_cache import BlockCacheConfig
from mini_gpt_sovits.sovits_v5.cfm import ConditionalFlowMatching


TOTAL_CHUNK_FRAMES = 1000
MAX_TARGET_CHUNK_FRAMES = 640
ROLLING_TAIL_FRAMES = 32
NOISE_TEMPERATURE = 0.875


def rolling_prompt(reference: torch.Tensor, made: torch.Tensor) -> torch.Tensor:
    """The reference [batch, channels, frames] with its end replaced by the last frames before the next chunk."""
    frames = reference.shape[-1]
    tail_frames = min(ROLLING_TAIL_FRAMES, frames, made.shape[-1])
    return torch.cat((reference[..., : frames - tail_frames], made[..., -tail_frames:]), dim=-1)


def synthesize_mel(
    flow: ConditionalFlowMatching,
    reference_features: torch.Tensor,
    target_features: torch.Tensor,
    reference_mel: torch.Tensor,
    *,
    flow_steps: int,
    guidance_rate: float,
    target_lengths: list[int],
    generators: list[torch.Generator | None],
    block_cache_config: BlockCacheConfig,
    previous: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Normalized mel [batch, mel, target frames] float32 for target_features [batch, 512, target frames].

    Targets are sorted longest first. References have the same frame count and each row keeps its own rolling tail. previous holds the features and the mel of earlier frames of the same sentences, which the targets go on from.
    """
    reference_frames = reference_mel.shape[-1]
    assert reference_frames == reference_features.shape[-1] and reference_frames > 0
    chunk_frames = min(TOTAL_CHUNK_FRAMES - reference_frames, MAX_TARGET_CHUNK_FRAMES)
    batch, _, frames = target_features.shape
    reference_mel = reference_mel.expand(batch, -1, -1)
    reference_features = reference_features.expand(batch, -1, -1)
    prompt_mel, prompt_features = reference_mel, reference_features
    if previous is not None:
        prompt_mel = rolling_prompt(reference_mel.float(), previous[1])
        prompt_features = rolling_prompt(reference_features, previous[0])
    else:
        pass
    mel = reference_mel.new_zeros(batch, reference_mel.shape[1], frames)
    for start_frame in range(0, frames, chunk_frames):
        end_frame = min(start_frame + chunk_frames, frames)
        frame_lengths = [
            reference_frames + min(length, end_frame) - start_frame for length in target_lengths if length > start_frame
        ]
        active = len(frame_lengths)
        target_chunk = target_features[:active, :, start_frame:end_frame]
        conditioning = torch.cat((prompt_features[:active], target_chunk), dim=-1).transpose(1, 2)
        generated_mel = flow.sample(
            conditioning,
            prompt_mel[:active],
            flow_steps=flow_steps,
            guidance_rate=guidance_rate,
            temperature=NOISE_TEMPERATURE,
            frame_lengths=frame_lengths,
            generators=generators[:active],
            block_cache_config=block_cache_config,
        )[..., reference_frames:]
        mel[:active, :, start_frame:end_frame] = generated_mel
        if end_frame == frames:
            break
        else:
            pass
        # note (XXXXRT666): later chunks keep the reference prompt but end it with this chunk's last frames
        prompt_mel = rolling_prompt(reference_mel[:active].float(), generated_mel)
        prompt_features = rolling_prompt(reference_features[:active], target_chunk)
    return mel
