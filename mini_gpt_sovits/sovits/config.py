# SPDX-License-Identifier: Apache-2.0
"""SoVITS checkpoint versions and model hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args


SoVITSVersion = Literal["v2", "v2Pro", "v2ProPlus", "v5dev", "v5turbo"]
DEFAULT_SENTENCE_BATCH_SIZE = 4
# note (XXXXRT666): semantic codes advance at 25 Hz, content features at 50 Hz and V5 mel frames at 100 Hz.
SEMANTIC_FRAME_STRIDE = 2
V5_FEATURE_FRAME_STRIDE = 2
V5_REFERENCE_FRAMES = 500
# note (XXXXRT666): on H200, increasing from 8 to 16 rows saved under 2% for V5 and cost another 1.6 GiB.
CUDA_SENTENCE_BATCH_SIZES: dict[SoVITSVersion, int] = {
    "v2Pro": 16,
    "v2ProPlus": 16,
    "v5turbo": 8,
    "v5dev": 8,
}
# note (XXXXRT666): GPUs of 8 GB and less run a quarter of these batches. The graphs and activations of full ones do not fit beside the decoder, and for a few requests they are no faster.
SMALL_GPU_MEMORY = 10 << 30
SMALL_GPU_BATCH_DIVISOR = 4
# note (XXXXRT666): the first audio of a stream is made from this many semantic tokens of its first sentence, which give at most HEAD_SECONDS of audio.
HEAD_TOKENS = 32
HEAD_SECONDS = 0.9
# note (XXXXRT666): the listener hears a pause if the rest of the sentence comes after the head has played. How long it takes depends on the GPU, the load and the length of the sentence, so a head is only sent if it outlasts the longest wait per phone of this many recent streams by this factor.
HEAD_WAITS = 8
HEAD_MARGIN = 1.25
# note (XXXXRT666): a head is extra work for the vocoder, so only streams that run beside few other requests get one. On an H200, V5 heads took 6% to 9% of the throughput of four streams without starting their audio sooner, v2 heads halved the wait of four streams at the same throughput.
HEAD_REQUEST_LIMITS: dict[SoVITSVersion, int] = {"v2": 4, "v2Pro": 4, "v2ProPlus": 4, "v5dev": 2, "v5turbo": 2}
# note (XXXXRT666): the content encoder still changes the last tokens of a head when more follow, so they wait for the rest.
HEAD_UNSETTLED_TOKENS = 4
# note (XXXXRT666): the content encoder attends to all of its input and slurs the first syllables of a head that it reads alone, so the end of the reference goes in front. With the head this fills the graphs of 320 frames.
HEAD_CONTEXT_TOKENS = 128
SOVITS_VERSIONS: tuple[SoVITSVersion, ...] = get_args(SoVITSVersion)
# note (XXXXRT666): V5 replaces the VITS flow and generator with flow-matching mels and a 48 kHz vocoder
VITS_DECODER_VERSIONS: tuple[SoVITSVersion, ...] = ("v2", "v2Pro", "v2ProPlus")
FLOW_MATCHING_VERSIONS: tuple[SoVITSVersion, ...] = ("v5dev", "v5turbo")
# note (XXXXRT666): v2Pro and v2ProPlus add a speaker-verification embedding to the timbre vector
SPEAKER_EMBEDDING_VERSIONS: tuple[SoVITSVersion, ...] = ("v2Pro", "v2ProPlus")


@dataclass(kw_only=True)
class SoVITSConfig:
    """Hyperparameters of one converted checkpoint; field names follow the checkpoint config."""

    version: SoVITSVersion
    sampling_rate: int
    filter_length: int
    hop_length: int
    win_length: int
    inter_channels: int
    hidden_channels: int
    filter_channels: int
    n_heads: int
    n_layers: int
    kernel_size: int
    resblock_kernel_sizes: list[int]
    resblock_dilation_sizes: list[list[int]]
    upsample_rates: list[int]
    upsample_initial_channel: int
    upsample_kernel_sizes: list[int]
    gin_channels: int

    @property
    def uses_speaker_embedding(self) -> bool:
        return self.version in SPEAKER_EMBEDDING_VERSIONS
