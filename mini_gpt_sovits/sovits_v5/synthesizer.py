# SPDX-License-Identifier: Apache-2.0
"""SoVITS V5 inference: semantic ids and phones to flow-matching mels, then 48 kHz audio."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file

from mini_gpt_sovits import nn
from mini_gpt_sovits.config import (
    CUDA_V5DEV_FLOW_STEPS,
    DEFAULT_FLOW_STEPS,
)
from mini_gpt_sovits.cuda_kernels.launcher import supports_cuda_kernels
from mini_gpt_sovits.frontend.symbols import SYMBOLS
from mini_gpt_sovits.platform import current_platform
from mini_gpt_sovits.sovits.config import (
    SEMANTIC_FRAME_STRIDE,
    V5_FEATURE_FRAME_STRIDE,
    V5_REFERENCE_FRAMES,
    SoVITSVersion,
)
from mini_gpt_sovits.sovits.decoder import (
    Generator,
    WaveNet,
    frame_mask,
    padded_lengths,
)
from mini_gpt_sovits.sovits.style_encoder import MelStyleEncoder
from mini_gpt_sovits.sovits.synthesizer import (
    STYLE_FREQUENCY_BINS,
    ContentBatch,
    SemanticCodec,
    SentenceHead,
    VoiceReference,
    batch_content,
    head_content,
    shared_voice,
)
from mini_gpt_sovits.sovits.text_encoder import (
    TextEncoder,
    speed_adjusted_lengths,
)
from mini_gpt_sovits.sovits_v5.block_cache import (
    FRONT_BLOCK_COUNTS,
    BlockCacheConfig,
    warm_block_cache_kernels,
)
from mini_gpt_sovits.sovits_v5.cfm import ConditionalFlowMatching
from mini_gpt_sovits.sovits_v5.chunking import (
    ROLLING_TAIL_FRAMES,
    TOTAL_CHUNK_FRAMES,
    synthesize_mel,
)
from mini_gpt_sovits.sovits_v5.content import FeatureChain, FeatureChainGraph
from mini_gpt_sovits.sovits_v5.dit import TEXT_CHANNELS, DiTBlockGraph
from mini_gpt_sovits.sovits_v5.mel import MEL_CHANNELS, denormalize_mel
from mini_gpt_sovits.sovits_v5.sampler import FlowSampler, Schedule, Voice
from mini_gpt_sovits.sovits_v5.vocoder import VocoderConfig
from mini_gpt_sovits.utils.lru_cache import TensorLruCache


# note (XXXXRT666): on H200 four guided sentences fitting 896 or 768 frames saved 29 or 68 ms over 32 steps padded to 1000.
GRAPH_FRAME_CAPACITIES = (768, 896, TOTAL_CHUNK_FRAMES)
# note (XXXXRT666): the V5 waveform generator consumes 100 Hz mel frames.
WAVEFORM_FRAME_CAPACITIES = (384, 640, 896)
# note (XXXXRT666): a sample depends on this many mel frames to each side, by the kernel sizes and dilations of the generator.
GENERATOR_REACH_FRAMES = 12
# note (XXXXRT666): 50 Hz content frame and phone capacities for CUDA-graphed V5 content encoding.
CONTENT_FRAME_CAPACITIES = ((192, 96), (320, 160), (448, 224))
CONTENT_GRAPH_ROW_COUNTS = (1, 4, 8, 16)
# note (XXXXRT666): one more capacity for the kernels: an eighth of the batches of a mixed load have a sentence of more than 9 s.
LONG_CONTENT_CAPACITY = 640, 320
# note (XXXXRT666): a ten-second 100 Hz reference takes about 2 MiB at 512 float32 channels.
REFERENCE_CACHE_BYTES = 32 * 1024 * 1024
# note (XXXXRT666): a voice's keys and values take 45 MiB for V5turbo and 352 MiB for V5dev, and 5 to 15 ms to make again. Smaller GPUs keep up to a twelfth of their memory.
VOICE_CACHE_BYTES = 2 * 1024 * 1024 * 1024
FEATURE_WAVENET_LAYERS = 8


def supports_v5_block_graphs(device: torch.device, dtype: torch.dtype) -> bool:
    return (
        device.type == "cuda"
        and current_platform.has_triton()
        and dtype == torch.float16
        and torch.cuda.get_device_capability(device)[0] >= 8
    )


@dataclass(kw_only=True)
class SoVITSV5Config:
    """Hyperparameters of a V5 sovits/config.json; sampling_rate is the reference audio rate."""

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
    gin_channels: int


class WaveNetEncoder(nn.Module):
    """Projection, timbre-conditioned WaveNet and projection over [batch, channels, mel frames]."""

    def __init__(self, *, channels: int, timbre_channels: int) -> None:
        super().__init__()
        self.pre = nn.Conv1d(channels, channels, 1)
        self.enc = WaveNet(
            hidden_channels=channels,
            timbre_channels=timbre_channels,
            layer_count=FEATURE_WAVENET_LAYERS,
        )
        self.proj = nn.Conv1d(channels, channels, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        conditioning: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.proj(self.enc(self.pre(hidden_states), conditioning, valid_mask))


class SoVITSV5Synthesizer(SemanticCodec):
    """SoVITS v5dev and v5turbo at inference; attribute names follow the checkpoint keys."""

    def __init__(self, config: SoVITSV5Config, vocoder_config: VocoderConfig) -> None:
        super().__init__()
        self.config = config
        self.content_graphs: list[ContentFeatureGraph | FeatureChainGraph] = []
        self.version = config.version
        self.sample_rate = vocoder_config.sampling_rate
        self.samples_per_frame = math.prod(vocoder_config.upsample_rates)
        self.enc_p = TextEncoder(
            out_channels=None,
            hidden_channels=config.hidden_channels,
            filter_channels=config.filter_channels,
            head_count=config.n_heads,
            layer_count=config.n_layers,
            kernel_size=config.kernel_size,
            vocabulary_size=len(SYMBOLS),
        )
        self.ref_enc = MelStyleEncoder(in_channels=STYLE_FREQUENCY_BINS, style_vector_channels=config.gin_channels)
        self.bridge = nn.Sequential(nn.Conv1d(config.inter_channels, TEXT_CHANNELS, 1), nn.LeakyReLU())
        self.wns1 = WaveNetEncoder(channels=TEXT_CHANNELS, timbre_channels=config.gin_channels)
        self.cfm = ConditionalFlowMatching()
        # note (XXXXRT666): with the CUDA kernels the sampler replaces the cfm's own integration.
        self.sampler: FlowSampler | None = None
        self.voice_cache = TensorLruCache[Voice](max_bytes=VOICE_CACHE_BYTES)
        self.reference_cache = TensorLruCache[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]](
            max_bytes=REFERENCE_CACHE_BYTES
        )
        self.vocoder = Generator(
            initial_channels=vocoder_config.mel_channels,
            resblock_kernel_sizes=vocoder_config.resblock_kernel_sizes,
            resblock_dilation_sizes=vocoder_config.resblock_dilation_sizes,
            upsample_rates=vocoder_config.upsample_rates,
            upsample_initial_channel=vocoder_config.upsample_initial_channel,
            upsample_kernel_sizes=vocoder_config.upsample_kernel_sizes,
            timbre_channels=0,
            has_output_bias=True,
        )

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        config: SoVITSV5Config,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_batch_size: int,
        guidance_rate: float = 0.0,
        block_cache_config: BlockCacheConfig,
    ) -> SoVITSV5Synthesizer:
        """Load the V5 weights, select the flow and waveform precision and capture the graphs of the default sampling at guidance_rate."""
        vocoder_values = json.loads((directory / "vocoder" / "config.json").read_text(encoding="utf-8"))
        if not isinstance(vocoder_values, dict):
            raise ValueError(f"{directory / 'vocoder' / 'config.json'} is not a JSON object")
        else:
            pass
        # note (XXXXRT666): built on the device, not on meta, so the flow model's computed buffers are real
        with torch.device(device):
            model = cls(config, VocoderConfig(**vocoder_values))
        weights = load_file(directory / "sovits" / "model.safetensors", device=str(device))
        vocoder_weights = load_file(directory / "vocoder" / "model.safetensors", device=str(device))
        weights.update({f"vocoder.{name}": tensor for name, tensor in vocoder_weights.items()})
        model.load_state_dict(weights)
        # note (XXXXRT666): the model holds copies, and a 6 GB GPU needs this memory for the graphs.
        del weights, vocoder_weights
        model.cfm.to(dtype=dtype)
        use_graphs = supports_v5_block_graphs(device, dtype)
        if use_graphs:
            major, minor = torch.cuda.get_device_capability(device)
            use_fp8 = major >= 9 or (major, minor) == (8, 9)
        else:
            use_fp8 = False
        model.cfm.estimator.fuse_projections(fp8=use_fp8)
        model.eval().requires_grad_(False)
        if use_graphs and supports_cuda_kernels(device):
            model.use_kernels(max_batch_size, guidance_rate, block_cache_config)
        elif use_graphs:
            # note (XXXXRT666): keeping the mel projection and first upsampling stage in float32 preserved at least 54 dB SNR on the H200 speech samples.
            model.vocoder.ups[1:].half()
            model.vocoder.resblocks[model.vocoder.blocks_per_upsample :].half()
            model.vocoder.conv_post.half()
            model.vocoder.use_channels_last()
            model.vocoder.capture_waveforms(WAVEFORM_FRAME_CAPACITIES)
            model.capture_content_graphs(max_batch_size)
            cache = block_cache_config
            cache_front_blocks = FRONT_BLOCK_COUNTS[cache.mode] if cache.mode != "auto" and cache.threshold > 0 else 0
            model.capture_block_graphs(max_batch_size, cache_front_blocks, cache.downsample)
        else:
            pass
        return model

    def use_kernels(self, max_batch_size: int, guidance_rate: float, block_cache_config: BlockCacheConfig) -> None:
        """Run the flow and the waveform generator in CUDA kernels, with graphs for the default sampling."""
        default_steps = CUDA_V5DEV_FLOW_STEPS if self.version == "v5dev" else DEFAULT_FLOW_STEPS[self.version]
        branches = 2 if self.version == "v5dev" else 1
        self.sampler = FlowSampler(self.cfm.estimator, max_rows=branches * max_batch_size, cache=block_cache_config)
        self.sampler.capture(self.sampler.schedule(default_steps, guidance_rate))
        memory = torch.cuda.get_device_properties(self.cfm.estimator.proj_out.weight.device).total_memory
        self.voice_cache.max_bytes = min(VOICE_CACHE_BYTES, memory // 12)
        for block in self.cfm.estimator.transformer_blocks:
            # note (XXXXRT666): the sampler has its own copies of these weights.
            del block.attn, block.ff
        self.vocoder.half()
        long_frames = LONG_CONTENT_CAPACITY[0] * V5_FEATURE_FRAME_STRIDE
        self.vocoder.capture_waveforms((*WAVEFORM_FRAME_CAPACITIES, long_frames), max_batch_size=max_batch_size)
        self.capture_content_graphs(max_batch_size)

    def voice(self, reference: VoiceReference, schedule: Schedule) -> Voice:
        """What the sampler keeps of a reference."""
        assert self.sampler is not None
        key = (reference.key, schedule.flow_steps, schedule.branches) if reference.key is not None else None
        voice = self.voice_cache.get(key)
        if voice is None:
            _, _, features, mel = self.condition(reference)
            voice = self.sampler.prepare_voice(schedule, features, mel)
            self.voice_cache.put(key, voice)
        else:
            pass
        return voice

    def capture_content_graphs(self, max_batch_size: int) -> None:
        """Capture the content encoder, bridge and WaveNet for the supported sentence batches."""
        device = self.enc_p.ssl_proj.weight.device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        pool = torch.cuda.graph_pool_handle()
        row_counts = [row_count for row_count in CONTENT_GRAPH_ROW_COUNTS if row_count <= max_batch_size]
        if max_batch_size not in row_counts:
            row_counts.append(max_batch_size)
        else:
            pass
        capacities: tuple[tuple[int, int], ...] = CONTENT_FRAME_CAPACITIES
        capture: Callable[..., ContentFeatureGraph | FeatureChainGraph] = partial(ContentFeatureGraph, self)
        if self.sampler is not None:
            most_frames, most_phones = CONTENT_FRAME_CAPACITIES[-1]
            capture = partial(FeatureChainGraph, FeatureChain(self, frames=most_frames, phones=most_phones))
            capacities = *CONTENT_FRAME_CAPACITIES, LONG_CONTENT_CAPACITY
        else:
            pass
        self.content_graphs = [
            capture(row_count, content_frame_capacity, phone_capacity, stream, pool)
            for row_count in sorted(row_counts)
            for content_frame_capacity, phone_capacity in capacities
        ]
        torch.cuda.current_stream(device).wait_stream(stream)

    def capture_block_graphs(
        self,
        max_batch_size: int,
        cache_front_blocks: int = 0,
        block_cache_downsample: int = 4,
    ) -> None:
        """Capture DiT blocks for the supported sentence batches, including classifier-free guidance."""
        row_counts = [1 << exponent for exponent in range((2 * max_batch_size - 1).bit_length() + 1)]
        # note (XXXXRT666): three, five and six guided sentences can use these graphs. After a cache decision the 10- and 12-row graphs also avoid padding partial misses to 16.
        if self.version == "v5dev":
            row_counts.extend(rows for rows in (6, 10, 12) if rows <= 2 * max_batch_size)
        elif self.version == "v5turbo":
            # note (XXXXRT666): turbo runs every block, so avoid rounding a ready group of five to eight rows.
            row_counts.extend(rows for rows in (3, 5, 6, 7, 9, 10, 11, 12) if rows <= max_batch_size)
        else:
            pass
        weight = self.cfm.estimator.proj_out.weight
        # note (XXXXRT666): time modulation depends only on the frozen weights and the Euler schedule. Keep one table across chunks, independent of the voice.
        default_steps = CUDA_V5DEV_FLOW_STEPS if self.version == "v5dev" else DEFAULT_FLOW_STEPS[self.version]
        self.cfm.default_modulations = self.cfm.estimator.step_modulations(default_steps, weight.device)
        # note (XXXXRT666): serial replays share one input and output buffer. A cache decision needs the front output to survive a second graph, so it has its own buffer outside the graph pool.
        max_tokens = max(row_counts) * max(GRAPH_FRAME_CAPACITIES)
        workspace = weight.new_zeros(max_tokens, weight.shape[1])
        mel_workspace = weight.new_zeros(max_tokens, weight.shape[0])
        velocity_workspace = weight.new_zeros(max_tokens, weight.shape[0])
        mask_workspace = weight.new_ones(max_tokens, 1)
        front_workspace = torch.zeros_like(workspace) if cache_front_blocks else None
        capture = partial(
            DiTBlockGraph,
            self.cfm.estimator,
            stream=torch.cuda.Stream(device=weight.device),
            pool=torch.cuda.graph_pool_handle(),
        )
        for rows in sorted(row_counts):
            self.cfm.block_graphs[rows] = []
            for frames in GRAPH_FRAME_CAPACITIES:
                states = workspace[: rows * frames].view(rows, frames, -1)
                self.cfm.block_graphs[rows].append(
                    capture(
                        states,
                        mel_workspace=mel_workspace,
                        velocity_workspace=velocity_workspace,
                        mask_workspace=mask_workspace,
                    )
                )
                if front_workspace is not None:
                    front = front_workspace[: rows * frames].view(rows, frames, -1)
                    parts = self.cfm.cache_graphs.setdefault((cache_front_blocks, frames), {})
                    parts[rows] = (
                        capture(front, block_range=slice(cache_front_blocks)),
                        capture(states, block_range=slice(cache_front_blocks, None)),
                    )
                else:
                    pass
        if cache_front_blocks > 0:
            warm_block_cache_kernels(
                channels=weight.shape[1],
                dtype=weight.dtype,
                device=weight.device,
                max_rows=2 * max_batch_size,
                max_samples=(TOTAL_CHUNK_FRAMES + block_cache_downsample - 1) // block_cache_downsample,
            )
        else:
            pass

    def content_features(
        self,
        batch: ContentBatch,
        timbre_embedding: torch.Tensor,
        conditioning: torch.Tensor,
        speed: float,
        mel_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        """Semantic ids and phone ids to flow conditioning [batch, 512, mel frames]."""
        row_count = batch.phone_ids.shape[0]
        semantic_count = batch.semantic_ids.shape[-1]
        phone_count = batch.phone_ids.shape[-1]
        if speed == 1 and min(batch.content_lengths) > 0 and min(batch.phone_lengths) > 0:
            for graph in self.content_graphs:
                if (
                    row_count <= graph.phone_ids.shape[0]
                    and semantic_count <= graph.semantic_ids.shape[-1]
                    and phone_count <= graph.phone_ids.shape[-1]
                ):
                    return graph.replay(batch, timbre_embedding, conditioning)
                else:
                    pass
        else:
            pass
        hidden_states = self.bridge(
            self.enc_p.encode(
                self.semantic_content(batch.semantic_ids),
                batch.phone_ids,
                timbre_embedding,
                speed,
                content_lengths=batch.content_lengths,
                phone_lengths=batch.phone_lengths,
            )
        )
        hidden_states = torch.repeat_interleave(hidden_states, V5_FEATURE_FRAME_STRIDE, dim=-1)
        return self.wns1(
            hidden_states,
            conditioning,
            frame_mask(mel_lengths, hidden_states.shape[-1]),
        )

    def condition(self, reference: VoiceReference) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Align and crop each voice before combining references of different lengths."""
        cached = self.reference_cache.get(reference.key)
        if cached is not None:
            assert isinstance(cached, tuple)
            return cached
        else:
            assert reference.mel is not None
            assert reference.prompt_semantic_ids is not None
            assert reference.prompt_phone_ids is not None
        timbre = self.ref_enc(reference.spectrogram[:, :STYLE_FREQUENCY_BINS].float())
        # note (XXXXRT666): projecting the same voice at different batch widths changes cuDNN rounding, which the Euler updates amplify.
        conditioning = self.wns1.enc.cond_layer(timbre)
        features = self.content_features(
            batch_content([reference.prompt_semantic_ids], [reference.prompt_phone_ids]),
            timbre,
            conditioning,
            1.0,
            None,
        )
        end = min(features.shape[-1], reference.mel.shape[-1])
        start = max(0, end - V5_REFERENCE_FRAMES)
        condition = (
            timbre,
            conditioning,
            features[..., start:end],
            reference.mel[..., start:end],
        )
        self.reference_cache.put(reference.key, condition)
        return condition

    def target_features(
        self,
        semantic_ids: list[torch.Tensor],
        phone_ids: list[torch.Tensor],
        references: list[VoiceReference],
        *,
        speed: float,
    ) -> tuple[torch.Tensor, list[int]]:
        """Flow conditioning [batch, 512, mel frames] of sentences sorted longest first, and their mel lengths."""
        conditions = [self.condition(references[0])] if shared_voice(references) else map(self.condition, references)
        timbre_embedding, conditioning = (torch.cat(parts) for parts in list(zip(*conditions, strict=True))[:2])
        batch = batch_content(semantic_ids, phone_ids)
        lengths = [frames * V5_FEATURE_FRAME_STRIDE for frames in speed_adjusted_lengths(batch.content_lengths, speed)]
        mel_lengths = padded_lengths(lengths, batch.semantic_ids.device)
        return self.content_features(batch, timbre_embedding, conditioning, speed, mel_lengths), lengths

    def synthesize_mel(
        self,
        features: torch.Tensor,
        references: list[VoiceReference],
        *,
        lengths: list[int],
        flow_steps: int,
        guidance_rate: float,
        generators: list[torch.Generator | None],
        block_cache_config: BlockCacheConfig,
        previous: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Normalized mel [batch, 100, frames] of features, sorted longest first. previous holds the features and the mel of the ROLLING_TAIL_FRAMES before them."""
        if self.sampler is None:
            conditions = (
                [self.condition(references[0])] if shared_voice(references) else map(self.condition, references)
            )
            reference_features, reference_mel = (torch.cat(parts) for parts in list(zip(*conditions, strict=True))[2:])
            return synthesize_mel(
                self.cfm,
                reference_features,
                features,
                reference_mel,
                flow_steps=flow_steps,
                guidance_rate=guidance_rate,
                target_lengths=lengths,
                generators=generators,
                block_cache_config=block_cache_config,
                previous=previous,
            )
        else:
            schedule = self.sampler.schedule(flow_steps, guidance_rate)
        # note (XXXXRT666): guidance asked of V5turbo doubles its rows, which then take two rounds.
        count = self.sampler.max_rows // schedule.branches
        mel = torch.zeros(len(lengths), MEL_CHANNELS, lengths[0], device=features.device)
        for start in range(0, len(lengths), count):
            rows = slice(start, start + count)
            mel[rows, :, : lengths[start]] = self.sampler.synthesize(
                schedule,
                [self.voice(reference, schedule) for reference in references[rows]],
                features[rows, :, : lengths[start]],
                lengths=lengths[rows],
                generators=generators[rows],
                previous=previous,
            )
        return mel

    def waveforms(self, mel: torch.Tensor, lengths: list[int]) -> torch.Tensor:
        """Audio [batch, samples] of normalized mels [batch, 100, frames]."""
        return self.vocoder(denormalize_mel(mel), None, padded_lengths(lengths, mel.device))[:, 0].float()

    @torch.inference_mode()
    def decode(
        self,
        semantic_ids: list[torch.Tensor],
        phone_ids: list[torch.Tensor],
        references: list[VoiceReference],
        *,
        speed: float,
        flow_steps: int,
        guidance_rate: float,
        generators: list[torch.Generator | None],
        block_cache_config: BlockCacheConfig,
        head: SentenceHead | None = None,
    ) -> list[torch.Tensor]:
        """Decode each sentence with its voice and return 48 kHz float32 waveforms in input order. With the head of the only sentence, just the audio after it."""
        assert len(semantic_ids) == len(phone_ids) == len(generators) == len(references)
        # note (XXXXRT666): sorting once keeps the active sentences contiguous as shorter rows finish their last flow chunk
        order = sorted(
            range(len(semantic_ids)),
            key=lambda i: semantic_ids[i].numel(),
            reverse=True,
        )
        voices = [references[i] for i in order]
        features, lengths = self.target_features(
            [semantic_ids[i] for i in order], [phone_ids[i] for i in order], voices, speed=speed
        )
        synthesize = partial(
            self.synthesize_mel,
            references=voices,
            flow_steps=flow_steps,
            guidance_rate=guidance_rate,
            generators=[generators[i] for i in order],
            block_cache_config=block_cache_config,
        )
        if head is None:
            waveforms = self.waveforms(synthesize(features, lengths=lengths), lengths)
            return [
                waveforms[row, : lengths[row] * self.samples_per_frame]
                for row in sorted(range(len(order)), key=order.__getitem__)
            ]
        else:
            start = head.frames.shape[-1]
        tail = slice(start - ROLLING_TAIL_FRAMES, start)
        rest = synthesize(
            features[..., start:],
            lengths=[lengths[0] - start],
            previous=(features[..., tail], head.frames[..., tail]),
        )
        unplayed = head.continued(rest, GENERATOR_REACH_FRAMES)
        played = GENERATOR_REACH_FRAMES * self.samples_per_frame
        return [self.waveforms(unplayed, [unplayed.shape[-1]])[0, played:]]

    @torch.inference_mode()
    def decode_head(
        self,
        semantic_ids: torch.Tensor,
        phone_ids: torch.Tensor,
        reference: VoiceReference,
        *,
        flow_steps: int,
        guidance_rate: float,
        generator: torch.Generator | None,
        block_cache_config: BlockCacheConfig,
    ) -> tuple[torch.Tensor, SentenceHead]:
        """The audio that the first tokens of a sentence settle, at speed 1, and what decode needs to go on from it."""
        codes, phones, settled = head_content(semantic_ids, phone_ids, reference)
        stride = SEMANTIC_FRAME_STRIDE * V5_FEATURE_FRAME_STRIDE
        features, _ = self.target_features([codes], [phones], [reference], speed=1.0)
        # note (XXXXRT666): the flow also looks ahead, so it gets the unsettled frames too.
        features = features[..., settled.start * stride :]
        mel = self.synthesize_mel(
            features,
            [reference],
            lengths=[features.shape[-1]],
            flow_steps=flow_steps,
            guidance_rate=guidance_rate,
            generators=[generator],
            block_cache_config=block_cache_config,
        )
        frames = mel[..., : (settled.stop - settled.start) * stride]
        head = SentenceHead(frames=frames, played=frames.shape[-1] - GENERATOR_REACH_FRAMES)
        return self.waveforms(frames, [frames.shape[-1]])[0, : head.played * self.samples_per_frame], head


class ContentFeatureGraph:
    """Capture the V5 content encoder, bridge and WaveNet without changing padded outputs."""

    @torch.no_grad()
    def __init__(
        self,
        model: SoVITSV5Synthesizer,
        row_count: int,
        content_frame_capacity: int,
        phone_capacity: int,
        stream: torch.cuda.Stream,
        pool: torch.cuda._POOL_HANDLE,
    ) -> None:
        weight = model.enc_p.ssl_proj.weight
        mel_frame_capacity = content_frame_capacity * V5_FEATURE_FRAME_STRIDE
        with torch.cuda.stream(stream):
            self.semantic_ids = weight.new_zeros(
                (1, row_count, content_frame_capacity // SEMANTIC_FRAME_STRIDE),
                dtype=torch.long,
            )
            self.phone_ids = weight.new_zeros((row_count, phone_capacity), dtype=torch.long)
            self.timbre_embedding = weight.new_zeros(row_count, model.config.gin_channels, 1)
            self.conditioning = weight.new_zeros(row_count, model.wns1.enc.cond_layer.out_channels, 1)
            # note (XXXXRT666): unused rows need one valid key to keep softmax finite.
            self.lengths = weight.new_ones((2, row_count), dtype=torch.int32)

            def encode() -> torch.Tensor:
                content_lengths = self.lengths[0]
                content_mask = frame_mask(content_lengths, content_frame_capacity)
                phone_mask = frame_mask(self.lengths[1], phone_capacity)
                hidden_states = model.bridge(
                    model.enc_p.encode_masked(
                        model.semantic_content(self.semantic_ids),
                        self.phone_ids,
                        self.timbre_embedding,
                        content_mask,
                        phone_mask,
                    )
                )
                hidden_states = torch.repeat_interleave(hidden_states, V5_FEATURE_FRAME_STRIDE, dim=-1)
                mel_mask = frame_mask(
                    content_lengths * V5_FEATURE_FRAME_STRIDE,
                    mel_frame_capacity,
                )
                return model.wns1(hidden_states, self.conditioning, mel_mask)

            encode()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream, pool=pool, capture_error_mode="thread_local"):
                self.features = encode()

    def replay(
        self,
        batch: ContentBatch,
        timbre_embedding: torch.Tensor,
        conditioning: torch.Tensor,
    ) -> torch.Tensor:
        row_count = batch.phone_ids.shape[0]
        semantic_count = batch.semantic_ids.shape[-1]
        phone_count = batch.phone_ids.shape[-1]
        mel_frame_count = semantic_count * SEMANTIC_FRAME_STRIDE * V5_FEATURE_FRAME_STRIDE
        self.semantic_ids[:, :row_count, :semantic_count].copy_(batch.semantic_ids)
        self.phone_ids[:row_count, :phone_count].copy_(batch.phone_ids)
        self.timbre_embedding[:row_count].copy_(timbre_embedding)
        self.conditioning[:row_count].copy_(conditioning)
        self.lengths[:, :row_count].copy_(
            torch.tensor(
                [batch.content_lengths, batch.phone_lengths],
                dtype=torch.int32,
                device="cpu",
            ),
            non_blocking=True,
        )
        self.graph.replay()
        return self.features[:row_count, :, :mel_frame_count].clone()
