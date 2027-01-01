# SPDX-License-Identifier: Apache-2.0
"""SoVITS inference: HuBERT features to semantic ids, and semantic ids plus phones to 32 kHz audio."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.nn.utils.rnn import pad_sequence

from mini_gpt_sovits import nn
from mini_gpt_sovits.cuda_kernels.launcher import supports_cuda_kernels
from mini_gpt_sovits.frontend.symbols import SYMBOLS
from mini_gpt_sovits.sovits.config import (
    HEAD_CONTEXT_TOKENS,
    HEAD_UNSETTLED_TOKENS,
    SEMANTIC_FRAME_STRIDE,
    SoVITSConfig,
)
from mini_gpt_sovits.sovits.decoder import (
    Generator,
    ResidualCouplingBlock,
    frame_mask,
    padded_lengths,
)
from mini_gpt_sovits.sovits.prior import PriorChain, PriorChainGraph
from mini_gpt_sovits.sovits.style_encoder import MelStyleEncoder
from mini_gpt_sovits.sovits.text_encoder import (
    HUBERT_CHANNELS,
    MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS,
    TextEncoder,
    speed_adjusted_lengths,
)
from mini_gpt_sovits.utils.channels_last_conv import is_channels_last_conv_device
from mini_gpt_sovits.utils.lru_cache import TensorLruCache


CODEBOOK_SIZE = 1024
SPEAKER_EMBEDDING_CHANNELS = 20480
# note (XXXXRT666): the style encoder sees only the first 704 of 1025 bins (below 11 kHz at 32 kHz)
STYLE_FREQUENCY_BINS = 704
# note (XXXXRT666): a v2ProPlus voice stores about 28 KiB of projected conditioning.
TIMBRE_CACHE_BYTES = 1024 * 1024
# note (XXXXRT666): Finer buckets avoid running the 640x upsampler over long padded tails.
WAVEFORM_FRAME_CAPACITIES = (128, 192, 256, 320, 384, 448, 544)
PRIOR_FRAME_CAPACITIES = (192, 320, 448, 544)
PRIOR_ROW_CAPACITIES = (1, 4, 8, 16)
# note (XXXXRT666): a sample depends on this many 50 Hz latent frames to each side, by the kernel sizes and dilations of the generator.
GENERATOR_REACH_FRAMES = 11


@dataclass(kw_only=True)
class VoiceReference:
    """One request's reference, shared by its sentences as they move between batches."""

    spectrogram: torch.Tensor
    key: str | None
    speaker_embedding: torch.Tensor | None = None
    prompt_semantic_ids: torch.Tensor | None = None
    prompt_phone_ids: torch.Tensor | None = None
    mel: torch.Tensor | None = None


@dataclass(kw_only=True)
class SentenceHead:
    """The start of a sentence decoded before its last tokens existed: the frames (v2 latent or V5 mel, [1, channels, frames]) that the rest goes on from, of which the listener has the first played ones as audio."""

    frames: torch.Tensor
    played: int

    def continued(self, frames: torch.Tensor, reach: int) -> torch.Tensor:
        """What the waveform generator needs for the unplayed audio, with reach played frames in front: this head's frames, then the given ones."""
        return torch.cat((self.frames[..., self.played - reach :], frames), dim=-1)


def head_content(
    semantic_ids: torch.Tensor, phone_ids: torch.Tensor, reference: VoiceReference
) -> tuple[torch.Tensor, torch.Tensor, slice]:
    """The ids of a sentence's head behind the end of its reference, and which tokens of the result are settled ones of the head."""
    prompt, prompt_phones = reference.prompt_semantic_ids, reference.prompt_phone_ids
    assert prompt is not None and prompt_phones is not None
    context = min(prompt.numel(), HEAD_CONTEXT_TOKENS)
    context_phones = prompt_phones.numel() * context // max(prompt.numel(), 1)
    codes = torch.cat((prompt[prompt.numel() - context :], semantic_ids))
    # note (XXXXRT666): speech has fewer phones than semantic tokens, and a long sentence's other phones would not fit the graphs.
    phones = torch.cat((prompt_phones[prompt_phones.numel() - context_phones :], phone_ids[: semantic_ids.numel()]))
    return codes, phones, slice(context, codes.numel() - HEAD_UNSETTLED_TOKENS)


def shared_voice(references: list[VoiceReference]) -> bool:
    first = references[0]
    return all(ref is first or (first.key is not None and ref.key == first.key) for ref in references)


@dataclass(kw_only=True)
class ContentBatch:
    """Padded ids and unpadded lengths in 50 Hz frames and phones."""

    semantic_ids: torch.Tensor
    phone_ids: torch.Tensor
    content_lengths: list[int]
    phone_lengths: list[int]


def batch_content(semantic_ids: list[torch.Tensor], phone_ids: list[torch.Tensor]) -> ContentBatch:
    assert len(semantic_ids) == len(phone_ids) > 0
    if len(semantic_ids) == 1:
        codes = semantic_ids[0].unsqueeze(0)
        phones = phone_ids[0].unsqueeze(0)
    else:
        codes = pad_sequence(semantic_ids, batch_first=True)
        phones = pad_sequence(phone_ids, batch_first=True)
    return ContentBatch(
        semantic_ids=codes.unsqueeze(0),
        phone_ids=phones,
        content_lengths=[row.numel() * SEMANTIC_FRAME_STRIDE for row in semantic_ids],
        phone_lengths=[row.numel() for row in phone_ids],
    )


def sample_noise(
    channels: int,
    frame_lengths: list[int],
    generators: list[torch.Generator | None],
    device: torch.device,
) -> torch.Tensor:
    """Draw only real frames so each sentence consumes the same random numbers as a standalone decode."""
    rows = [
        torch.randn(channels, frames, generator=generator, device=device, dtype=torch.float32)
        for frames, generator in zip(frame_lengths, generators, strict=True)
    ]
    if len(rows) == 1:
        return rows[0].unsqueeze(0)
    else:
        max_frames = max(frame_lengths)
        return torch.stack([F.pad(row, (0, max_frames - row.shape[-1])) for row in rows])


class SemanticQuantizer(nn.Module):
    """One-codebook vector quantizer between projected HuBERT features and semantic ids."""

    def __init__(self) -> None:
        super().__init__()
        codebook = nn.Module()
        codebook.register_buffer("embed", torch.zeros(CODEBOOK_SIZE, HUBERT_CHANNELS))
        # note (XXXXRT666): nested containers reproduce the checkpoint key vq.layers.0._codebook.embed
        self.vq = nn.ModuleDict({"layers": nn.ModuleList([nn.ModuleDict({"_codebook": codebook})])})

    @property
    def codebook(self) -> torch.Tensor:
        """Codewords [codebook size, 768]."""
        return self.get_buffer("vq.layers.0._codebook.embed")

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """Projected features [batch, 768, frames] to ids [batch, 1, frames] of the nearest codeword."""
        batch, channels, frames = features.shape
        vectors = features.transpose(1, 2).reshape(-1, channels)
        return torch.cdist(vectors, self.codebook).argmin(dim=-1).view(batch, 1, frames)

    def decode(self, semantic_ids: torch.Tensor) -> torch.Tensor:
        """Ids [1, batch, frames] to codewords [batch, 768, frames]."""
        return F.embedding(semantic_ids[0], self.codebook).transpose(1, 2)


class SemanticCodec(nn.Module):
    """HuBERT features to semantic ids and semantic ids back to codewords, the layers every SoVITS version shares; attribute names follow the checkpoint keys."""

    def __init__(self) -> None:
        super().__init__()
        self.ssl_proj = nn.Conv1d(
            HUBERT_CHANNELS,
            HUBERT_CHANNELS,
            SEMANTIC_FRAME_STRIDE,
            stride=SEMANTIC_FRAME_STRIDE,
        )
        self.quantizer = SemanticQuantizer()

    @torch.no_grad()
    def extract_latent(self, hubert_features: torch.Tensor) -> torch.Tensor:
        """HuBERT features [batch, 768, frames] to semantic ids [batch, 1, frames // 2]."""
        return self.quantizer.encode(self.ssl_proj(hubert_features.float()))

    def semantic_content(self, semantic_ids: torch.Tensor) -> torch.Tensor:
        """Semantic ids [1, batch, frames] to codewords [batch, 768, 2 * frames] at the HuBERT frame rate."""
        return torch.repeat_interleave(self.quantizer.decode(semantic_ids), SEMANTIC_FRAME_STRIDE, dim=-1)


class SoVITSSynthesizer(SemanticCodec):
    """SoVITS v2, v2Pro and v2ProPlus at inference; attribute names follow the checkpoint keys."""

    def __init__(self, config: SoVITSConfig) -> None:
        super().__init__()
        self.config = config
        self.prior_graphs: list[PriorGraph | PriorChainGraph] = []
        self.version = config.version
        self.sample_rate = config.sampling_rate
        self.samples_per_frame = math.prod(config.upsample_rates)
        self.reference_cache = TensorLruCache[tuple[torch.Tensor, torch.Tensor, torch.Tensor]](
            max_bytes=TIMBRE_CACHE_BYTES
        )
        self.enc_p = TextEncoder(
            out_channels=config.inter_channels,
            hidden_channels=config.hidden_channels,
            filter_channels=config.filter_channels,
            head_count=config.n_heads,
            layer_count=config.n_layers,
            kernel_size=config.kernel_size,
            vocabulary_size=len(SYMBOLS),
        )
        self.dec = Generator(
            initial_channels=config.inter_channels,
            resblock_kernel_sizes=config.resblock_kernel_sizes,
            resblock_dilation_sizes=config.resblock_dilation_sizes,
            upsample_rates=config.upsample_rates,
            upsample_initial_channel=config.upsample_initial_channel,
            upsample_kernel_sizes=config.upsample_kernel_sizes,
            timbre_channels=config.gin_channels,
            has_output_bias=False,
        )
        self.flow = ResidualCouplingBlock(
            channels=config.inter_channels,
            hidden_channels=config.hidden_channels,
            timbre_channels=config.gin_channels,
        )
        self.ref_enc = MelStyleEncoder(in_channels=STYLE_FREQUENCY_BINS, style_vector_channels=config.gin_channels)
        if config.uses_speaker_embedding:
            self.sv_emb = nn.Linear(SPEAKER_EMBEDDING_CHANNELS, config.gin_channels)
            self.ge_to512 = nn.Linear(config.gin_channels, MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS)
            self.prelu = nn.PReLU(num_parameters=config.gin_channels)
        else:
            pass

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        config: SoVITSConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_batch_size: int,
        cuda_graphs: bool = True,
    ) -> SoVITSSynthesizer:
        """Load the sovits/ weights export_sovits_checkpoint wrote into a checkpoint directory; dtype is the waveform generator's."""
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(
            load_file(directory / "sovits" / "model.safetensors", device=str(device)),
            assign=True,
        )
        # note (XXXXRT666): only the generator leaves float32; fp16 in the cheap 50 Hz prior encoder alone cuts waveform SNR from about 50 dB to 34 dB (H200)
        model.dec.to(dtype=dtype)
        if cuda_graphs and is_channels_last_conv_device(device):
            model.dec.use_channels_last()
            if dtype == torch.float16:
                model.dec.capture_waveforms(
                    WAVEFORM_FRAME_CAPACITIES,
                    max_batch_size=max_batch_size if config.uses_speaker_embedding else 1,
                )
                if config.uses_speaker_embedding:
                    model.capture_priors(device)
                else:
                    pass
            else:
                pass
        else:
            pass
        return model.eval().requires_grad_(False)

    def capture_priors(self, device: torch.device) -> None:
        """Graphs of the V2 Pro prior and inverse flow in ascending capacity."""
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        pool = torch.cuda.graph_pool_handle()
        most_phones = prior_phone_capacity(PRIOR_FRAME_CAPACITIES[-1])
        chain = (
            PriorChain(self, frames=PRIOR_FRAME_CAPACITIES[-1], phones=most_phones)
            if supports_cuda_kernels(device)
            else None
        )
        # note (XXXXRT666): the largest graph comes first so that the others reuse its blocks in the shared pool.
        for rows in reversed(PRIOR_ROW_CAPACITIES):
            for frames in reversed(PRIOR_FRAME_CAPACITIES):
                self.prior_graphs.append(
                    PriorGraph(self, rows, frames, stream, pool)
                    if chain is None
                    else PriorChainGraph(chain, rows, frames, prior_phone_capacity(frames), stream, pool)
                )
        self.prior_graphs.reverse()

    def condition(self, reference: VoiceReference) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Style and content conditioning, independent of target phones and speed."""
        cached = self.reference_cache.get(reference.key)
        if cached is not None:
            assert isinstance(cached, tuple)
            return cached
        else:
            speaker_embedding = reference.speaker_embedding
        timbre_embedding = self.ref_enc(reference.spectrogram[:, :STYLE_FREQUENCY_BINS])
        if self.config.uses_speaker_embedding:
            assert speaker_embedding is not None, f"{self.version} needs a speaker embedding"
            timbre_embedding = self.prelu(timbre_embedding + self.sv_emb(speaker_embedding).unsqueeze(-1))
            content_timbre = self.ge_to512(timbre_embedding.transpose(2, 1)).transpose(2, 1)
        else:
            assert speaker_embedding is None, "v2 takes no speaker embedding"
            content_timbre = timbre_embedding
        assert self.dec.cond is not None
        style_bias = self.dec.cond(timbre_embedding.to(self.dec.conv_pre.weight.dtype))
        condition = content_timbre, self.flow.condition(timbre_embedding), style_bias
        self.reference_cache.put(reference.key, condition)
        return condition

    def latents(
        self,
        semantic_ids: list[torch.Tensor],
        phone_ids: list[torch.Tensor],
        references: list[VoiceReference],
        *,
        speed: float,
        noise_scale: float,
        generators: list[torch.Generator | None],
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """The generator's input [batch, channels, frames], its style bias and the unpadded frame counts, broadcasting conditioning for a shared voice."""
        batch = batch_content(semantic_ids, phone_ids)
        assert len(references) == len(semantic_ids)
        if shared_voice(references):
            content_timbre, flow_bias, style_bias = self.condition(references[0])
        else:
            contents, flows, styles = zip(*(self.condition(ref) for ref in references))
            content_timbre = torch.cat(contents)
            flow_bias = torch.cat(flows)
            style_bias = torch.cat(styles)
        frame_counts = speed_adjusted_lengths(batch.content_lengths, speed)
        device = batch.semantic_ids.device
        frame_lengths = padded_lengths(frame_counts, device)
        noise = sample_noise(self.config.inter_channels, frame_counts, generators, device)
        for graph in self.prior_graphs:
            rows, frames, phones = graph.capacity
            if (
                speed == 1
                and len(frame_counts) <= rows
                and noise.shape[-1] <= frames
                and batch.phone_ids.shape[-1] <= phones
            ):
                latent = graph.replay(batch, content_timbre, flow_bias, noise, noise_scale)
                break
            else:
                pass
        else:
            mean, log_scale = self.enc_p(
                self.semantic_content(batch.semantic_ids),
                batch.phone_ids,
                content_timbre,
                speed,
                content_lengths=batch.content_lengths,
                phone_lengths=batch.phone_lengths,
            )
            latent = self.flow(
                mean + noise * torch.exp(log_scale) * noise_scale,
                flow_bias,
                frame_mask(frame_lengths, mean.shape[-1]),
            )
        return latent, style_bias, frame_counts

    def waveforms(self, latent: torch.Tensor, style_bias: torch.Tensor, frame_counts: list[int]) -> list[torch.Tensor]:
        waveform = self.dec(
            latent.to(self.dec.conv_pre.weight.dtype),
            style_bias,
            padded_lengths(frame_counts, latent.device),
        )
        return [
            waveform[index, 0, : frames * self.samples_per_frame].float() for index, frames in enumerate(frame_counts)
        ]

    @torch.no_grad()
    def decode(
        self,
        semantic_ids: list[torch.Tensor],
        phone_ids: list[torch.Tensor],
        references: list[VoiceReference],
        *,
        speed: float,
        noise_scale: float,
        generators: list[torch.Generator | None],
        head: SentenceHead | None = None,
    ) -> list[torch.Tensor]:
        """Decode one waveform per sentence. With the head of the only sentence, just the audio after it."""
        latent, style_bias, frame_counts = self.latents(
            semantic_ids, phone_ids, references, speed=speed, noise_scale=noise_scale, generators=generators
        )
        if head is None:
            return self.waveforms(latent, style_bias, frame_counts)
        else:
            unplayed = head.continued(latent[..., head.frames.shape[-1] :], GENERATOR_REACH_FRAMES)
        (waveform,) = self.waveforms(unplayed, style_bias, [unplayed.shape[-1]])
        return [waveform[GENERATOR_REACH_FRAMES * self.samples_per_frame :]]

    @torch.no_grad()
    def decode_head(
        self,
        semantic_ids: torch.Tensor,
        phone_ids: torch.Tensor,
        reference: VoiceReference,
        *,
        noise_scale: float,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, SentenceHead]:
        """The audio that the first tokens of a sentence settle, at speed 1, and what decode needs to go on from it."""
        codes, phones, settled = head_content(semantic_ids, phone_ids, reference)
        latent, style_bias, _ = self.latents(
            [codes], [phones], [reference], speed=1.0, noise_scale=noise_scale, generators=[generator]
        )
        frames = latent[..., settled.start * SEMANTIC_FRAME_STRIDE : settled.stop * SEMANTIC_FRAME_STRIDE]
        (waveform,) = self.waveforms(frames, style_bias, [frames.shape[-1]])
        head = SentenceHead(frames=frames, played=frames.shape[-1] - GENERATOR_REACH_FRAMES)
        return waveform[: head.played * self.samples_per_frame], head


def prior_phone_capacity(frames: int) -> int:
    return 64 if frames <= 192 else 128


class PriorGraph:
    """Capture the V2 Pro prior and inverse flow without consuming padded random draws."""

    @torch.no_grad()
    def __init__(
        self,
        model: SoVITSSynthesizer,
        rows: int,
        frames: int,
        stream: torch.cuda.Stream,
        pool: torch.cuda._POOL_HANDLE,
    ) -> None:
        self.capacity = rows, frames, prior_phone_capacity(frames)
        weight = model.enc_p.ssl_proj.weight
        with torch.cuda.stream(stream):
            self.codes = weight.new_zeros((1, rows, frames // SEMANTIC_FRAME_STRIDE), dtype=torch.long)
            self.phones = weight.new_zeros((rows, self.capacity[2]), dtype=torch.long)
            self.timbre = weight.new_zeros(rows, MULTI_REFERENCE_TIMBRE_HIDDEN_CHANNELS, 1)
            self.flow_bias = model.flow.condition(weight.new_zeros(rows, model.config.gin_channels, 1))
            self.noise = weight.new_zeros(rows, model.config.inter_channels, frames)
            self.noise_scale = weight.new_zeros(())
            # note (XXXXRT666): unused rows need one valid key to keep softmax finite.
            self.lengths = weight.new_ones((2, rows), dtype=torch.int32)

            def decode() -> torch.Tensor:
                content_mask = frame_mask(self.lengths[0], frames)
                hidden = model.enc_p.encode_masked(
                    model.semantic_content(self.codes),
                    self.phones,
                    self.timbre,
                    content_mask,
                    frame_mask(self.lengths[1], self.phones.shape[-1]),
                )
                assert model.enc_p.proj is not None
                mean, log_scale = model.enc_p.proj(hidden).chunk(2, dim=1)
                return model.flow(
                    mean + self.noise * torch.exp(log_scale) * self.noise_scale,
                    self.flow_bias,
                    content_mask,
                )

            decode()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream, pool=pool, capture_error_mode="thread_local"):
                self.latent = decode()

    def replay(
        self,
        batch: ContentBatch,
        timbre: torch.Tensor,
        flow_bias: torch.Tensor,
        noise: torch.Tensor,
        noise_scale: float,
    ) -> torch.Tensor:
        rows, _, frames = noise.shape
        self.codes[:, :rows, : batch.semantic_ids.shape[-1]].copy_(batch.semantic_ids)
        self.phones[:rows, : batch.phone_ids.shape[-1]].copy_(batch.phone_ids)
        self.timbre[:rows].copy_(timbre)
        self.flow_bias[:rows].copy_(flow_bias)
        self.noise[:rows, :, :frames].copy_(noise)
        self.noise_scale.fill_(noise_scale)
        self.lengths[:, :rows].copy_(
            torch.tensor(
                [batch.content_lengths, batch.phone_lengths],
                dtype=torch.int32,
                device="cpu",
            ),
            non_blocking=True,
        )
        self.graph.replay()
        return self.latent[:rows, :, :frames].clone()
