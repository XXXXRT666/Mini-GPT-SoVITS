# SPDX-License-Identifier: Apache-2.0
"""Reference audio to prompt semantic ids, SoVITS reference spectrogram, speaker embedding and V5 mel prompt."""

from __future__ import annotations

import functools
import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import torch
import torchaudio
from safetensors import safe_open
from transformers import HubertModel

from mini_gpt_sovits.attention import CUDNN_ATTENTION_OFF
from mini_gpt_sovits.config import MAX_FRONTEND_REQUESTS
from mini_gpt_sovits.encoders.speaker_verification import (
    SPEAKER_SAMPLE_RATE,
    ERes2NetV2,
)
from mini_gpt_sovits.sovits.config import SEMANTIC_FRAME_STRIDE, SoVITSConfig
from mini_gpt_sovits.sovits.spectrogram import spectrogram
from mini_gpt_sovits.sovits.synthesizer import SemanticCodec
from mini_gpt_sovits.sovits_v5.mel import (
    MEL_SAMPLE_RATE,
    log_mel_spectrogram,
    normalize_mel,
)
from mini_gpt_sovits.sovits_v5.synthesizer import SoVITSV5Config
from mini_gpt_sovits.utils.audio import load_audio


HUBERT_SAMPLE_RATE = 16000
MIN_REFERENCE_SECONDS = 3.0
MAX_REFERENCE_SECONDS = 10.0
# note (XXXXRT666): a long silent tail can make the semantic model stop before speech. Keep 10 ms at HuBERT's input rate.
HUBERT_TRAILING_SILENCE_SAMPLES = HUBERT_SAMPLE_RATE * 10 // 1000
# Single clips and full batches share the same buckets, up to 10 seconds at 50 frames/s.
HUBERT_GRAPH_FRAMES = (256, 352, 512)
# note (XXXXRT666): a sinc kernel holds about (source / gcd) * (target / gcd) weights; 11025 Hz, the costliest standard rate, needs 564480
MAX_SINC_KERNEL_WEIGHTS = 1 << 20
# note (XXXXRT666): the HuBERT input gets the sharper kaiser_best low-pass (64 zero crossings, this rolloff); torchaudio's default Kaiser beta is already its beta
HUBERT_LOWPASS_FILTER_WIDTH = 64
HUBERT_ROLLOFF = 0.9475937167399596
# note (XXXXRT666): each cache holds one module per reference rate in use, plus the SoVITS rate to 16 kHz
MAX_CACHED_RESAMPLERS = 8


@functools.lru_cache(maxsize=MAX_CACHED_RESAMPLERS)
def windowed_sinc_resampler(source_rate: int, target_rate: int, device: torch.device) -> torchaudio.transforms.Resample:
    """Default torchaudio Resample module; its kernel is built in float64 and stored as float32."""
    return torchaudio.transforms.Resample(source_rate, target_rate).to(device)


@functools.lru_cache(maxsize=MAX_CACHED_RESAMPLERS)
def hubert_resampler(source_rate: int, device: torch.device) -> torchaudio.transforms.Resample:
    """Kaiser-windowed sinc Resample module from source_rate to the 16 kHz HuBERT rate."""
    return torchaudio.transforms.Resample(
        source_rate,
        HUBERT_SAMPLE_RATE,
        resampling_method="sinc_interp_kaiser",
        lowpass_filter_width=HUBERT_LOWPASS_FILTER_WIDTH,
        rolloff=HUBERT_ROLLOFF,
    ).to(device)


@dataclass(kw_only=True)
class HubertGraph:
    inputs: torch.Tensor
    valid: torch.Tensor
    codes: torch.Tensor
    graph: torch.cuda.CUDAGraph


@dataclass(kw_only=True)
class ReferenceFeatures:
    """Semantic ids [frames] int64, spectrogram [1, bins, frames], speaker embedding [1, 20480] and normalized mel [1, 100, frames] float32.

    speaker_embedding is set for v2Pro and v2ProPlus, reference_mel for V5; otherwise each is None.
    """

    prompt_semantic_ids: torch.Tensor
    reference_spectrogram: torch.Tensor
    speaker_embedding: torch.Tensor | None
    reference_mel: torch.Tensor | None
    cache_id: str | None = None


class ReferenceEncoder:
    """Encodes one reference clip into everything the text-to-semantic model and SoVITS read from it."""

    def __init__(
        self,
        *,
        hubert: HubertModel,
        semantic_codec: SemanticCodec,
        sovits_config: SoVITSConfig | SoVITSV5Config,
        speaker_encoder: ERes2NetV2 | None,
        device: torch.device,
    ) -> None:
        if isinstance(sovits_config, SoVITSV5Config):
            assert sovits_config.sampling_rate == MEL_SAMPLE_RATE, sovits_config
        else:
            pass
        self.hubert = hubert
        self.hubert_graphs: dict[tuple[int, int], HubertGraph] = {}
        self.semantic_codec = semantic_codec
        self.sovits_config = sovits_config
        self.speaker_encoder = speaker_encoder
        self.device = device

    @classmethod
    def from_directory(
        cls,
        checkpoint_directory: Path,
        *,
        sovits_config: SoVITSConfig | SoVITSV5Config,
        device: torch.device,
        dtype: torch.dtype,
    ) -> ReferenceEncoder:
        """HuBERT, the SoVITS semantic codec and, for v2Pro and v2ProPlus, speaker verification; dtype is HuBERT's and speaker verification's."""
        hubert = HubertModel.from_pretrained(checkpoint_directory / "hubert", dtype=dtype)
        with torch.device("meta"):
            semantic_codec = SemanticCodec()
        # note (XXXXRT666): only the codec's tensors are read, the decoder's belong to the vocoder stage; V5 stores them in float16, and the codec runs in float32
        with safe_open(
            checkpoint_directory / "sovits" / "model.safetensors",
            framework="pt",
            device=str(device),
        ) as sovits_weights:
            semantic_codec.load_state_dict(
                {name: sovits_weights.get_tensor(name).float() for name in semantic_codec.state_dict()},
                assign=True,
            )
        if isinstance(sovits_config, SoVITSConfig) and sovits_config.uses_speaker_embedding:
            speaker_encoder = ERes2NetV2.from_directory(
                checkpoint_directory / "speaker_verification",
                device=device,
                dtype=dtype,
            )
        else:
            speaker_encoder = None
        return cls(
            hubert=hubert.to(device).eval(),  # type: ignore[arg-type]  # transformers' wrapped .to
            semantic_codec=semantic_codec.eval().requires_grad_(False),
            sovits_config=sovits_config,
            speaker_encoder=speaker_encoder,
            device=device,
        )

    @torch.no_grad()
    @CUDNN_ATTENTION_OFF
    def capture_graphs(self, stream: torch.cuda.Stream, pool: torch.cuda._POOL_HANDLE) -> None:
        """Capture the reference models on the serial frontend stream."""
        if self.speaker_encoder is not None:
            self.speaker_encoder.capture_graphs(stream, pool)
        self.hubert_graphs.clear()
        with torch.cuda.stream(stream):
            # All shapes share the same input storage. Capture the largest workspace first.
            shapes = [(rows, frames) for rows in (1, MAX_FRONTEND_REQUESTS) for frames in HUBERT_GRAPH_FRAMES]
            buffer = torch.zeros(
                (MAX_FRONTEND_REQUESTS * HUBERT_GRAPH_FRAMES[-1], self.hubert.config.hidden_size),
                device=self.device,
                dtype=self.hubert.dtype,
            )
            for rows, frames in reversed(shapes):
                inputs = buffer[: rows * frames].view(rows, frames, -1)
                valid = torch.ones((rows, 1, 1, frames), dtype=torch.bool, device=self.device)
                self.hubert_codes(inputs, valid)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream, pool=pool, capture_error_mode="thread_local"):
                    codes = self.hubert_codes(inputs, valid)
                self.hubert_graphs[rows, frames] = HubertGraph(inputs=inputs, valid=valid, codes=codes, graph=graph)

    def hubert_codes(self, inputs: torch.Tensor, valid: torch.Tensor | None) -> torch.Tensor:
        encoder = self.hubert.encoder
        if valid is None:
            hidden = encoder(inputs).last_hidden_state
        else:
            # Pass the broadcast key mask directly. Building it from a 2D mask in Transformers synchronizes the GPU.
            hidden = encoder.layer_norm(inputs + encoder.pos_conv_embed(inputs))
            for layer in encoder.layers:
                hidden = layer(hidden, attention_mask=valid)
        return self.semantic_codec.extract_latent(hidden.transpose(1, 2))[:, 0]

    def prompt_codes(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        longest = max(x.shape[1] for x in inputs)
        frames = next(n for n in HUBERT_GRAPH_FRAMES if n >= longest)
        captured = self.hubert_graphs.get((len(inputs), frames))
        if captured is None:
            return [self.hubert_codes(x, None)[0] for x in inputs]
        # Zero before the positional convolution, then exclude padding from every attention layer.
        captured.inputs.zero_()
        captured.valid.zero_()
        for i, x in enumerate(inputs):
            captured.inputs[i : i + 1, : x.shape[1]].copy_(x)
            captured.valid[i, :, :, : x.shape[1]].fill_(True)
        captured.graph.replay()
        return [captured.codes[i, : x.shape[1] // SEMANTIC_FRAME_STRIDE].clone() for i, x in enumerate(inputs)]

    def encode(self, waveform: torch.Tensor, sample_rate: int) -> ReferenceFeatures:
        """Encode float32 audio shaped [samples] or [channels, samples] at its own sample rate."""
        return self.encode_batch([(waveform, sample_rate)])[0]

    @CUDNN_ATTENTION_OFF
    @torch.no_grad()
    def encode_batch(self, clips: list[tuple[torch.Tensor, int]]) -> list[ReferenceFeatures]:
        audio = [self.prepare_audio(waveform, rate) for waveform, rate in clips]
        codes = self.prompt_codes([inputs for _, inputs in audio])
        return [self.reference_features(wav, ids) for (wav, _), ids in zip(audio, codes, strict=True)]

    def prepare_audio(self, waveform: torch.Tensor, sample_rate: int) -> tuple[torch.Tensor, torch.Tensor]:
        reference_sample_rate = self.sovits_config.sampling_rate
        rate_divisor = math.gcd(sample_rate, reference_sample_rate)
        sinc_kernel_weights = (sample_rate // rate_divisor) * (reference_sample_rate // rate_divisor)
        if sample_rate <= 0 or sinc_kernel_weights > MAX_SINC_KERNEL_WEIGHTS:
            raise ValueError(
                f"Unsupported reference sample rate {sample_rate} Hz; use a standard rate such as 16000, 44100 or 48000 Hz"
            )
        elif waveform.ndim not in (1, 2):
            raise ValueError(
                f"Reference audio must be [samples] or [channels, samples], got shape {tuple(waveform.shape)}"
            )
        else:
            pass
        duration_seconds = waveform.shape[-1] / sample_rate
        if not MIN_REFERENCE_SECONDS <= duration_seconds <= MAX_REFERENCE_SECONDS:
            raise ValueError(
                f"Reference audio must be {MIN_REFERENCE_SECONDS:g}-{MAX_REFERENCE_SECONDS:g} seconds long, got {duration_seconds:.4f} s"
            )
        else:
            pass

        audio = waveform.to(device=self.device, dtype=torch.float32, non_blocking=True)
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        else:
            audio = audio.mean(dim=0, keepdim=True)

        hubert_audio = hubert_resampler(sample_rate, self.device)(audio)
        silence = torch.zeros(1, HUBERT_TRAILING_SILENCE_SAMPLES, device=self.device)
        hubert_input = torch.cat([hubert_audio, silence], dim=1)
        # GroupNorm in the convolutional frontend depends on the original clip length.
        features = self.hubert.feature_extractor(hubert_input.to(self.hubert.dtype)).transpose(1, 2)
        sovits_audio = windowed_sinc_resampler(sample_rate, reference_sample_rate, self.device)(audio)
        return sovits_audio, self.hubert.feature_projection(features)

    def reference_features(self, sovits_audio: torch.Tensor, prompt_semantic_ids: torch.Tensor) -> ReferenceFeatures:
        reference_sample_rate = self.sovits_config.sampling_rate
        # note (XXXXRT666): the V5 mel prompt is taken before the peak normalization the spectrogram gets
        if isinstance(self.sovits_config, SoVITSV5Config):
            reference_mel = normalize_mel(log_mel_spectrogram(sovits_audio))
        else:
            reference_mel = None
        sovits_audio = sovits_audio / torch.clamp(sovits_audio.abs().max(), min=1.0)
        reference_spectrogram = spectrogram(
            sovits_audio,
            filter_length=self.sovits_config.filter_length,
            hop_length=self.sovits_config.hop_length,
            win_length=self.sovits_config.win_length,
        )

        if self.speaker_encoder is not None:
            speaker_embedding = self.speaker_encoder.embed(
                windowed_sinc_resampler(reference_sample_rate, SPEAKER_SAMPLE_RATE, self.device)(sovits_audio)
            )
        else:
            speaker_embedding = None
        return ReferenceFeatures(
            cache_id=uuid4().hex,
            prompt_semantic_ids=prompt_semantic_ids,
            reference_spectrogram=reference_spectrogram,
            speaker_embedding=speaker_embedding,
            reference_mel=reference_mel,
        )


@dataclass(frozen=True, kw_only=True)
class ReferenceAudio:
    """One request's reference clip: a local path, or the encoded bytes the request carried."""

    source: str
    audio_bytes: bytes | None

    def load(self) -> tuple[torch.Tensor, int]:
        return load_audio(self.source if self.audio_bytes is None else self.audio_bytes)

    def cache_key(self) -> str | None:
        """The bytes' hash, or a local file's resolved path with its size and modification time; None for anything else."""
        if self.audio_bytes is not None:
            return "bytes:" + hashlib.blake2b(self.audio_bytes, digest_size=16).hexdigest()
        else:
            try:
                path = Path(self.source).resolve(strict=True)
                status = path.stat()
            except OSError, ValueError:
                return None
            return f"path:{os.fspath(path)}:{status.st_size}:{status.st_mtime_ns}"


def clone_optional(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return None if tensor is None else tensor.clone()


def copy_reference_features(features: ReferenceFeatures) -> ReferenceFeatures:
    """A cache hit's own copy, so a request cannot change the cached tensors."""
    return ReferenceFeatures(
        cache_id=features.cache_id,
        prompt_semantic_ids=features.prompt_semantic_ids.clone(),
        reference_spectrogram=features.reference_spectrogram.clone(),
        speaker_embedding=clone_optional(features.speaker_embedding),
        reference_mel=clone_optional(features.reference_mel),
    )
