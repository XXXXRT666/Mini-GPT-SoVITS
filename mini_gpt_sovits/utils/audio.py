# SPDX-License-Identifier: Apache-2.0
"""Decode reference audio with torchaudio, or with SoundFile where TorchCodec cannot load."""

from __future__ import annotations

import functools
import io
import logging
import wave

import numpy as np
import soundfile
import torch
import torchaudio

logger = logging.getLogger(__name__)


@functools.cache
def torchcodec_ready() -> bool:
    """torchaudio 2.10+ decodes through TorchCodec, which imports without FFmpeg and fails on its first decoder."""
    probe = io.BytesIO()
    with wave.open(probe, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(bytes(32))
    try:
        from torchcodec.decoders import AudioDecoder

        AudioDecoder(probe.getvalue())
    except (ImportError, OSError, RuntimeError) as error:
        logger.warning("TorchCodec is unavailable; decoding audio with SoundFile: %s", error)
        return False
    else:
        return True


def load_audio(source: str | bytes) -> tuple[torch.Tensor, int]:
    """A file path or encoded bytes to float32 [channels, samples] and the sample rate."""
    stream = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        if torchcodec_ready():
            return torchaudio.load(stream)
        else:
            samples, sample_rate = soundfile.read(stream, dtype="float32", always_2d=True)
            return torch.from_numpy(np.ascontiguousarray(samples.T)), int(sample_rate)
    except (MemoryError, torch.OutOfMemoryError):
        raise
    except (RuntimeError, ValueError, soundfile.LibsndfileError) as error:
        raise ValueError(f"Could not decode the reference audio: {error}") from error
