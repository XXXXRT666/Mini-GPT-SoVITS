# SPDX-License-Identifier: Apache-2.0
"""Decode reference audio with torchaudio, which reads through TorchCodec and the FFmpeg libraries."""

from __future__ import annotations

import io

import torch
import torchaudio


def load_audio(source: str | bytes) -> tuple[torch.Tensor, int]:
    """A file path or encoded bytes to float32 [channels, samples] and the sample rate."""
    try:
        return torchaudio.load(io.BytesIO(source) if isinstance(source, bytes) else source)
    except (MemoryError, torch.OutOfMemoryError):
        raise
    except (RuntimeError, ValueError) as error:
        raise ValueError(f"Could not decode the reference audio: {error}") from error
