# SPDX-License-Identifier: Apache-2.0
"""Which accelerated paths this process can take: NVIDIA CUDA, Triton and PyTorch's optional FlashAttention-3 wheel."""

from __future__ import annotations

import functools
import importlib.util
import os
import sys

import torch


# note (XXXXRT666): MINI_GPT_SOVITS_DISABLE_TRITON=1 runs the plain PyTorch paths, for a Windows install whose Triton cannot compile.
HAS_TRITON = importlib.util.find_spec("triton") is not None and os.environ.get("MINI_GPT_SOVITS_DISABLE_TRITON") != "1"
DISABLE_VARLEN = os.environ.get("MINI_GPT_SOVITS_DISABLE_VARLEN") == "1"
HAS_FA3_WHEEL = sys.platform == "linux" and importlib.util.find_spec("flash_attn_interface") is not None


class Platform:
    @staticmethod
    @functools.cache
    def is_cuda() -> bool:
        """An NVIDIA CUDA build with a visible device; ROCm builds also report CUDA devices and are excluded."""
        return torch.version.cuda is not None and torch.version.hip is None and torch.cuda.is_available()

    @staticmethod
    def has_triton() -> bool:
        return HAS_TRITON and Platform.is_cuda() and torch.cuda.get_device_capability()[0] >= 8

    @staticmethod
    def supports_torch_varlen(device: torch.device) -> bool:
        """PyTorch varlen needs FlashAttention. Masked SDPA can still run in a CUDA graph."""
        return (
            not DISABLE_VARLEN
            and device.type == "cuda"
            and torch.backends.cuda.is_flash_attention_available()
            and torch.backends.cuda.flash_sdp_enabled()
            and torch.cuda.get_device_capability(device)[0] >= 8
        )

    @staticmethod
    def supports_paged_fa3(device: torch.device) -> bool:
        """FlashAttention-3 from PyTorch's optional flash-attn-3 wheel (Linux), on SM80-SM90."""
        return (
            device.type == "cuda"
            and not DISABLE_VARLEN
            and HAS_FA3_WHEEL
            and Platform.is_cuda()
            and torch.cuda.get_device_capability(device)[0] in (8, 9)
        )


current_platform = Platform()
