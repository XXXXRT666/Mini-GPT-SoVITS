# SPDX-License-Identifier: Apache-2.0
"""Defaults shared by the frontend, the engine and the vocoder."""

from __future__ import annotations

from typing import Literal

from mini_gpt_sovits.sovits.config import SoVITSVersion


MAX_REQUEST_CHARACTERS = 30_000
DEFAULT_FLOW_STEPS: dict[SoVITSVersion, int] = {"v5dev": 32, "v5turbo": 4}
DEFAULT_GUIDANCE_RATES: dict[SoVITSVersion, float] = {"v5dev": 1.3, "v5turbo": 0.0}
DEFAULT_BLOCK_CACHE_THRESHOLD = 0.02
DEFAULT_BLOCK_CACHE_WARMUP_STEPS = 8
# note (XXXXRT666): the throughput settings measured on H200 apply only to V5dev with NVIDIA float16 graphs.
CUDA_V5DEV_FLOW_STEPS = 16
CUDA_V5DEV_CACHE_THRESHOLD = 0.05
CUDA_V5DEV_CACHE_WARMUP_STEPS = 1
ModelDtype = Literal["float32", "float16", "bfloat16"]
DTYPES = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}
