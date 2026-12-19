# SPDX-License-Identifier: Apache-2.0
"""torch.nn with sharper types: a ModuleList generic in its module type and Tensor-typed calls of common layers.

After GPT-SoVITS-Accelerate's Accel/PyTorch/nn.py, itself modified from labml's helpers/module.py (MIT). The typed classes exist only for type checkers: at run time every name is torch.nn's own class, so isinstance checks and call overhead are unchanged.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, overload

import torch
from torch.nn import attention as attention, functional as functional, utils as utils
from torch.nn.parameter import Parameter as Parameter


if TYPE_CHECKING:
    # note (XXXXRT666): these must come before the star import below: mypy keeps the first definition of a name.
    class ModuleList[M: torch.nn.Module = torch.nn.Module](torch.nn.ModuleList):
        def __init__(self, modules: Iterable[M] | None = None) -> None: ...
        @overload
        def __getitem__(self, idx: slice) -> ModuleList[M]: ...
        @overload
        def __getitem__(self, idx: int) -> M: ...
        def __getitem__(self, idx: int | slice) -> M | ModuleList[M]: ...
        def __iter__(self) -> Iterator[M]: ...

    class Sequential(torch.nn.Sequential):
        # note (XXXXRT666): a Sequential mixes module types, so its items type as Any rather than Module.
        @overload
        def __getitem__(self, idx: slice) -> Sequential: ...
        @overload
        def __getitem__(self, idx: int) -> Any: ...
        def __getitem__(self, idx: slice | int) -> Sequential | Any: ...
        def __iter__(self) -> Iterator[Any]: ...

    # note (XXXXRT666): no convolution here uses a string padding mode, so padding types as the integer tuple.
    class Conv1d(torch.nn.Conv1d):
        padding: tuple[int, ...]

    class ConvTranspose1d(torch.nn.ConvTranspose1d):
        padding: tuple[int, ...]

    class Linear(torch.nn.Linear):
        def __call__(self, input: torch.Tensor) -> torch.Tensor: ...

    class Dropout(torch.nn.Dropout):
        def __call__(self, input: torch.Tensor) -> torch.Tensor: ...

    class Embedding(torch.nn.Embedding):
        def __call__(self, input: torch.Tensor) -> torch.Tensor: ...

    class LayerNorm(torch.nn.LayerNorm):
        def __call__(self, input: torch.Tensor) -> torch.Tensor: ...


from torch.nn.modules import *  # type: ignore[assignment]  # noqa: E402, F403
