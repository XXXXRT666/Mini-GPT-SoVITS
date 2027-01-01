# SPDX-License-Identifier: Apache-2.0
"""Token-slot KV cache for the semantic decoder: per-layer key and value buffers, a host-side free list of slots and each request row's token table."""

from __future__ import annotations

import numpy as np
import torch


# note (XXXXRT666): slot zero is never handed out. Padded rows of a captured decode write and read it.
PADDING_SLOT = 0
# note (XXXXRT666): 6 GiB of FP16 cache, as in sglang-omni. A split sentence reserves about 1,000 slots, so 128 of them still fit.
MAX_SLOTS = 131_072
# note (XXXXRT666): the CUDA graphs, the vocoder and its batches allocate after the pool, up to 6 GiB for V5dev, and 3.5 GiB with the small batches of a 6 GB GPU.
SPARE_MEMORY_FRACTION = 0.6
MAX_SPARE_MEMORY = 8 << 30


def kv_memory_budget(device: torch.device) -> int:
    """Bytes of the CUDA device the pool may take now."""
    free, total = torch.cuda.mem_get_info(device)
    return free - min(int(SPARE_MEMORY_FRACTION * total), MAX_SPARE_MEMORY)


def pool_slot_count(
    requested: int | None,
    *,
    rows: int,
    context_length: int,
    longest_context: int,
    slot_bytes: int,
    memory_budget: int | None,
) -> int:
    """The requested slots, or by default a full context for every row, within MAX_SLOTS and the budget but never fewer than the longest context."""
    if requested is not None and requested < longest_context:
        raise ValueError(f"a KV cache of {requested} tokens cannot hold the longest request, {longest_context} tokens")
    elif requested is not None:
        return requested
    else:
        slots = min(rows * context_length, MAX_SLOTS)
    if memory_budget is not None:
        slots = min(slots, memory_budget // slot_bytes)
    else:
        pass
    return max(slots, longest_context)


class KVPool:
    """keys and values are per layer [slots, heads, head_dim]; req_to_token maps each row and position to a slot. Its last row is reserved for graph padding.

    Allocation and freeing run on the host thread that owns the pool.
    """

    def __init__(
        self,
        *,
        layers: int,
        heads: int,
        head_dim: int,
        slots: int,
        rows: int,
        context_length: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.keys = [torch.zeros(slots + 1, heads, head_dim, dtype=dtype, device=device) for _ in range(layers)]
        self.values = [torch.zeros(slots + 1, heads, head_dim, dtype=dtype, device=device) for _ in range(layers)]
        self.req_to_token = torch.zeros(rows + 1, context_length, dtype=torch.int32, device=device)
        self.slot_count = slots
        self.free_slots = np.arange(slots, 0, -1, dtype=np.int32)
        self.available = slots
        self.dtype = dtype
        self.device = device

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        return self.keys[layer_id]

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        return self.values[layer_id]

    def write(
        self,
        layer_id: int,
        locations: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        self.keys[layer_id][locations] = key.to(self.dtype)
        self.values[layer_id][locations] = value.to(self.dtype)

    def allocate(self, count: int) -> np.ndarray:
        """count free slots, int32; the caller checks available first."""
        assert count <= self.available, f"{count} KV slots requested, {self.available} free"
        self.available -= count
        return self.free_slots[self.available : self.available + count].copy()

    def free(self, slots: np.ndarray) -> None:
        self.free_slots[self.available : self.available + slots.size] = slots
        self.available += slots.size
