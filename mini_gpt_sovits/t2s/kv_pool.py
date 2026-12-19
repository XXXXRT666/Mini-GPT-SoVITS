# SPDX-License-Identifier: Apache-2.0
"""Token-slot KV cache for the semantic decoder: per-layer key and value buffers, a free list of slots and each request row's token table."""

from __future__ import annotations

import torch

# note (XXXXRT666): slot zero is never handed out. Padded rows of a captured decode write and read it.
PADDING_SLOT = 0


class KVPool:
    """keys and values are per layer [slots, heads, head_dim]; req_to_token is [rows, context] int32, the slot of each row's positions.

    Allocation and freeing run on the host thread that owns the pool, and the slot tensors they move stay on the device.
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
        self.keys = [
            torch.zeros(slots + 1, heads, head_dim, dtype=dtype, device=device)
            for _ in range(layers)
        ]
        self.values = [
            torch.zeros(slots + 1, heads, head_dim, dtype=dtype, device=device)
            for _ in range(layers)
        ]
        self.req_to_token = torch.zeros(
            rows, context_length, dtype=torch.int32, device=device
        )
        self.slot_count = slots
        self.free_slots = torch.arange(1, slots + 1, dtype=torch.int64, device=device)
        self.dtype = dtype
        self.device = device

    @property
    def available(self) -> int:
        return self.free_slots.numel()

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

    def allocate(self, count: int) -> torch.Tensor:
        """count free slots, int64 on the device; the caller checks available first."""
        assert count <= self.available, f"{count} KV slots requested, {self.available} free"
        slots = self.free_slots[:count]
        self.free_slots = self.free_slots[count:]
        return slots

    def free(self, slots: torch.Tensor) -> None:
        if slots.numel():
            self.free_slots = torch.cat((self.free_slots, slots.to(torch.int64)))
        else:
            pass

    def free_row(self, row: int, length: int) -> None:
        """Return the first length slots of a request row to the free list."""
        self.free(self.req_to_token[row, :length])
