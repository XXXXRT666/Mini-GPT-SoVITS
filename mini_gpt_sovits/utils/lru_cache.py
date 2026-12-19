# SPDX-License-Identifier: Apache-2.0
"""Byte-bounded LRU caches for tensors, and a keyed cache that computes each missing entry once."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import fields, is_dataclass
from typing import Generic, TypeVar

import torch

V = TypeVar("V")


def value_bytes(value: object) -> int:
    """Bytes held by the tensors in value: a tensor, a tuple, list or dict of them, or a dataclass."""
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    elif isinstance(value, tuple | list):
        return sum(value_bytes(item) for item in value)
    elif isinstance(value, dict):
        return sum(value_bytes(item) for item in value.values())
    elif is_dataclass(value) and not isinstance(value, type):
        return sum(value_bytes(getattr(value, field.name)) for field in fields(value))
    else:
        return 0


class TensorLruCache(Generic[V]):
    """Least recently used entries are dropped once the total passes max_bytes; a None key is never stored."""

    def __init__(self, *, max_bytes: int, max_items: int | None = None) -> None:
        self.max_bytes = max_bytes
        self.max_items = max_items
        self.entries: OrderedDict[Hashable, tuple[V, int]] = OrderedDict()
        self.total_bytes = 0
        self.lock = threading.Lock()

    def get(self, key: Hashable | None) -> V | None:
        if key is None:
            return None
        else:
            with self.lock:
                entry = self.entries.get(key)
                if entry is None:
                    return None
                else:
                    self.entries.move_to_end(key)
                    return entry[0]

    def put(self, key: Hashable | None, value: V) -> None:
        if key is None:
            return
        else:
            size = value_bytes(value)
        with self.lock:
            old = self.entries.pop(key, None)
            if old is not None:
                self.total_bytes -= old[1]
            else:
                pass
            if size > self.max_bytes:
                return
            else:
                self.entries[key] = (value, size)
                self.total_bytes += size
            while self.entries and (
                self.total_bytes > self.max_bytes
                or (self.max_items is not None and len(self.entries) > self.max_items)
            ):
                _, (_, evicted) = self.entries.popitem(last=False)
                self.total_bytes -= evicted


class ComputeOnceCache(Generic[V]):
    """TensorLruCache whose misses are computed by one caller while concurrent callers for the same key wait for it."""

    def __init__(self, *, max_bytes: int, max_items: int | None = None) -> None:
        self.cache = TensorLruCache[V](max_bytes=max_bytes, max_items=max_items)
        self.pending: dict[Hashable, threading.Event] = {}
        self.lock = threading.Lock()

    def get_or_compute(self, key: Hashable | None, compute: Callable[[], V]) -> V:
        if key is None:
            return compute()
        else:
            pass
        while True:
            value = self.cache.get(key)
            if value is not None:
                return value
            else:
                pass
            with self.lock:
                event = self.pending.get(key)
                if event is None:
                    event = threading.Event()
                    self.pending[key] = event
                    owner = True
                else:
                    owner = False
            if not owner:
                event.wait()
                continue
            else:
                pass
            try:
                value = compute()
                self.cache.put(key, value)
                return value
            finally:
                with self.lock:
                    self.pending.pop(key, None)
                event.set()
