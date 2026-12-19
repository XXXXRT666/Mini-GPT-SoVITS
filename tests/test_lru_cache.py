# SPDX-License-Identifier: Apache-2.0
import threading
import time
from dataclasses import dataclass

import torch

from mini_gpt_sovits.utils.lru_cache import ComputeOnceCache, TensorLruCache, value_bytes


@dataclass
class Features:
    first: torch.Tensor
    second: tuple[torch.Tensor, ...]


def test_value_bytes_counts_nested_tensors() -> None:
    value = Features(torch.zeros(4, dtype=torch.float32), (torch.zeros(3, dtype=torch.int16), torch.zeros(2)))
    assert value_bytes(value) == 16 + 6 + 8
    assert value_bytes({"a": torch.zeros(5, dtype=torch.uint8), "b": "text"}) == 5


def test_lru_evicts_oldest_by_bytes_and_items() -> None:
    cache = TensorLruCache[torch.Tensor](max_bytes=64, max_items=3)
    for key in "abc":
        cache.put(key, torch.zeros(4))
    assert cache.get("a") is not None
    cache.put("d", torch.zeros(4))
    assert cache.get("b") is None and cache.get("a") is not None
    cache.put("e", torch.zeros(8))
    assert cache.get("c") is None and cache.get("e") is not None
    assert cache.total_bytes <= 64 and len(cache.entries) <= 3


def test_lru_skips_oversized_values_and_none_keys() -> None:
    cache = TensorLruCache[torch.Tensor](max_bytes=8)
    cache.put("big", torch.zeros(16))
    cache.put(None, torch.zeros(1))
    assert cache.get("big") is None and cache.get(None) is None
    assert cache.total_bytes == 0


def test_compute_once_runs_one_computation_per_key() -> None:
    cache = ComputeOnceCache[torch.Tensor](max_bytes=1 << 20)
    calls = []

    def compute() -> torch.Tensor:
        calls.append(1)
        time.sleep(0.05)
        return torch.ones(2)

    results = []
    threads = [threading.Thread(target=lambda: results.append(cache.get_or_compute("k", compute))) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1
    assert len(results) == 8 and all(torch.equal(result, torch.ones(2)) for result in results)


def test_compute_once_retries_after_a_failed_owner() -> None:
    cache = ComputeOnceCache[torch.Tensor](max_bytes=1 << 20)

    def failing() -> torch.Tensor:
        raise RuntimeError("boom")

    try:
        cache.get_or_compute("k", failing)
    except RuntimeError:
        pass
    assert torch.equal(cache.get_or_compute("k", lambda: torch.zeros(1)), torch.zeros(1))
