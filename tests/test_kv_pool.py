# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from mini_gpt_sovits.t2s.kv_pool import MAX_SLOTS, PADDING_SLOT, KVPool, kv_memory_budget, pool_slot_count


def make_pool() -> KVPool:
    return KVPool(
        layers=2,
        heads=2,
        head_dim=4,
        slots=10,
        rows=3,
        context_length=8,
        dtype=torch.float16,
        device=torch.device("cpu"),
    )


def test_slots_skip_padding_and_round_trip() -> None:
    pool = make_pool()
    assert pool.available == 10
    slots = pool.allocate(4)
    assert PADDING_SLOT not in slots.tolist()
    assert pool.available == 6
    others = pool.allocate(6)
    assert sorted([*slots.tolist(), *others.tolist()]) == list(range(1, 11))
    pool.free(slots)
    pool.free(others)
    assert pool.available == 10
    assert sorted(pool.allocate(10).tolist()) == list(range(1, 11))


def test_write_stores_in_the_pool_dtype() -> None:
    pool = make_pool()
    slots = torch.from_numpy(pool.allocate(2)).long()
    key = torch.randn(2, 2, 4)
    pool.write(1, slots, key, key * 2)
    assert pool.get_key_buffer(1).dtype == torch.float16
    torch.testing.assert_close(pool.get_key_buffer(1)[slots].float(), key, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(pool.get_value_buffer(1)[slots].float(), key * 2, atol=1e-2, rtol=1e-2)
    assert not pool.get_key_buffer(0).any()


def test_pool_size_stops_at_the_cap_and_the_memory_budget() -> None:
    def slots(rows: int, budget_gib: float | None = None, requested: int | None = None) -> int:
        budget = None if budget_gib is None else int(budget_gib * (1 << 30))
        return pool_slot_count(
            requested, rows=rows, context_length=1548, longest_context=3084, slot_bytes=48 << 10, memory_budget=budget
        )

    assert slots(32) == slots(32, 6.8) == 32 * 1548
    assert slots(128) == slots(128, 6.8) == MAX_SLOTS
    assert slots(128, 3) == 65_536
    assert slots(1) == slots(128, 0.1) == slots(128, -1) == 3084
    assert slots(128, 6.8, requested=200_000) == 200_000
    with pytest.raises(ValueError, match="cannot hold the longest request"):
        slots(32, requested=3083)


@pytest.mark.parametrize(("total", "budget"), [(6, 2.4), (8, 3.2), (12, 4.8), (80, 72)])
def test_memory_left_beside_the_pool(monkeypatch: pytest.MonkeyPatch, total: float, budget: float) -> None:
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (total * (1 << 30), total * (1 << 30)))
    assert kv_memory_budget(torch.device("cuda")) / (1 << 30) == pytest.approx(budget)
