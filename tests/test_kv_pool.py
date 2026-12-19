# SPDX-License-Identifier: Apache-2.0
import torch

from mini_gpt_sovits.t2s.kv_pool import PADDING_SLOT, KVPool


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
    pool.req_to_token[1, :4] = slots.to(torch.int32)
    pool.free_row(1, 4)
    assert pool.available == 10
    assert sorted(pool.free_slots.tolist()) == list(range(1, 11))


def test_write_stores_in_the_pool_dtype() -> None:
    pool = make_pool()
    slots = pool.allocate(2)
    key = torch.randn(2, 2, 4)
    pool.write(1, slots, key, key * 2)
    assert pool.get_key_buffer(1).dtype == torch.float16
    torch.testing.assert_close(pool.get_key_buffer(1)[slots].float(), key, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(pool.get_value_buffer(1)[slots].float(), key * 2, atol=1e-2, rtol=1e-2)
    assert not pool.get_key_buffer(0).any()
