# SPDX-License-Identifier: Apache-2.0
"""How the vocoder thread groups the requests waiting for it."""

import queue
from collections import deque
from types import SimpleNamespace
from typing import Any

import torch

from mini_gpt_sovits.vocoder import MATCHED_BATCHES, SpeechJob, Vocoder


def job(name: str, *lengths: int, cancelled: bool = False) -> Any:
    state = SimpleNamespace(
        sentences=[SimpleNamespace(semantic_ids=torch.zeros(length)) for length in lengths],
        stream=None,
        vocoder_reference_key="voice",
        can_decode_with=lambda other, steps: True,
    )
    sink: Any = SimpleNamespace(cancelled=cancelled)
    return SpeechJob(request_id=name, state=state, sink=sink)  # type: ignore[arg-type]


def waiting_vocoder(batch_size: int, *messages: Any) -> Any:
    vocoder = object.__new__(Vocoder)
    vocoder.batch_size, vocoder.default_flow_steps = batch_size, None
    vocoder.inbox, vocoder.pending = queue.SimpleQueue(), deque()
    for message in messages:
        vocoder.inbox.put(message)
    return vocoder


def test_collect_takes_the_closest_lengths_and_keeps_the_order_of_the_rest() -> None:
    jobs = [job("a", 300), job("b", 90), job("c", 20), job("d", 110), job("e", 100, cancelled=True)]
    vocoder = waiting_vocoder(3, *(("complete", each) for each in jobs))
    batch = vocoder.collect(job("first", 100))
    assert [each.request_id for each in batch] == ["first", "b", "d"]
    assert [message[1].request_id for message in vocoder.pending] == ["a", "c", "e"]


def test_collect_leaves_an_unfinished_document_and_what_follows_it() -> None:
    unfinished = ("continue", (iter(()), [job("document", 50)]))
    near, behind = ("complete", job("near", 100)), ("complete", job("behind", 100))
    vocoder = waiting_vocoder(4, near, unfinished, behind, None)
    batch = vocoder.collect(job("first", 100))
    assert [each.request_id for each in batch] == ["first", "near"]
    assert list(vocoder.pending) == [unfinished, behind, None]


def test_collect_counts_every_sentence() -> None:
    vocoder = waiting_vocoder(4, ("complete", job("three", 100, 90, 80)), ("complete", job("two", 70, 60)))
    batch = vocoder.collect(job("first", 100, 100))
    assert [each.request_id for each in batch] == ["first", "two"]


def test_collect_looks_only_a_few_batches_ahead() -> None:
    far = [("complete", job("far", 10)) for _ in range(MATCHED_BATCHES * 2)]
    vocoder = waiting_vocoder(2, *far, ("complete", job("close", 100)))
    batch = vocoder.collect(job("first", 100))
    assert [each.request_id for each in batch] == ["first", "far"]
