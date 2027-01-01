# SPDX-License-Identifier: Apache-2.0
"""Whole-file requests must not delay the audio of streams."""

import queue
from collections import deque
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mini_gpt_sovits.frontend.text_frontend import TextFrontend
from mini_gpt_sovits.pipeline import FrontendWork, Pipeline
from mini_gpt_sovits.preprocess import EncodedTexts, GPTSoVITSPreprocessor, PromptFeatures, parse_request
from mini_gpt_sovits.t2s.engine import TextToSemanticEngine
from mini_gpt_sovits.utils.lru_cache import ComputeOnceCache


def test_streams_and_resumed_documents_do_not_wait_for_the_texts_of_later_requests() -> None:
    pipeline: Any = object.__new__(Pipeline)
    pipeline.frontend_inbox = queue.SimpleQueue()
    groups: list[list[str]] = []
    pipeline.prepare_waiting = lambda waiting: groups.append([item.request_id for item in waiting])
    for name in ("wav 0", "cancelled", "wav 1", "stream", "document", "stream 2", "stream 3", "wav 2"):
        request: Any = SimpleNamespace(stream=name.startswith("stream") or name == "document")
        sink: Any = SimpleNamespace(cancelled=name == "cancelled")
        work = iter(()) if name == "document" else None
        pipeline.frontend_inbox.put(FrontendWork(request, sink, name, work))
    pipeline.frontend_inbox.put(None)
    pipeline.device = SimpleNamespace(type="cpu")
    pipeline.frontend_loop()
    assert groups == [["wav 0", "wav 1"], ["stream"], ["document"], ["stream 2", "stream 3"], ["wav 2"]]


def test_short_streams_share_encoding_without_consuming_a_long_document() -> None:
    processor: Any = object.__new__(GPTSoVITSPreprocessor)
    processor.frontend = TextFrontend
    calls = []

    def encode(texts, language):
        calls.append((texts, language))
        targets = [SimpleNamespace(phone_ids=list(range(i + 1))) for i in range(len(texts))]
        return EncodedTexts(targets, torch.arange(sum(len(t.phone_ids) for t in targets))[None])

    processor.encode_texts = encode
    body = {"ref_audio": "ref.wav", "ref_text": "参考音频。", "stream": True}
    requests = [parse_request(body | {"input": text}, "v2Pro") for text in ("第一句话。", "第二句话。", "长文。\n" * 5)]
    first, second, document = processor.encode_waiting(requests)
    assert calls == [(["第一句话。", "第二句话。"], "zh")]
    assert first.features.tolist() == [[0]]
    assert second.features.tolist() == [[1, 2]]
    assert document is None


@pytest.mark.parametrize("place", ["running", "waiting"])
def test_the_engine_rests_behind_the_vocoder_only_without_streams(place: str) -> None:
    engine: Any = object.__new__(TextToSemanticEngine)
    wav, stream = SimpleNamespace(streaming=False), SimpleNamespace(streaming=True)
    engine.max_rows, engine.running, engine.waiting = 3, [wav], deque([wav])
    engine.is_backlogged = lambda: False
    assert not engine.should_rest()
    engine.is_backlogged = lambda: True
    assert engine.should_rest()
    getattr(engine, place)[0] = stream
    assert not engine.should_rest()
    getattr(engine, place)[0] = wav
    engine.running.append(wav)
    assert not engine.should_rest()


@pytest.mark.parametrize("cached", [True, False])
def test_only_missing_transcripts_are_batched_and_split_by_phone_count(cached: bool) -> None:
    processor: Any = object.__new__(GPTSoVITSPreprocessor)
    processor.frontend = TextFrontend
    processor.prompt_cache = ComputeOnceCache(max_items=4, max_bytes=1024) if cached else None
    calls = []

    def encode(texts, language):
        calls.append((texts, language))
        targets = [SimpleNamespace(phone_ids=[ord(c) for c in text]) for text in texts]
        return EncodedTexts(targets, torch.tensor([[x for t in targets for x in t.phone_ids]]))

    processor.encode_texts = encode
    hit = PromptFeatures(phone_ids=(1,), bert_features=torch.ones(1, 1))
    if cached:
        processor.prompt_cache.get_or_compute("旧", lambda: hit)
    prompts = ["甲", "乙丙", "甲", "旧"]
    requests = [
        parse_request({"ref_audio": "ref.wav", "ref_text": text, "input": "hello", "language": "English"}, "v2Pro")
        for text in prompts
    ]
    encoded = processor.encode_waiting(requests)
    assert calls[0] == (["甲。", "乙丙。"] + ([] if cached else ["旧。"]), "zh")
    assert len(calls) == 2 and calls[1][1] == "en"
    features = [processor.prompt_features(t, e.prompt) for t, e in zip(prompts, encoded, strict=True)]
    assert features[0] is features[2]
    assert features[0].phone_ids == (ord("甲"), ord("。"))
    assert features[1].bert_features.tolist() == [[ord(c) for c in "乙丙。"]]
    assert features[0].bert_features.untyped_storage().nbytes() == features[0].bert_features.nbytes
    if cached:
        assert features[3] is hit
        assert processor.prompt_features("甲") is features[0]
        processor.encode_waiting(requests)
        assert len(calls) == 3 and calls[-1][1] == "en"


def test_invalid_transcript_leaves_requests_to_individual_processing() -> None:
    processor: Any = object.__new__(GPTSoVITSPreprocessor)
    processor.frontend = TextFrontend
    processor.prompt_cache = None
    body = {"ref_audio": "ref.wav", "input": "你好。", "stream": True}
    requests = [parse_request(body | {"ref_text": text}, "v2Pro") for text in ("参考。", "仮名かな")]

    calls = []

    def encode(texts, language):
        calls.append(texts)
        raise ValueError("Unsupported text")

    processor.encode_texts = encode
    assert processor.encode_waiting(requests) == [None, None]
    assert calls == [["参考。", "仮名かな。"]]


def test_requests_fail_when_the_engine_has_stopped() -> None:
    engine: Any = object.__new__(TextToSemanticEngine)
    engine.is_cuda, engine.stream, engine.device = False, None, "cpu"
    engine.inbox, engine.failure = queue.SimpleQueue(), None
    failed: list[str] = []

    def row(name: str) -> SimpleNamespace:
        return SimpleNamespace(group=name, on_failed=lambda error: failed.append(f"{name}: {error}"))

    engine.running = [row("document"), row("document"), row("short")]
    engine.waiting = deque([row("waiting")])
    engine.pending = deque()
    engine.should_rest = lambda: False

    def admit() -> bool:
        engine.inbox.put(([row("later"), row("later")], None))
        engine.inbox.put(None)
        raise RuntimeError("out of memory")

    engine.admit = admit
    engine.take_inbox = lambda *, block: True
    engine.drop_aborted = lambda: None
    with pytest.raises(RuntimeError, match="out of memory"):
        engine.loop()
    assert isinstance(engine.failure, RuntimeError)
    assert failed == [f"{name}: out of memory" for name in ("document", "short", "waiting", "later")]
