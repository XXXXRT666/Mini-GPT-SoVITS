# SPDX-License-Identifier: Apache-2.0
"""Reference graphs must not change frame counts or overwrite earlier results."""

import base64
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import HubertConfig, HubertModel

from mini_gpt_sovits.config import MAX_FRONTEND_REQUESTS
from mini_gpt_sovits.encoders import speaker_verification
from mini_gpt_sovits.encoders.reference import HubertGraph, ReferenceAudio, ReferenceEncoder, ReferenceFeatures
from mini_gpt_sovits.encoders.speaker_verification import ERes2NetV2, ERes2NetV2Config
from mini_gpt_sovits.preprocess import GPTSoVITSPreprocessor
from mini_gpt_sovits.utils.lru_cache import ComputeOnceCache


@pytest.mark.parametrize(
    ("lengths", "capacity"),
    [
        ((150,), 256),
        ((256,), 256),
        ((257,), 352),
        ((352,), 352),
        ((353,), 512),
        ((500,), 512),
        ((255, 150, 201, 234, 226, 198, 213, 256), 256),
        ((257, 150, 201, 234, 226, 198, 213, 256), 352),
        ((255, 150, 500, 234, 226, 198, 213, 256), 512),
    ],
)
@torch.inference_mode()
def test_hubert_masks_padding_and_crops_each_clip_before_reusing_the_graph(lengths, capacity) -> None:
    ref: Any = object.__new__(ReferenceEncoder)
    config = HubertConfig(
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=2,
        num_hidden_layers=2,
        num_conv_pos_embeddings=8,
        num_conv_pos_embedding_groups=2,
    )
    ref.hubert = HubertModel(config).eval()
    ref.semantic_codec = SimpleNamespace(extract_latent=lambda x: x[:, :1, 1::2])
    rows = len(lengths)
    inputs = torch.ones(rows, capacity, 16)
    valid = torch.zeros(rows, 1, 1, capacity, dtype=torch.bool)
    codes = torch.empty(rows, capacity // 2)
    graph: Any = SimpleNamespace(replay=lambda: codes.copy_(ref.hubert_codes(inputs, valid)))
    ref.hubert_graphs = {(rows, capacity): HubertGraph(inputs=inputs, valid=valid, codes=codes, graph=graph)}
    clips = [torch.randn(1, n, 16) for n in lengths]
    actual = ref.prompt_codes(clips)
    assert valid[:, 0, 0].sum(1).tolist() == list(lengths)
    ref.prompt_codes([torch.zeros_like(x) for x in clips])
    ref.hubert_graphs.clear()
    for result, expected in zip(actual, ref.prompt_codes(clips), strict=True):
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("cached", [True, False])
def test_only_full_batches_of_new_references_share_a_replay(monkeypatch, cached: bool) -> None:
    processor: Any = object.__new__(GPTSoVITSPreprocessor)
    processor.reference_cache = ComputeOnceCache(max_items=16, max_bytes=1024) if cached else None

    def encode(clips):
        return [
            ReferenceFeatures(
                prompt_semantic_ids=x, reference_spectrogram=x, speaker_embedding=None, reference_mel=None
            )
            for x, _ in clips
        ]

    monkeypatch.setattr(ReferenceAudio, "load", lambda audio: (torch.tensor([audio.audio_bytes[0]]), 16000))
    processor.reference_encoder = SimpleNamespace(hubert_graphs={1: True}, encode_batch=encode)
    sources = ["data:audio/wav;base64," + base64.b64encode(bytes([i])).decode() for i in range(MAX_FRONTEND_REQUESTS)]
    assert not processor.encode_waiting_references(sources[:-1])
    assert not processor.encode_waiting_references([*sources[:-1], sources[0]])
    refs = processor.encode_waiting_references(sources)
    assert [refs[s].prompt_semantic_ids.item() for s in sources] == list(range(MAX_FRONTEND_REQUESTS))
    if cached:
        assert not processor.encode_waiting_references(sources)
        processor.reference_features(sources[1]).prompt_semantic_ids.zero_()
        assert processor.reference_features(sources[1]).prompt_semantic_ids.item() == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="speaker graphs require CUDA")
@torch.inference_mode()
def test_speaker_graphs_pool_only_real_frames(monkeypatch) -> None:
    config = ERes2NetV2Config(
        base_width=64, scale=2, expansion=2, blocks_per_stage=[1] * 4, stem_channels=4, mel_bins=16
    )
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        model = ERes2NetV2(config).eval()
        model.fold_batch_norms()
        model.cuda()
        model.capture_graphs(stream, torch.cuda.graph_pool_handle())
        assert model.layer3_ds.weight.is_contiguous(memory_format=torch.channels_last)
        assert [g.features.shape[1] for g in model.graphs] == [448, 512, 640, 768, 1000]
        monkeypatch.setattr(speaker_verification, "cached_fbank", lambda waveform, **kwargs: waveform)
        for frames in (448, 449, 513, 641, 769, 398):
            features = torch.randn(frames, config.mel_bins, device="cuda")
            torch.testing.assert_close(model.embed(features), model(features[None]), atol=1e-4, rtol=1e-4)
