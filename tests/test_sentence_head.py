# SPDX-License-Identifier: Apache-2.0
"""A stream's first audio comes from the head of a sentence that still decodes, and the rest must go on from it without a seam."""

import math
import queue
import time
from collections import deque
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from mini_gpt_sovits.pipeline import Pipeline
from mini_gpt_sovits.sovits import synthesizer as v2
from mini_gpt_sovits.sovits.config import HEAD_CONTEXT_TOKENS, HEAD_TOKENS, HEAD_UNSETTLED_TOKENS, SoVITSConfig
from mini_gpt_sovits.sovits.decoder import Generator
from mini_gpt_sovits.sovits_v5 import synthesizer as v5
from mini_gpt_sovits.sovits_v5.vocoder import VocoderConfig
from mini_gpt_sovits.state import SentenceStream
from mini_gpt_sovits.t2s.engine import PendingDraws, SentenceJob, TextToSemanticEngine
from mini_gpt_sovits.vocoder import Vocoder


def generator(config: Any, initial_channels: int) -> Generator:
    torch.manual_seed(0)
    return (
        Generator(
            initial_channels=initial_channels,
            resblock_kernel_sizes=config.resblock_kernel_sizes,
            resblock_dilation_sizes=config.resblock_dilation_sizes,
            upsample_rates=config.upsample_rates,
            upsample_initial_channel=32,
            upsample_kernel_sizes=config.upsample_kernel_sizes,
            timbre_channels=0,
            has_output_bias=False,
        )
        .double()
        .eval()
    )


V2_GENERATOR = SimpleNamespace(
    resblock_kernel_sizes=[3, 7, 11],
    resblock_dilation_sizes=[[1, 3, 5]] * 3,
    upsample_rates=[10, 8, 2, 2, 2],
    upsample_kernel_sizes=[16, 16, 8, 2, 2],
)


@pytest.mark.parametrize(
    ("config", "channels", "reach"),
    [(V2_GENERATOR, 192, v2.GENERATOR_REACH_FRAMES), (VocoderConfig(), 100, v5.GENERATOR_REACH_FRAMES)],
)
@torch.inference_mode()
def test_the_rest_goes_on_from_the_played_audio(config: Any, channels: int, reach: int) -> None:
    decoder = generator(config, channels)
    frames = torch.randn(1, channels, 80, dtype=torch.float64)
    whole = decoder(frames, None, None)[0, 0]
    stride = whole.numel() // 80
    head = v2.SentenceHead(frames=frames[..., :48], played=48 - reach)
    played = decoder(head.frames, None, None)[0, 0, : head.played * stride]
    rest = decoder(head.continued(frames[..., 48:], reach), None, None)[0, 0, reach * stride :]
    torch.testing.assert_close(torch.cat((played, rest)), whole, rtol=0, atol=1e-12)


@pytest.mark.parametrize("prompt_tokens", [0, 40, 300])
def test_the_head_follows_the_end_of_the_reference(prompt_tokens: int) -> None:
    prompt, prompt_phones = torch.arange(prompt_tokens), torch.arange(prompt_tokens // 2)
    reference: Any = SimpleNamespace(prompt_semantic_ids=prompt, prompt_phone_ids=prompt_phones)
    head, phones = torch.arange(1000, 1000 + HEAD_TOKENS), torch.arange(2000, 2500)
    codes, content_phones, settled = v2.head_content(head, phones, reference)
    context = min(prompt_tokens, HEAD_CONTEXT_TOKENS)
    assert codes.tolist() == prompt.tolist()[prompt_tokens - context :] + head.tolist()
    assert codes[settled].tolist() == head[:-HEAD_UNSETTLED_TOKENS].tolist()
    assert content_phones.tolist() == (
        prompt_phones.tolist()[prompt_tokens // 2 - context // 2 :] + phones[:HEAD_TOKENS].tolist()
    )


@pytest.mark.parametrize(("length", "announced"), [(HEAD_TOKENS - 1, 0), (HEAD_TOKENS, 0), (HEAD_TOKENS + 9, 1)])
def test_the_engine_announces_the_head_of_an_unfinished_sentence_once(length: int, announced: int) -> None:
    engine: Any = object.__new__(TextToSemanticEngine)
    engine.eos_token_id = 7
    heads: list[int] = []

    def finish(job: SentenceJob) -> None:
        job.done = True

    engine.finish = finish
    job: Any = SimpleNamespace(
        done=False, outputs=[], max_new_tokens=500, on_head=lambda row: heads.append(len(row.outputs))
    )
    draws = [1] * length + [7] * (3 - length % 3)
    for start in range(0, len(draws), 3):
        engine.process(PendingDraws([job], torch.tensor([draws[start : start + 3]]), None))
    assert job.done and len(heads) == announced
    assert all(count >= HEAD_TOKENS for count in heads)


@pytest.mark.parametrize(
    ("version", "requests", "waiting", "working", "wait", "heads"),
    [
        ("v2Pro", 1, 0, False, 0.01, 1),
        ("v2Pro", 1, 1, False, 0.01, 0),
        ("v2Pro", 1, 0, True, 0.01, 0),
        ("v2Pro", 4, 0, False, 0.01, 1),
        ("v2Pro", 5, 0, False, 0.01, 0),
        ("v5turbo", 2, 0, False, 0.01, 1),
        ("v5turbo", 3, 0, False, 0.01, 0),
        ("v2Pro", 1, 0, False, 0.03, 0),
        ("v2Pro", 1, 0, False, math.inf, 0),
    ],
)
def test_an_idle_and_fast_vocoder_gets_a_head_beside_few_requests(
    version: str, requests: int, waiting: int, working: bool, wait: float, heads: int
) -> None:
    vocoder: Any = object.__new__(Vocoder)
    vocoder.inbox, vocoder.pending, vocoder.is_working = queue.SimpleQueue(), deque([None] * waiting), working
    vocoder.longest_wait = wait
    pipeline: Any = object.__new__(Pipeline)
    pipeline.vocoder, pipeline.sovits_version = vocoder, version
    # note (XXXXRT666): each request has two sentences.
    running = [SimpleNamespace(group=index // 2) for index in range(requests * 2)]
    pipeline.engine = SimpleNamespace(stream=object(), running=running, semantic_ids_on_device=torch.tensor)
    pipeline.engine_events = SimpleNamespace(record=lambda stream: "recorded")
    job: Any = SimpleNamespace(
        sink=SimpleNamespace(cancelled=False),
        state=SimpleNamespace(
            stream=None,
            stream_event=None,
            prompt_phone_count=10,
            sentences=[SimpleNamespace(phone_ids=torch.arange(50))],
        ),
    )
    row: Any = SimpleNamespace(outputs=list(range(HEAD_TOKENS + 2)))
    pipeline.head_decoded(job, row)
    assert vocoder.inbox.qsize() == heads
    if heads:
        assert job.state.stream.emit_chunks and job.state.stream_event == "recorded"
        assert job.state.stream.head_semantic_ids.tolist() == list(range(HEAD_TOKENS))
    else:
        pass
    # note (XXXXRT666): a stream that is too slow for a head still tells how long its sentence takes.
    assert (job.state.stream is not None and job.state.stream.head_time is not None) == (heads == 1 or wait > 0.01)


@pytest.mark.parametrize(("speech", "sent"), [(0.8, True), (0.4, False)])
def test_a_head_is_sent_only_if_it_lasts_until_the_rest(speech: float, sent: bool) -> None:
    rate = 1000
    waveform = torch.cat((torch.zeros(round((0.9 - speech) * rate)), torch.full((round(speech * rate),), 0.5)))
    vocoder: Any = object.__new__(Vocoder)
    vocoder.device, vocoder.stream, vocoder.host_copy, vocoder.sample_rate = torch.device("cpu"), None, None, rate
    vocoder.synthesizer = SimpleNamespace(
        decode_head=lambda *args, **settings: (waveform, "head"),
        decode=lambda *args, **settings: [torch.full((rate if settings["head"] else 2 * rate,), 0.5)],
    )
    vocoder.batch_size, vocoder.use_cuda_batches, vocoder.default_flow_steps = 1, False, None
    vocoder.waits, vocoder.longest_wait = deque([0.01], maxlen=8), 0.01
    audio: list[np.ndarray] = []
    sentence = SimpleNamespace(
        phone_ids=torch.arange(50),
        prompt_semantic_ids=torch.arange(20),
        semantic_ids=torch.arange(75),
        seed=None,
        finish_reason="stop",
    )
    stream = SentenceStream(head_semantic_ids=torch.arange(HEAD_TOKENS), head_time=time.perf_counter())
    state: Any = SimpleNamespace(
        stream=stream,
        sentences=[sentence],
        ready_sentences=1,
        prompt_phone_count=10,
        vocoder_reference_key=None,
        reference_spectrogram=None,
        speaker_embedding=None,
        reference_mel=None,
        max_new_tokens=500,
        noise_scale=0.5,
        speed=1.0,
        flow_steps=None,
        guidance_rate=None,
        stream_event=None,
        resume_frontend=None,
    )
    job: Any = SimpleNamespace(state=state, sink=SimpleNamespace(audio=lambda samples, rate: audio.append(samples)))
    assert list(vocoder.decode_head(job)) == [[]]
    assert len(audio) == sent and (stream.head is not None) == sent
    assert stream.head_time is not None
    stream.head_time -= 2
    next(vocoder.batches([job], prefix=True))
    # note (XXXXRT666): the next streams know that 40 phones took two seconds, and get no head.
    assert stream.head_time is None and vocoder.longest_wait == pytest.approx(2 / 40, rel=0.05)
    assert audio[-1].size == (rate if sent else 2 * rate)


def small_synthesizer() -> v2.SoVITSSynthesizer:
    torch.manual_seed(0)
    config = SoVITSConfig(
        version="v2",
        sampling_rate=32000,
        filter_length=2048,
        hop_length=640,
        win_length=2048,
        inter_channels=192,
        hidden_channels=192,
        filter_channels=64,
        n_heads=2,
        n_layers=6,
        kernel_size=3,
        upsample_initial_channel=32,
        gin_channels=512,
        **vars(V2_GENERATOR),
    )
    return v2.SoVITSSynthesizer(config).eval()


@torch.inference_mode()
def test_the_v2_rest_keeps_the_latent_of_the_head() -> None:
    synthesizer = small_synthesizer()
    reference = v2.VoiceReference(
        key=None,
        spectrogram=torch.randn(1, 1025, 90),
        speaker_embedding=None,
        prompt_semantic_ids=torch.randint(0, 1024, (50,)),
        prompt_phone_ids=torch.randint(0, 300, (15,)),
    )
    codes, phones = torch.randint(0, 1024, (70,)), torch.randint(0, 300, (22,))
    audio, head = synthesizer.decode_head(codes[:HEAD_TOKENS], phones, reference, noise_scale=0.0, generator=None)
    settings: Any = {"speed": 1.0, "noise_scale": 0.0, "generators": [None]}
    (rest,) = synthesizer.decode([codes], [phones], [reference], **settings, head=head)
    latent, style_bias, _ = synthesizer.latents([codes], [phones], [reference], **settings)
    spliced = torch.cat((head.frames, latent[..., head.frames.shape[-1] :]), dim=-1)
    (whole,) = synthesizer.waveforms(spliced, style_bias, [spliced.shape[-1]])
    assert audio.numel() + rest.numel() == whole.numel() == 70 * 1280
    torch.testing.assert_close(torch.cat((audio, rest)), whole, rtol=0, atol=1e-5)
