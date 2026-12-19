# SPDX-License-Identifier: Apache-2.0
import base64

import pytest

from mini_gpt_sovits.preprocess import RequestError, decode_audio_data_uri, parse_request


BASE = {"input": "你好。", "ref_audio": "/tmp/reference.wav", "ref_text": "参考文本。"}


def test_defaults() -> None:
    request = parse_request(BASE, "v2ProPlus")
    assert request.split_sentences and not request.stream
    assert request.noise_scale is not None and request.flow_steps is None
    v5 = parse_request(BASE, "v5turbo")
    assert v5.noise_scale is None and v5.guidance_rate is not None


@pytest.mark.parametrize(
    "extra",
    [
        {"top_k": 0},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"temperature": -1},
        {"repetition_penalty": 0},
        {"seed": -1},
        {"speed": 0},
        {"max_new_tokens": 0},
        {"language": "Klingon"},
        {"stream": "yes"},
        {"top_p": float("nan")},
        {"sample_steps": 4},
    ],
)
def test_rejects_bad_fields(extra: dict[str, object]) -> None:
    with pytest.raises(RequestError):
        parse_request(BASE | extra, "v2ProPlus")


def test_v5_rejects_noise_scale() -> None:
    with pytest.raises(RequestError):
        parse_request(BASE | {"noise_scale": 0.5}, "v5dev")
    assert parse_request(BASE | {"stage_params": {"vocoder": {"sample_steps": 8}}}, "v5dev").flow_steps == 8


def test_data_uri() -> None:
    payload = base64.b64encode(b"RIFF").decode()
    assert decode_audio_data_uri(f"data:audio/wav;base64,{payload}") == b"RIFF"
    assert decode_audio_data_uri("/path/to.wav") is None
    with pytest.raises(RequestError):
        decode_audio_data_uri("data:audio/wav;base64,@@@")
