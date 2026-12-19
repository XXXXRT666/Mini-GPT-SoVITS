# SPDX-License-Identifier: Apache-2.0
import io
import json
from pathlib import Path

import pytest


torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from mini_gpt_sovits import convert  # noqa: E402


SOVITS_CONFIG = {"version": "v5turbo", "sampling_rate": 32000, "hop_length": 640, "hidden_channels": 4}
TEXT_TO_SEMANTIC_CONFIG = {
    "architectures": ["GPTSoVITSTextToSemanticModel"],
    "vocab_size": 5,
    "phone_vocab_size": 7,
    "num_hidden_layers": 1,
    "hidden_size": 4,
    "num_attention_heads": 2,
    "eos_token_id": 4,
}


def released(root: Path) -> Path:
    """A complete checkpoint with tiny tensors: a flow attention weight, a weight-normed convolution and a text-to-semantic layer."""
    base = root / "released"
    (base / "sovits").mkdir(parents=True)
    (base / "bert").mkdir()
    (base / "config.json").write_text(json.dumps(TEXT_TO_SEMANTIC_CONFIG))
    safetensors_torch.save_file(
        {
            "layers.0.qkv_projection.weight": torch.zeros(12, 4, dtype=torch.float16),
            "semantic_head.weight": torch.zeros(5, 4, dtype=torch.float16),
        },
        base / "model.safetensors",
    )
    (base / "sovits/config.json").write_text(json.dumps(SOVITS_CONFIG))
    safetensors_torch.save_file(
        {
            "cfm.estimator.blocks.0.attn.to_q.weight": torch.ones(4, 4, dtype=torch.float16),
            "dec.conv.weight": torch.ones(3, 2, 2),
        },
        base / "sovits/model.safetensors",
    )
    (base / "bert/config.json").write_text("{}")
    return base


def save_training_file(path: Path, checkpoint: dict[str, object], tag: bytes = b"PK") -> Path:
    data = io.BytesIO()
    torch.save(checkpoint, data)
    path.write_bytes(tag + data.getvalue()[2:])
    return path


def training_config() -> dict[str, object]:
    return {"data": {"sampling_rate": 32000, "hop_length": 640}, "model": {"hidden_channels": 4}}


def test_lora_fine_tune_merges_into_the_released_flow_weights(tmp_path: Path) -> None:
    base = released(tmp_path)
    down, up = torch.randn(2, 4), torch.randn(4, 2)
    direction, magnitude = torch.randn(3, 2, 2), torch.rand(3, 1, 1) + 0.5
    module = "cfm.base_model.model.estimator.blocks.0.attn.to_q"
    fine_tune = save_training_file(
        tmp_path / "voice.pth",
        {
            "weight": {
                f"{module}.lora_A.default.weight": down.half(),
                f"{module}.lora_B.default.weight": up.half(),
                "dec.conv.weight_g": magnitude,
                "dec.conv.weight_v": direction,
                "cfm.base_model.model.estimator.rotary_embed.inv_freq": torch.ones(2),
            },
            "config": training_config(),
            "info": "test",
            "lora_rank": 2,
        },
        tag=b"08",
    )
    output = tmp_path / "voice"
    convert.main(["--sovits", str(fine_tune), "--base", str(base), "--output", str(output)])

    weights = safetensors_torch.load_file(output / "sovits/model.safetensors")
    expected_attention = (torch.ones(4, 4) + up.half().float() @ down.half().float()).half()
    expected_convolution = direction * (magnitude / direction.norm(dim=(1, 2), keepdim=True))
    assert torch.equal(weights["cfm.estimator.blocks.0.attn.to_q.weight"], expected_attention)
    assert torch.allclose(weights["dec.conv.weight"], expected_convolution)
    assert (output / "model.safetensors").read_bytes() == (base / "model.safetensors").read_bytes()
    assert (output / "bert/config.json").is_file()
    assert json.loads((output / "conversion.json").read_text())["version"] == "v5turbo"


def test_text_to_semantic_names_follow_the_released_model(tmp_path: Path) -> None:
    base = released(tmp_path)
    qkv, head = torch.randn(12, 4), torch.randn(5, 4)
    checkpoint = save_training_file(
        tmp_path / "voice.ckpt",
        {
            "weight": {"model.h.layers.0.self_attn.in_proj_weight": qkv, "model.ar_predict_layer.weight": head},
            "config": {
                "model": {"vocab_size": 5, "phoneme_vocab_size": 7, "n_layer": 1, "hidden_dim": 4, "head": 2, "EOS": 4}
            },
        },
    )
    output = tmp_path / "voice"
    convert.main(["--gpt", str(checkpoint), "--version", "v5turbo", "--base", str(base), "--output", str(output)])

    weights = safetensors_torch.load_file(output / "model.safetensors")
    assert torch.equal(weights["layers.0.qkv_projection.weight"], qkv.half())
    assert torch.equal(weights["semantic_head.weight"], head.half())
    assert (output / "sovits/model.safetensors").read_bytes() == (base / "sovits/model.safetensors").read_bytes()


def test_another_architecture_is_refused(tmp_path: Path) -> None:
    base = released(tmp_path)
    checkpoint = save_training_file(
        tmp_path / "voice.ckpt",
        {
            "weight": {},
            "config": {
                "model": {"vocab_size": 5, "phoneme_vocab_size": 7, "n_layer": 3, "hidden_dim": 4, "head": 2, "EOS": 4}
            },
        },
    )
    with pytest.raises(ValueError, match="num_hidden_layers 3"):
        convert.main(
            ["--gpt", str(checkpoint), "--version", "v5turbo", "--base", str(base), "--output", str(tmp_path / "out")]
        )
    assert not (tmp_path / "out").exists()


def test_a_tagged_file_names_its_version(tmp_path: Path) -> None:
    fine_tune = save_training_file(tmp_path / "voice.pth", {"weight": {}, "config": training_config()}, tag=b"06")
    with pytest.raises(SystemExit, match="v2ProPlus checkpoint, not v5turbo"):
        convert.main(["--sovits", str(fine_tune), "--version", "v5turbo", "--output", str(tmp_path / "out")])
