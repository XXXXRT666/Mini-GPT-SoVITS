# SPDX-License-Identifier: Apache-2.0
"""Convert your own GPT-SoVITS weights into a checkpoint directory that mini-gpt-sovits loads.

    mini-gpt-sovits convert --gpt my-voice-e15.ckpt --sovits my-voice_e8_s200.pth --output my-voice
    mini-gpt-sovits --model my-voice

--gpt is a text-to-semantic .ckpt and --sovits a SoVITS .pth, as the original project's training writes them to
GPT_weights*/ and SoVITS_weights*/. Give one or both: the other comes from the released model of the same version.
V5 LoRA fine-tunes are merged into the released V5 weights. BERT, HuBERT, G2PW, the frontend tables and speaker
verification or the V5 vocoder are hard-linked or copied from the released model, so the output directory is complete
and loads on every platform.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

lazy import torch
lazy from safetensors.torch import load_file, save_file

from mini_gpt_sovits.checkpoint import add_hub_argument, resolve_checkpoint
from mini_gpt_sovits.sovits.config import FLOW_MATCHING_VERSIONS, SOVITS_VERSIONS, SoVITSVersion


RELEASED_MODELS: dict[SoVITSVersion, str] = {
    "v2Pro": "XXXXRT/GPT-SoVITS-v2Pro",
    "v2ProPlus": "XXXXRT/GPT-SoVITS-v2ProPlus",
    "v5dev": "XXXXRT/GPT-SoVITS-v5dev",
    "v5turbo": "XXXXRT/GPT-SoVITS-v5turbo",
}
# note (XXXXRT666): the original project's training writes these two bytes over the zip magic of fine-tuned SoVITS files.
VERSION_TAGS: dict[bytes, SoVITSVersion] = {
    b"01": "v2",
    b"05": "v2Pro",
    b"06": "v2ProPlus",
    b"07": "v5dev",
    b"08": "v5turbo",
}
ZIP_MAGIC = b"PK"
# note (XXXXRT666): fine-tuned checkpoints pickle their config as the training script's hyperparameter class.
TRAINING_HYPERPARAMETERS_GLOBAL = "utils.HParams"
TEXT_TO_SEMANTIC_PREFIX = "model."
TEXT_TO_SEMANTIC_LAYER_PREFIX = "h.layers."
TEXT_TO_SEMANTIC_RENAMES = {
    "bert_proj.weight": "bert_projection.weight",
    "bert_proj.bias": "bert_projection.bias",
    "ar_text_embedding.word_embeddings.weight": "text_embedding.weight",
    "ar_text_position.alpha": "text_position_alpha",
    "ar_audio_embedding.word_embeddings.weight": "audio_embedding.weight",
    "ar_audio_position.alpha": "audio_position_alpha",
    "ar_predict_layer.weight": "semantic_head.weight",
}
TEXT_TO_SEMANTIC_LAYER_RENAMES = {
    "self_attn.in_proj_weight": "qkv_projection.weight",
    "self_attn.in_proj_bias": "qkv_projection.bias",
    "self_attn.out_proj.weight": "output_projection.weight",
    "self_attn.out_proj.bias": "output_projection.bias",
    "linear1.weight": "up_projection.weight",
    "linear1.bias": "up_projection.bias",
    "linear2.weight": "down_projection.weight",
    "linear2.bias": "down_projection.bias",
    "norm1.weight": "attention_norm.weight",
    "norm1.bias": "attention_norm.bias",
    "norm2.weight": "feed_forward_norm.weight",
    "norm2.bias": "feed_forward_norm.bias",
}
# note (XXXXRT666): the training config keys of the text-to-semantic fields a fine-tune cannot change.
TEXT_TO_SEMANTIC_FIELDS = {
    "vocab_size": "vocab_size",
    "phone_vocab_size": "phoneme_vocab_size",
    "num_hidden_layers": "n_layer",
    "hidden_size": "hidden_dim",
    "num_attention_heads": "head",
    "eos_token_id": "EOS",
}
WEIGHT_NORM_SUFFIXES = ("", "_g", "_v")
# note (XXXXRT666): V5 inference never reads the mel and prior projections, the codebook training statistics or the stored rotary frequencies.
UNUSED_V5_TENSORS = frozenset(
    {
        "linear_mel.weight",
        "linear_mel.bias",
        "enc_p.proj.weight",
        "enc_p.proj.bias",
        "quantizer.vq.layers.0._codebook.cluster_size",
        "quantizer.vq.layers.0._codebook.embed_avg",
        "quantizer.vq.layers.0._codebook.inited",
        "cfm.estimator.rotary_embed.inv_freq",
    }
)
# note (XXXXRT666): the original wraps the flow model in peft for LoRA training, so the adapter names carry its prefix.
LORA_PREFIX = "cfm.base_model.model."
REPORTED_NAMES = 4


class TrainingHyperparameters:
    """Allowlisted stand-in for the pickled training config; sections read like dicts."""

    def __getitem__(self, name: str) -> object:
        return self.__dict__[name]


def section(config: Any) -> Mapping[str, Any]:
    return config.__dict__ if isinstance(config, TrainingHyperparameters) else config


def load_training_file(path: Path) -> dict[str, Any]:
    """Load a GPT-SoVITS .ckpt or .pth without unpickling arbitrary classes."""
    data = bytearray(path.read_bytes())
    data[: len(ZIP_MAGIC)] = ZIP_MAGIC
    with torch.serialization.safe_globals([(TrainingHyperparameters, TRAINING_HYPERPARAMETERS_GLOBAL)]):
        checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "weight" not in checkpoint or "config" not in checkpoint:
        raise ValueError(f"{path} is not a GPT-SoVITS training checkpoint: it has no weight and config")
    else:
        return checkpoint


def detect_version(path: Path) -> SoVITSVersion | None:
    with path.open("rb") as file:
        return VERSION_TAGS.get(file.read(len(ZIP_MAGIC)))


def tensor_layout(path: Path) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    """Every tensor's dtype and shape, read from the safetensors header only."""
    dtypes = {
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
        "I64": torch.int64,
    }
    with path.open("rb") as file:
        header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
    return {
        name: (dtypes[entry["dtype"]], tuple(entry["shape"]))
        for name, entry in header.items()
        if name != "__metadata__"
    }


def matched_to(
    tensors: Mapping[str, torch.Tensor], layout: Mapping[str, tuple[torch.dtype, tuple[int, ...]]], source: Path
) -> dict[str, torch.Tensor]:
    """The tensors in the released layout's dtypes; any missing, extra or reshaped tensor means another model."""
    missing = sorted(layout.keys() - tensors.keys())
    extra = sorted(tensors.keys() - layout.keys())
    reshaped = [name for name in layout.keys() & tensors.keys() if tuple(tensors[name].shape) != layout[name][1]]
    if missing or extra or reshaped:
        details = [
            f"{label} {names[:REPORTED_NAMES]}"
            for label, names in (("missing", missing), ("unexpected", extra), ("reshaped", sorted(reshaped)))
            if names
        ]
        raise ValueError(f"{source} does not match the released model: {'; '.join(details)}")
    else:
        return {name: tensors[name].to(layout[name][0]).contiguous() for name in layout}


def convert_text_to_semantic(path: Path, base: Path) -> dict[str, torch.Tensor]:
    """The released model.safetensors names for a text-to-semantic .ckpt, checked against the released config."""
    checkpoint = load_training_file(path)
    model_config = section(section(checkpoint["config"])["model"])
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    changed = [
        f"{field} {model_config[key]} (released {config[field]})"
        for field, key in TEXT_TO_SEMANTIC_FIELDS.items()
        if key in model_config and int(model_config[key]) != config[field]
    ]
    if changed:
        raise ValueError(f"{path} is a different text-to-semantic model: {', '.join(changed)}")
    else:
        pass
    tensors: dict[str, torch.Tensor] = {}
    for stored_name, tensor in checkpoint["weight"].items():
        name = stored_name.removeprefix(TEXT_TO_SEMANTIC_PREFIX)
        if name.startswith(TEXT_TO_SEMANTIC_LAYER_PREFIX):
            index, layer_name = name.removeprefix(TEXT_TO_SEMANTIC_LAYER_PREFIX).split(".", 1)
            renamed = TEXT_TO_SEMANTIC_LAYER_RENAMES.get(layer_name)
            name = None if renamed is None else f"layers.{index}.{renamed}"
        else:
            name = TEXT_TO_SEMANTIC_RENAMES.get(name)
        if name is None:
            raise ValueError(f"{path} holds {stored_name}, which no text-to-semantic model has; is it a SoVITS file?")
        else:
            tensors[name] = tensor
    return matched_to(tensors, tensor_layout(base / "model.safetensors"), path)


def merge_lora(
    weights: Mapping[str, torch.Tensor], released: Mapping[str, torch.Tensor], path: Path
) -> dict[str, torch.Tensor]:
    """Add each LoRA product to its released weight; lora_alpha equals the rank in the original, so the scale is 1."""
    merged: dict[str, torch.Tensor] = {}
    for name, tensor in weights.items():
        if ".lora_B." in name:
            continue
        elif ".lora_A." in name:
            module, adapter = name.split(".lora_A.", 1)
            up = weights.get(f"{module}.lora_B.{adapter}")
            target = module.replace(LORA_PREFIX, "cfm.", 1) + ".weight"
            if up is None or target not in released:
                raise ValueError(f"{path}: the LoRA pair of {module} does not fit the released V5 model")
            else:
                merged[target] = released[target].float() + up.float() @ tensor.float()
        else:
            merged[name.replace(LORA_PREFIX, "cfm.", 1).replace(".base_layer.", ".")] = tensor
    return merged


def fold_weight_norm(
    weights: Mapping[str, torch.Tensor], names: set[str], fallback: Mapping[str, torch.Tensor] | None, path: Path
) -> dict[str, torch.Tensor]:
    """Each name from weights, folding weight_g and weight_v pairs into one weight, else from fallback."""
    folded = {}
    for name in names:
        if name in weights:
            folded[name] = weights[name]
        elif f"{name}_v" in weights and f"{name}_g" in weights:
            direction = weights[f"{name}_v"].float()
            magnitude = weights[f"{name}_g"].float()
            norm = torch.linalg.vector_norm(direction, dim=tuple(range(1, direction.dim())), keepdim=True)
            folded[name] = direction * (magnitude / norm)
        elif fallback is not None:
            folded[name] = fallback[name]
        else:
            raise ValueError(f"{path} has no weights for {name}; is it a checkpoint of this version?")
    return folded


def convert_sovits(path: Path, version: SoVITSVersion, base: Path) -> dict[str, torch.Tensor]:
    """The released sovits/model.safetensors names for a SoVITS .pth, with weight norm folded and LoRA merged."""
    checkpoint = load_training_file(path)
    config = section(checkpoint["config"])
    training_fields = {**section(config["data"]), **section(config["model"])}
    released_config = json.loads((base / "sovits/config.json").read_text(encoding="utf-8"))
    changed = [
        f"{key} {training_fields[key]} (released {value})"
        for key, value in released_config.items()
        if key != "version" and key in training_fields and json.loads(json.dumps(training_fields[key])) != value
    ]
    if released_config["version"] != version:
        raise ValueError(f"the base model is {released_config['version']}, not {version}")
    elif changed:
        raise ValueError(f"{path} is a different SoVITS model than {version}: {', '.join(changed)}")
    else:
        pass
    layout = tensor_layout(base / "sovits/model.safetensors")
    weights: Mapping[str, torch.Tensor] = checkpoint["weight"]
    fallback = None
    if "lora_rank" in checkpoint:
        if version not in FLOW_MATCHING_VERSIONS:
            raise ValueError(f"{path} is a LoRA fine-tune, which only V5 checkpoints are")
        else:
            fallback = load_file(base / "sovits/model.safetensors")
            weights = merge_lora(weights, fallback, path)
    elif version in FLOW_MATCHING_VERSIONS:
        read = {f"{name}{suffix}" for name in layout for suffix in WEIGHT_NORM_SUFFIXES}
        unread = sorted(weights.keys() - read - UNUSED_V5_TENSORS)
        if unread:
            raise ValueError(
                f"{path} holds {len(unread)} tensors the {version} model does not have: {unread[:REPORTED_NAMES]}"
            )
        else:
            pass
    else:
        pass
    return matched_to(fold_weight_norm(weights, set(layout), fallback, path), layout, path)


def link_or_copy(source: Path, target: Path) -> None:
    """A hard link to the released file where the volume allows one, else a copy."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def released_files(base: Path) -> dict[Path, Path]:
    """Every file of a complete checkpoint by its path inside it, following the links of an assembled view."""
    files = {}
    for root, _, names in os.walk(base, followlinks=True):
        for name in names:
            path = Path(root) / name
            relative = path.relative_to(base)
            if not any(part.startswith(".") for part in relative.parts):
                files[relative] = path.resolve()
            else:
                pass
    return files


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mini-gpt-sovits convert", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gpt", type=Path, help="a text-to-semantic .ckpt; the released one when omitted")
    parser.add_argument("--sovits", type=Path, help="a SoVITS .pth; the released one when omitted")
    parser.add_argument(
        "--version",
        choices=SOVITS_VERSIONS,
        help="the SoVITS version; read from a fine-tuned .pth when omitted",
    )
    parser.add_argument(
        "--base",
        help="the released model the rest comes from: a Hub repository or a local checkpoint directory; XXXXRT/GPT-SoVITS-<version> by default",
    )
    add_hub_argument(parser)
    parser.add_argument("--output", type=Path, required=True, help="a new directory to write")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("safetensors") is None:
        raise SystemExit("converting reads PyTorch files: install mini-gpt-sovits[convert], or torch and safetensors")
    elif args.gpt is None and args.sovits is None:
        raise SystemExit("give --gpt, --sovits or both")
    elif missing := [str(path) for path in (args.gpt, args.sovits) if path is not None and not path.is_file()]:
        raise SystemExit(f"no such file: {', '.join(missing)}")
    elif args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"{args.output} exists and is not empty")
    else:
        pass
    detected = None if args.sovits is None else detect_version(args.sovits)
    version = args.version or detected
    if version is None:
        raise SystemExit("pass --version: the SoVITS file does not name one" if args.sovits else "pass --version")
    elif detected is not None and detected != version:
        raise SystemExit(f"{args.sovits} is a {detected} checkpoint, not {version}")
    elif args.base is None and version not in RELEASED_MODELS:
        raise SystemExit(f"no released {version} model to complete the checkpoint from: pass --base")
    else:
        pass
    base_name = args.base or RELEASED_MODELS[version]
    print(f"Released parts from {base_name}", flush=True)
    base = resolve_checkpoint(base_name, args.hub)
    replaced: dict[Path, dict[str, torch.Tensor]] = {}
    sources: dict[str, object] = {"base": base_name, "version": version}
    if args.gpt is not None:
        replaced[Path("model.safetensors")] = convert_text_to_semantic(args.gpt, base)
        sources["gpt"] = {"file": args.gpt.name, "sha256": digest(args.gpt)}
    else:
        pass
    if args.sovits is not None:
        replaced[Path("sovits/model.safetensors")] = convert_sovits(args.sovits, version, base)
        sources["sovits"] = {"file": args.sovits.name, "sha256": digest(args.sovits)}
    else:
        pass
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{args.output.name}-", dir=args.output.parent))
    try:
        for relative, source in released_files(base).items():
            if relative not in replaced:
                link_or_copy(source, staging / relative)
            else:
                pass
        for relative, tensors in replaced.items():
            (staging / relative).parent.mkdir(parents=True, exist_ok=True)
            save_file(tensors, staging / relative, metadata={"format": "pt"})
        (staging / "conversion.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
        if args.output.exists():
            args.output.rmdir()
        else:
            pass
        staging.rename(args.output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"Wrote {args.output}; serve it with: mini-gpt-sovits --model {args.output}")
