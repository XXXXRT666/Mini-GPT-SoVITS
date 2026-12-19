# SPDX-License-Identifier: Apache-2.0
"""Resolve complete GPT-SoVITS directories and Hub entries with pinned components, from Hugging Face or ModelScope."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
from functools import cache
from pathlib import Path

from huggingface_hub import constants, snapshot_download
from huggingface_hub.utils import validate_repo_id
lazy from modelscope_hub import HubApi, get_cache_root

from mini_gpt_sovits.sovits.config import (
    FLOW_MATCHING_VERSIONS,
    SOVITS_VERSIONS,
    SPEAKER_EMBEDDING_VERSIONS,
)


SHARED_COMPONENTS = {"text_to_semantic", "bert", "hubert", "g2pw", "frontend"}
COMPONENT_PATTERNS = ["*.json", "*.safetensors", "*.txt"]
HUBS = ("huggingface", "modelscope")
# note (XXXXRT666): ModelScope reads a 40-digit revision as one of its own commits, so its mirrors tag each Hugging Face commit they hold as hf-<commit>.
MODELSCOPE_TAG_PREFIX = "hf-"


def add_hub_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hub",
        choices=HUBS,
        default="huggingface",
        help="where Hub repositories are downloaded from; ModelScope mirrors the same repositories (huggingface)",
    )


def hub_cache(hub: str) -> Path:
    return get_cache_root() if hub == "modelscope" else Path(constants.HF_HUB_CACHE)


def download(repo_id: str, revision: str | None, hub: str, allow_patterns: list[str] | None = None) -> Path:
    """One repository snapshot; a Hugging Face commit names the same files on the ModelScope mirror."""
    if hub == "modelscope":
        if revision is not None and re.fullmatch(r"[0-9a-f]{40}", revision):
            revision = MODELSCOPE_TAG_PREFIX + revision
        else:
            pass
        return HubApi().download_repo(repo_id, "model", revision=revision, allow_patterns=allow_patterns)
    elif hub == "huggingface":
        return Path(snapshot_download(repo_id, revision=revision, allow_patterns=allow_patterns))
    else:
        raise ValueError(f"Unknown hub {hub!r}; use one of {', '.join(HUBS)}")


def resolve_snapshot(model_path: str, hub: str = "huggingface") -> Path:
    """A local directory as it is, else a Hub repository as <repo-id>[@<revision>]."""
    if os.path.isdir(model_path):
        return Path(model_path)
    else:
        repo_id, _, revision = model_path.partition("@")
        return download(repo_id, revision or None, hub)


@cache
def resolve_checkpoint(model_path: str, hub: str = "huggingface") -> Path:
    """Use a complete checkpoint directly or assemble the files pinned by its entry."""
    entry = resolve_snapshot(model_path, hub)
    config = json.loads((entry / "config.json").read_text(encoding="utf-8"))
    if "gpt_sovits_components" not in config:
        return entry
    else:
        components = config["gpt_sovits_components"]

    version = json.loads((entry / "sovits/config.json").read_text(encoding="utf-8"))["version"]
    if version in FLOW_MATCHING_VERSIONS:
        required = SHARED_COMPONENTS | {"vocoder"}
    elif version in SPEAKER_EMBEDDING_VERSIONS:
        required = SHARED_COMPONENTS | {"speaker_verification"}
    elif version in SOVITS_VERSIONS:
        required = SHARED_COMPONENTS
    else:
        raise ValueError(f"Unknown SoVITS version {version!r}")
    if not isinstance(components, dict) or components.keys() != required:
        raise ValueError(f"GPT-SoVITS {version} requires components {sorted(required)}")
    else:
        for name, reference in components.items():
            if not isinstance(reference, str) or not re.fullmatch(r"[^@]+/[^@]+@[0-9a-f]{40}", reference):
                raise ValueError(f"Pin {name} to a Hub repository and full commit SHA")
            else:
                validate_repo_id(reference.partition("@")[0])
    return assemble_checkpoint(entry.resolve(), tuple(sorted(components.items())), hub)


def link_path(source: Path, target: Path) -> None:
    """A symbolic link where the filesystem allows one (Windows needs Developer Mode), else hard links per file, else copies."""
    try:
        target.symlink_to(source, target_is_directory=source.is_dir())
        return
    except OSError:
        pass
    if source.is_dir():
        target.mkdir()
        for child in source.iterdir():
            link_path(child.resolve(), target / child.name)
    else:
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)


def assemble_checkpoint(entry: Path, components: tuple[tuple[str, str], ...], hub: str = "huggingface") -> Path:
    """One directory per entry and pin set, next to the Hub cache so hard links stay on one volume; Hub snapshots are left as they are."""
    digest = hashlib.sha256(repr((str(entry), components)).encode()).hexdigest()[:16]
    views = hub_cache(hub) / "mini-gpt-sovits-views"
    view = views / digest
    if (view / "config.json").exists():
        return view
    else:
        views.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{digest}-", dir=views))
    link_path(entry / "sovits", staging / "sovits")
    for name, reference in components:
        repo_id, _, revision = reference.partition("@")
        snapshot = download(repo_id, revision, hub, COMPONENT_PATTERNS).absolute()
        if name == "text_to_semantic":
            for filename in ("config.json", "model.safetensors"):
                link_path((snapshot / filename).resolve(), staging / filename)
        else:
            link_path(snapshot, staging / name)
    try:
        staging.rename(view)
    except OSError:
        # note (XXXXRT666): another process finished the same view first.
        shutil.rmtree(staging, ignore_errors=True)
    return view
