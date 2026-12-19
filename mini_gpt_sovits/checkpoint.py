# SPDX-License-Identifier: Apache-2.0
"""Resolve complete GPT-SoVITS directories and Hub entries with pinned components."""

from __future__ import annotations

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

from mini_gpt_sovits.sovits.config import (
    FLOW_MATCHING_VERSIONS,
    SOVITS_VERSIONS,
    SPEAKER_EMBEDDING_VERSIONS,
)

SHARED_COMPONENTS = {"text_to_semantic", "bert", "hubert", "g2pw", "frontend"}
COMPONENT_PATTERNS = ["*.json", "*.safetensors", "*.txt"]


def resolve_snapshot(model_path: str) -> Path:
    """A local directory as it is, else a Hub repository as <repo-id>[@<revision>]."""
    if os.path.isdir(model_path):
        return Path(model_path)
    else:
        repo_id, _, revision = model_path.partition("@")
        return Path(snapshot_download(repo_id, revision=revision or None))


@cache
def resolve_checkpoint(model_path: str) -> Path:
    """Use a complete checkpoint directly or assemble the files pinned by its entry."""
    entry = resolve_snapshot(model_path)
    config = json.loads((entry / "config.json").read_text(encoding="utf-8"))
    if "gpt_sovits_components" not in config:
        return entry
    else:
        components = config["gpt_sovits_components"]

    version = json.loads((entry / "sovits/config.json").read_text(encoding="utf-8"))[
        "version"
    ]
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
            if not isinstance(reference, str) or not re.fullmatch(
                r"[^@]+/[^@]+@[0-9a-f]{40}", reference
            ):
                raise ValueError(f"Pin {name} to a Hub repository and full commit SHA")
            else:
                validate_repo_id(reference.partition("@")[0])
    return assemble_checkpoint(entry.resolve(), tuple(sorted(components.items())))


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


def assemble_checkpoint(entry: Path, components: tuple[tuple[str, str], ...]) -> Path:
    """One directory per entry and pin set, next to the Hub cache so hard links stay on one volume; Hub snapshots are left as they are."""
    digest = hashlib.sha256(repr((str(entry), components)).encode()).hexdigest()[:16]
    views = Path(constants.HF_HUB_CACHE) / "mini-gpt-sovits-views"
    view = views / digest
    if (view / "config.json").exists():
        return view
    else:
        views.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{digest}-", dir=views))
    link_path(entry / "sovits", staging / "sovits")
    for name, reference in components:
        repo_id, _, revision = reference.partition("@")
        snapshot = Path(
            snapshot_download(
                repo_id=repo_id, revision=revision, allow_patterns=COMPONENT_PATTERNS
            )
        ).absolute()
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
