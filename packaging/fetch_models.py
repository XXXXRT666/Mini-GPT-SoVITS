# SPDX-License-Identifier: Apache-2.0
"""Download every component the released models pin from Hugging Face into the ModelScope cache at $MODELSCOPE_CACHE.

The files go where ModelScope's client keeps its copy of the mirror, so run.bat, which downloads from ModelScope, uses them as they are.
"""

import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from modelscope_hub import get_cache_root

from mini_gpt_sovits.checkpoint import COMPONENT_PATTERNS, MODELSCOPE_TAG_PREFIX, download
from mini_gpt_sovits.convert import RELEASED_MODELS


def files(directory: Path) -> dict[Path, int]:
    return {path: path.stat().st_mtime_ns for path in directory.rglob("*") if path.is_file()}


pins = set()
for entry in RELEASED_MODELS.values():
    config = Path(hf_hub_download(entry, "config.json"))
    pins.update(json.loads(config.read_text(encoding="utf-8"))["gpt_sovits_components"].values())
for pin in sorted(pins):
    repo_id, _, revision = pin.partition("@")
    snapshots = get_cache_root() / "models" / repo_id.replace("/", "--") / "snapshots"
    target = snapshots / (MODELSCOPE_TAG_PREFIX + revision)
    snapshot_download(repo_id, revision=revision, allow_patterns=COMPONENT_PATTERNS, local_dir=target)
    shutil.rmtree(target / ".cache", ignore_errors=True)
    # note (XXXXRT666): ModelScope's client checks each file's size and SHA-256 against the mirror; it must take all of them and download nothing.
    downloaded = files(target)
    assert download(repo_id, revision, "modelscope", COMPONENT_PATTERNS) == target, target
    assert files(target) == downloaded, f"ModelScope replaced files of {pin}"
    print(f"{pin}: {len(downloaded)} files in {target}", flush=True)
