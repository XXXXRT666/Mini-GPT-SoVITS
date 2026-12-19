# SPDX-License-Identifier: Apache-2.0
"""Download every component the released models pin into the ModelScope cache at $MODELSCOPE_CACHE, where run.bat finds them."""

import json
import tempfile
from pathlib import Path

from modelscope_hub import HubApi

from mini_gpt_sovits.checkpoint import COMPONENT_PATTERNS, download
from mini_gpt_sovits.convert import RELEASED_MODELS


pins = set()
with tempfile.TemporaryDirectory() as entries:
    for entry in RELEASED_MODELS.values():
        snapshot = HubApi().download_repo(entry, "model", allow_patterns=["config.json"], cache_dir=Path(entries))
        pins.update(
            json.loads((snapshot / "config.json").read_text(encoding="utf-8"))["gpt_sovits_components"].values()
        )
for pin in sorted(pins):
    repo_id, _, revision = pin.partition("@")
    print(download(repo_id, revision, "modelscope", COMPONENT_PATTERNS), flush=True)
