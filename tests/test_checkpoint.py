# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path

import pytest

from mini_gpt_sovits import checkpoint
from mini_gpt_sovits.checkpoint import link_path


def make_source(root: Path) -> Path:
    source = root / "component"
    (source / "nested").mkdir(parents=True)
    (source / "model.safetensors").write_bytes(b"weights")
    (source / "nested" / "config.json").write_text("{}")
    return source


def read_tree(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def test_link_path_prefers_a_symlink(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    target = tmp_path / "view"
    try:
        link_path(source, target)
    except NotImplementedError:
        pytest.skip("no symlinks here")
    assert read_tree(target) == read_tree(source)


def test_link_path_falls_back_to_hard_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(self: Path, *args: object, **kwargs: object) -> None:
        raise OSError("symlinks need Developer Mode")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    source = make_source(tmp_path)
    target = tmp_path / "view"
    link_path(source, target)
    assert not target.is_symlink()
    assert read_tree(target) == read_tree(source)
    assert os.stat(target / "model.safetensors").st_ino == os.stat(source / "model.safetensors").st_ino


def test_link_path_falls_back_to_copies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError("not allowed")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    monkeypatch.setattr(os, "link", refuse)
    monkeypatch.setattr(Path, "hardlink_to", refuse)
    source = make_source(tmp_path)
    target = tmp_path / "view"
    link_path(source, target)
    assert read_tree(target) == read_tree(source)


def test_modelscope_finds_a_hugging_face_commit_by_its_mirror_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    class Hub:
        def download_repo(self, repo_id: str, repo_type: str, **options: object) -> Path:
            calls.append((repo_id, options["revision"], options["allow_patterns"]))
            return tmp_path

    monkeypatch.setattr(checkpoint, "HubApi", Hub)
    commit = "0123456789abcdef" * 2 + "01234567"
    assert checkpoint.download("owner/bert", commit, "modelscope", ["*.json"]) == tmp_path
    assert checkpoint.download("owner/entry", "v1", "modelscope") == tmp_path
    assert calls == [("owner/bert", "hf-" + commit, ["*.json"]), ("owner/entry", "v1", None)]
