# SPDX-License-Identifier: Apache-2.0
import json
import sys

import pytest

from mini_gpt_sovits import cli, convert, native


def test_only_given_flags_reach_the_server(tmp_path):
    args = native.parser().parse_args(
        ["--model", "m", "--port", "9000", "--max-queued-requests", "0", "--semantic-bits", "16", "--full-precision"]
    )
    assert native.server_arguments(args, tmp_path) == [
        "--model-path",
        str(tmp_path),
        "--host",
        "127.0.0.1",
        "--port",
        "9000",
        "--max-queued-requests",
        "0",
        "--semantic-bits",
        "16",
        "--full-precision",
    ]


def test_a_local_directory_is_served_as_it_is(tmp_path):
    assert native.model_directory(str(tmp_path)) == tmp_path


def test_a_hub_entry_downloads_the_components_it_pins(tmp_path, monkeypatch):
    revision = "0" * 40
    (tmp_path / "config.json").write_text(json.dumps({"gpt_sovits_components": {"bert": f"owner/bert@{revision}"}}))
    monkeypatch.setattr(native, "resolve_snapshot", lambda model: tmp_path)
    downloads = []
    monkeypatch.setattr(
        native, "snapshot_download", lambda repo_id, revision, allow_patterns: downloads.append((repo_id, revision))
    )
    assert native.model_directory("owner/entry") == tmp_path
    assert downloads == [("owner/bert", revision)]


def test_a_missing_server_points_at_the_build_script(tmp_path, monkeypatch):
    monkeypatch.delenv(native.SERVER_ENV, raising=False)
    with pytest.raises(SystemExit, match="native/build.sh"):
        native.native_server(str(tmp_path / "gpt_sovits_server"))


def test_main_replaces_itself_with_the_server(tmp_path, monkeypatch):
    server = tmp_path / "gpt_sovits_server"
    server.write_text("")
    server.chmod(0o755)
    monkeypatch.setenv(native.SERVER_ENV, str(server))
    calls = []
    monkeypatch.setattr(native.os, "execv", lambda path, argv: calls.append((path, argv)))
    native.main(["--model", str(tmp_path)])
    assert calls == [(server, [str(server), "--model-path", str(tmp_path), "--host", "127.0.0.1", "--port", "8000"])]


def test_macos_serves_with_the_native_runtime(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    calls: list[list[str]] = []
    monkeypatch.setattr(native, "main", calls.append)
    cli.main(["--model", "m"])
    assert calls == [["--model", "m"]]


def test_webui_hands_the_packaged_page_to_the_server(tmp_path):
    args = native.parser().parse_args(["--model", "m", "--webui"])
    arguments = native.server_arguments(args, tmp_path)
    page = arguments[arguments.index("--web-ui") + 1]
    assert open(page, encoding="utf-8").read().startswith("<!DOCTYPE html>")


def test_convert_is_a_subcommand(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(convert, "main", calls.append)
    cli.main(["convert", "--sovits", "voice.pth", "--output", "voice"])
    assert calls == [["--sovits", "voice.pth", "--output", "voice"]]
