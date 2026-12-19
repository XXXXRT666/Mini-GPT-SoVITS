# SPDX-License-Identifier: Apache-2.0
"""Apple Silicon: the same speech endpoint served by the MLX runtime that native/build.sh builds."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download

from mini_gpt_sovits import webui
from mini_gpt_sovits.checkpoint import COMPONENT_PATTERNS, resolve_snapshot


SERVER_ENV = "MINI_GPT_SOVITS_NATIVE_SERVER"
DEFAULT_SERVER = Path(__file__).resolve().parents[1] / "native" / "out" / "bin" / "gpt_sovits_server"


def native_server(explicit: str | None) -> Path:
    """The --native-server path, else $MINI_GPT_SOVITS_NATIVE_SERVER, else native/out of this checkout."""
    server = Path(explicit or os.environ.get(SERVER_ENV) or DEFAULT_SERVER)
    if not os.access(server, os.X_OK):
        raise SystemExit(f"{server} is not an executable; build it with native/build.sh or pass --native-server")
    else:
        return server


def model_directory(model_path: str) -> Path:
    """A local directory as it is; a Hub entry is downloaded with the components it pins, which the server finds in the same Hub cache."""
    if os.path.isdir(model_path):
        return Path(model_path)
    else:
        entry = resolve_snapshot(model_path)
    config = json.loads((entry / "config.json").read_text(encoding="utf-8"))
    for reference in config.get("gpt_sovits_components", {}).values():
        repo_id, _, revision = reference.partition("@")
        snapshot_download(repo_id, revision=revision, allow_patterns=COMPONENT_PATTERNS)
    return entry


def server_arguments(args: argparse.Namespace, directory: Path) -> list[str]:
    arguments = ["--model-path", str(directory), "--host", args.host, "--port", str(args.port)]
    for flag in (
        "model_name",
        "max_queued_requests",
        "request_timeout_s",
        "allowed_local_media_path",
        "max_semantic_batch",
        "max_decode_batch",
        "semantic_bits",
    ):
        value = getattr(args, flag)
        if value is not None:
            arguments += ["--" + flag.replace("_", "-"), str(value)]
        else:
            pass
    if args.full_precision:
        arguments.append("--full-precision")
    else:
        pass
    if args.webui:
        arguments += ["--web-ui", str(webui.PAGE)]
    else:
        pass
    return arguments


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mini-gpt-sovits", description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        help="a Hub repository such as XXXXRT/GPT-SoVITS-v2ProPlus, or a local checkpoint directory",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--native-server", help="the gpt_sovits_server binary; native/out/bin/gpt_sovits_server by default"
    )
    parser.add_argument("--model-name", help="refuse requests whose model field names another model")
    parser.add_argument(
        "--max-queued-requests", type=int, help="requests that may wait behind the running one (2); the rest get 503"
    )
    parser.add_argument(
        "--request-timeout-s", type=float, help="cancel a request not done this long after it arrives (600)"
    )
    parser.add_argument(
        "--allowed-local-media-path",
        help="the directory ref_audio paths may name; without it ref_audio must be a data URI or base64",
    )
    parser.add_argument("--max-semantic-batch", type=int, help="sentences generated together")
    parser.add_argument("--max-decode-batch", type=int, help="sentences decoded to audio together")
    parser.add_argument(
        "--semantic-bits", type=int, choices=(6, 16), help="text-to-semantic weights in 6 bits (the default) or float16"
    )
    parser.add_argument("--full-precision", action="store_true", help="compute everything in float32")
    parser.add_argument("--webui", action="store_true", help="serve a page for trying the model at /")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    server = native_server(args.native_server)
    os.execv(server, [str(server), *server_arguments(args, model_directory(args.model))])
