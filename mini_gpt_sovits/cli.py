# SPDX-License-Identifier: Apache-2.0
"""mini-gpt-sovits: the PyTorch server on Linux and Windows, the MLX runtime on macOS; mini-gpt-sovits convert turns your own weights into a checkpoint directory."""

from __future__ import annotations

import sys

lazy from mini_gpt_sovits import convert, native, server


def main(argv: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if argv is None else argv
    if arguments[:1] == ["convert"]:
        convert.main(arguments[1:])
    elif sys.platform == "darwin":
        native.main(arguments)
    else:
        server.main(arguments)
