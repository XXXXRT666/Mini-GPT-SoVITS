# SPDX-License-Identifier: Apache-2.0
"""mini-gpt-sovits: the PyTorch server on Linux and Windows, the MLX runtime on macOS."""

from __future__ import annotations

import sys

lazy from mini_gpt_sovits import native, server


def main(argv: list[str] | None = None) -> None:
    if sys.platform == "darwin":
        native.main(argv)
    else:
        server.main(argv)
