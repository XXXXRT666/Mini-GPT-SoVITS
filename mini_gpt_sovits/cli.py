# SPDX-License-Identifier: Apache-2.0
"""mini-gpt-sovits: the PyTorch server on Linux and Windows, the MLX runtime on macOS."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> None:
    if sys.platform == "darwin":
        from mini_gpt_sovits.native import main as serve
    else:
        from mini_gpt_sovits.server import main as serve
    serve(argv)
