# SPDX-License-Identifier: Apache-2.0
"""Compile the CUDA kernels while the package is installed or built; everything else is in pyproject.toml.

PyTorch, whose NVRTC does the compiling, is among the build requirements; --no-build-isolation uses the one already installed instead. Kernels that cannot be compiled now are compiled by the server when it needs them.
"""

import logging
import os
import sys
from importlib.util import find_spec
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithKernels(build_py):
    """Compile into the source folder first, from where setuptools takes the cubins as package data."""

    def run(self) -> None:
        if sys.platform == "darwin" or os.environ.get("MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS") == "1":
            pass
        elif find_spec("torch") is None:
            print("the CUDA kernels are not compiled yet: there is no PyTorch in the build environment")
        else:
            self.compile_kernels()
        super().run()

    def compile_kernels(self) -> None:
        # note (XXXXRT666): a PEP 517 build does not put the project on the path.
        sys.path.insert(0, str(Path(__file__).parent))
        from mini_gpt_sovits.cuda_kernels import compiler

        logging.basicConfig(level=logging.INFO, format="%(message)s")
        try:
            compiler.delete_outdated()
            compiler.compile_for_machine()
        except OSError as error:
            # note (XXXXRT666): no NVRTC, as in PyTorch's CPU builds, or no way to download the headers of CUTLASS. The server tries again.
            print(f"the CUDA kernels are not compiled yet: {error}")


setup(cmdclass={"build_py": BuildWithKernels})
