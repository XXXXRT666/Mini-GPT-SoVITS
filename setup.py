# SPDX-License-Identifier: Apache-2.0
"""Put the compiled CUDA kernels into the package while it is installed or built; everything else is in pyproject.toml.

They are downloaded from the release on GitHub. What it lacks, such as kernels whose source was edited, is compiled if there is PyTorch to do it with, which takes --no-build-isolation; otherwise the server compiles it when it needs it.
"""

import logging
import os
import sys
from importlib.util import find_spec
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithKernels(build_py):
    """Fill the source folder first, from where setuptools takes the cubins as package data."""

    def run(self) -> None:
        if sys.platform == "darwin" or os.environ.get("MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS") == "1":
            pass
        else:
            self.provide_kernels()
        super().run()

    def provide_kernels(self) -> None:
        # note (XXXXRT666): a PEP 517 build does not put the project on the path.
        sys.path.insert(0, str(Path(__file__).parent))
        from mini_gpt_sovits.cuda_kernels import compiler

        logging.basicConfig(level=logging.INFO, format="%(message)s")
        compiler.delete_outdated()
        try:
            if find_spec("torch") is None:
                compiler.download_missing(compiler.listed_variants())
            else:
                compiler.provide_for_machine()
        except OSError as error:
            # note (XXXXRT666): no NVRTC, as in PyTorch's CPU builds, or no way to download the headers of CUTLASS. The server tries again.
            print(f"the CUDA kernels are not compiled yet: {error}")


setup(cmdclass={"build_py": BuildWithKernels})
