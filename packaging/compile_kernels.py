# SPDX-License-Identifier: Apache-2.0
"""Compile all kernels of mini_gpt_sovits/cuda_kernels/kernels.json for every GPU, and delete the cubins of older sources. setup.py does so only for the GPUs of this machine.

It needs PyTorch for CUDA, whose NVRTC does the compiling, but no GPU. --add ARCHITECTURE FILE WGMMA DEFINE... lists one more variant first.
"""

import argparse
import logging

from mini_gpt_sovits.cuda_kernels.compiler import (
    Variant,
    compile_missing,
    delete_outdated,
    list_variants,
    listed_variants,
)
from mini_gpt_sovits.cuda_kernels.launcher import CUBINS


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add", nargs="+", metavar=("TARGET", "FILE"))
    added = parser.parse_args().add
    if added:
        list_variants([*{*listed_variants(), Variant(added[0], added[1], int(added[2]), tuple(added[3:]))}])
    else:
        pass
    delete_outdated()
    compile_missing(listed_variants())
    print(f"{len(listed_variants())} kernels are in {CUBINS}")


if __name__ == "__main__":
    main()
