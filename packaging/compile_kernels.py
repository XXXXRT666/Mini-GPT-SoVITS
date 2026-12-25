# SPDX-License-Identifier: Apache-2.0
"""Compile all kernels of mini_gpt_sovits/cubin/kernels.json for every GPU, and delete the cubins of older sources. Without this the server compiles the ones of its own GPU when it first starts.

It needs PyTorch for CUDA, whose NVRTC does the compiling, but no GPU. --add ARCHITECTURE FILE WGMMA DEFINE... lists one more variant first.
"""

import argparse
import logging

from mini_gpt_sovits.utils.compile_kernels import Variant, compile_missing, list_variants, listed_variants
from mini_gpt_sovits.utils.cuda_kernels import CUBINS


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add", nargs="+", metavar=("TARGET", "FILE"))
    added = parser.parse_args().add
    variants = listed_variants()
    if added:
        variants = sorted({*variants, Variant(added[0], added[1], int(added[2]), tuple(added[3:]))})
        list_variants(variants)
    else:
        pass
    compile_missing(variants)
    current = {variant.path for variant in variants}
    for path in CUBINS.glob("*.cubin"):
        if path not in current:
            path.unlink()
        else:
            pass
    print(f"{len(current)} kernels are in {CUBINS}")


if __name__ == "__main__":
    main()
