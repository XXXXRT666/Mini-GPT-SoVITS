# SPDX-License-Identifier: Apache-2.0
"""Provide all kernels of mini_gpt_sovits/cuda_kernels/kernels.json for every GPU, and delete the cubins of older sources.

Those that the release lacks are compiled, which needs PyTorch for CUDA but no GPU. --add ARCHITECTURE FILE WGMMA DEFINE... lists one more variant first. --archive FOLDER packs all of them for a release, which .github/workflows/kernels.yml does after every push that changes a kernel.
"""

import argparse
import io
import logging
import tarfile
from pathlib import Path

from mini_gpt_sovits.cuda_kernels.compiler import (
    Variant,
    delete_outdated,
    list_variants,
    listed_variants,
    provide,
    release_tag,
)
from mini_gpt_sovits.cuda_kernels.launcher import CUBINS


REPOSITORY = Path(__file__).resolve().parents[1]
LICENCES = ("LICENSE", "NOTICE", "packaging/LICENSE.CUTLASS")


def write_archive(folder: Path) -> Path:
    """The same kernels give the same bytes: sorted, without times or owners."""
    paths = [*(REPOSITORY / name for name in LICENCES), *sorted(variant.path for variant in listed_variants())]
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{release_tag()}.tar.xz"
    with tarfile.open(archive, "w:xz") as bundle:
        for path in paths:
            content = path.read_bytes()
            member = tarfile.TarInfo(path.name)
            member.size = len(content)
            bundle.addfile(member, io.BytesIO(content))
    return archive


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--add", nargs="+", metavar=("TARGET", "FILE"))
    parser.add_argument("--archive", type=Path, metavar="FOLDER")
    args = parser.parse_args()
    if args.add:
        architecture, file, wgmma, *defines = args.add
        list_variants([*{*listed_variants(), Variant(architecture, file, int(wgmma), tuple(defines))}])
    else:
        pass
    delete_outdated()
    provide(listed_variants())
    print(f"{len(listed_variants())} kernels are in {CUBINS}")
    if args.archive:
        print(f"packed into {write_archive(args.archive)}")
    else:
        pass


if __name__ == "__main__":
    main()
