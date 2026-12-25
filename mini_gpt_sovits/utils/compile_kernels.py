# SPDX-License-Identifier: Apache-2.0
"""Compile .cu files with the NVRTC that comes with PyTorch. The server compiles the kernels of its GPU the first time it needs them and keeps them in cubin/; packaging/compile_kernels.py does so ahead of time for every GPU."""

from __future__ import annotations

import ctypes
import functools
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from mini_gpt_sovits.utils.cuda_kernels import CUBINS, TARGETS, Target, cubin_path, module_source


VARIANTS = CUBINS / "kernels.json"
OPTIONS = ("-std=c++17", "--use_fast_math", "-diag-suppress=177")
logger = logging.getLogger(__name__)


@dataclass(frozen=True, order=True)
class Variant:
    """One compiled kernel file: the architecture of its Target and what Kernel is given."""

    target: str
    file: str
    wgmma: int
    defines: tuple[str, ...]

    @property
    def path(self) -> Path:
        return cubin_path(self.build, self.file, self.wgmma, self.defines)

    @property
    def build(self) -> Target:
        return next(target for target in TARGETS.values() if target.architecture == self.target)


def listed_variants() -> list[Variant]:
    """What kernels.json lists: the variants that the released models use, so that they can be compiled together."""
    return [
        Variant(**(each | {"defines": tuple(each["defines"])}))
        for each in json.loads(VARIANTS.read_text(encoding="utf-8"))
    ]


def list_variants(variants: list[Variant]) -> None:
    lines = ",\n".join("  " + json.dumps(asdict(variant)) for variant in sorted(variants))
    VARIANTS.write_text(f"[\n{lines}\n]\n", encoding="utf-8")


@functools.cache
def load_nvrtc() -> ctypes.CDLL:
    packages = Path(torch.__file__).parents[1]
    names = ("nvidia/**/libnvrtc.so.*", "torch/lib/libnvrtc*.so*", "torch/lib/nvrtc64*.dll")
    libraries = (path for name in names for path in packages.glob(name) if "builtins" not in path.name)
    library = next(libraries, None)
    if library is None:
        raise FileNotFoundError(f"no NVRTC next to PyTorch in {packages}; it comes with PyTorch's CUDA builds")
    else:
        return ctypes.CDLL(str(library))


def compile_variant(variant: Variant, path: Path | None = None) -> None:
    """Write the cubin to path, by default where the loader looks for it."""
    nvrtc, target, path = load_nvrtc(), variant.build, path or variant.path
    program, size = ctypes.c_void_p(), ctypes.c_size_t()
    source = module_source(variant.file, variant.wgmma).encode()
    if nvrtc.nvrtcCreateProgram(ctypes.byref(program), source, variant.file.encode(), 0, None, None):
        raise RuntimeError(f"NVRTC cannot read {variant.file}")
    else:
        macros = (f"DEPENDENT={int(target.dependent)}", *variant.defines)
        flags = (f"--gpu-architecture={target.architecture}", *OPTIONS, *(f"-D{macro}" for macro in macros))
        options = [flag.encode() for flag in flags]
    failed = nvrtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
    nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
    log = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetProgramLog(program, log)
    # note (XXXXRT666): the assembler only advises that it made every wgmma wait for the one before, which halves the speed of a kernel.
    if failed or b"serialized" in log.value:
        raise RuntimeError(f"{variant}: {log.value.decode()[:4000]}")
    else:
        nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size))
    cubin = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetCUBIN(program, cubin)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
    # note (XXXXRT666): renamed into place, as another server may be starting from the same folder.
    unfinished = path.with_suffix(f".{os.getpid()}")
    unfinished.write_bytes(cubin.raw)
    unfinished.replace(path)


def compile_missing(variants: list[Variant]) -> None:
    missing = [variant for variant in variants if not variant.path.exists()]
    if not missing:
        return
    else:
        logger.info("Compiling %d CUDA kernels into %s; later starts reuse them", len(missing), CUBINS)
    start = time.perf_counter()
    with ThreadPoolExecutor() as pool:
        list(pool.map(compile_variant, missing))
    logger.info("Compiled %d CUDA kernels in %.1f s", len(missing), time.perf_counter() - start)


def compile_file(wanted: Variant) -> None:
    """The wanted variant and, since they will be needed next, all listed ones of the same file for the same GPUs."""
    alike = [variant for variant in listed_variants() if (variant.target, variant.file) == (wanted.target, wanted.file)]
    compile_missing(sorted({wanted, *alike}))
