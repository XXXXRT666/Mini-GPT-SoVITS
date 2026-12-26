# SPDX-License-Identifier: Apache-2.0
"""Compile CUDA C++ with NVRTC. compiler.py runs this file as a program of its own, several at a time, so it needs only the standard library."""

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import NamedTuple


def write_whole(path: Path, content: bytes) -> None:
    """Rename a finished file into place, as another server may be starting from the same folder."""
    unfinished = path.with_suffix(f".{os.getpid()}")
    unfinished.write_bytes(content)
    unfinished.replace(path)


class Job(NamedTuple):
    name: str
    source: str
    options: list[str]
    path: str


def compile_source(library: str, job: Job) -> None:
    """Write the cubin of the job to its path."""
    nvrtc = ctypes.CDLL(library)
    program, size = ctypes.c_void_p(), ctypes.c_size_t()
    if nvrtc.nvrtcCreateProgram(ctypes.byref(program), job.source.encode(), b"kernel.cu", 0, None, None):
        raise RuntimeError(f"NVRTC cannot read {job.name}")
    else:
        options = [option.encode() for option in job.options]
    failed = nvrtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options))
    nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
    log = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetProgramLog(program, log)
    # note (XXXXRT666): the assembler only advises that it made every wgmma wait for the one before, which halves the speed of a kernel.
    if failed or b"serialized" in log.value:
        raise RuntimeError(f"{job.name}: {log.value.decode()[:4000]}")
    else:
        nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size))
    cubin = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetCUBIN(program, cubin)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
    write_whole(Path(job.path), cubin.raw)


if __name__ == "__main__":
    for each in json.load(sys.stdin):
        compile_source(sys.argv[1], Job(*each))
