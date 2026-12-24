# SPDX-License-Identifier: Apache-2.0
"""Compile the variants listed in mini_gpt_sovits/cubin/kernels.json whose .cu sources changed, and delete the cubins they replace.

Run it after editing a .cu file. It needs PyTorch for CUDA, whose NVRTC does the compiling, but no GPU. --add FILE WGMMA DEFINE... lists one more variant first.
"""

import argparse
import ctypes
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from mini_gpt_sovits.utils.cuda_kernels import PACKAGE, cubin_path, module_source


VARIANTS = PACKAGE / "cubin" / "kernels.json"
OPTIONS = ("--gpu-architecture=sm_90a", "-std=c++17", "--use_fast_math", "-diag-suppress=177")


def load_nvrtc() -> ctypes.CDLL:
    root = Path(torch.__file__).parent
    paths = (*root.parent.glob("nvidia/**/libnvrtc.so.*"), *root.glob("lib/libnvrtc*.so*"))
    return ctypes.CDLL(str(next(path for path in paths if "builtins" not in path.name)))


def compile_variant(nvrtc: ctypes.CDLL, variant: dict) -> None:
    file, wgmma, defines = variant["file"], variant["wgmma"], tuple(variant["defines"])
    path = cubin_path(file, wgmma, defines)
    if path.exists():
        return
    else:
        program, size = ctypes.c_void_p(), ctypes.c_size_t()
    source = module_source(file, wgmma).encode()
    if nvrtc.nvrtcCreateProgram(ctypes.byref(program), source, file.encode(), 0, None, None):
        raise RuntimeError(f"NVRTC cannot read {file}")
    else:
        options = [option.encode() for option in (*OPTIONS, *(f"-D{define}" for define in defines))]
    if nvrtc.nvrtcCompileProgram(program, len(options), (ctypes.c_char_p * len(options))(*options)):
        nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(program, log)
        raise RuntimeError(f"{file} with {defines}: {log.value.decode()[:4000]}")
    else:
        nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size))
    cubin = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetCUBIN(program, cubin)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(program))
    path.write_bytes(cubin.raw)
    print(path.name, size.value, file, *defines, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add", nargs="+", metavar=("FILE", "WGMMA"))
    added = parser.parse_args().add
    variants = json.loads(VARIANTS.read_text(encoding="utf-8")) if VARIANTS.exists() else []
    if added:
        variant = {"file": added[0], "wgmma": int(added[1]), "defines": added[2:]}
        if variant not in variants:
            variants.append(variant)
        else:
            pass
        variants.sort(key=lambda each: (each["file"], each["wgmma"], each["defines"]))
    else:
        pass
    VARIANTS.parent.mkdir(exist_ok=True)
    nvrtc = load_nvrtc()
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda variant: compile_variant(nvrtc, variant), variants))
    lines = ",\n".join("  " + json.dumps(variant) for variant in variants)
    VARIANTS.write_text(f"[\n{lines}\n]\n", encoding="utf-8")
    current = {cubin_path(each["file"], each["wgmma"], tuple(each["defines"])) for each in variants}
    for path in VARIANTS.parent.glob("*.cubin"):
        if path not in current:
            path.unlink()
        else:
            pass


if __name__ == "__main__":
    main()
