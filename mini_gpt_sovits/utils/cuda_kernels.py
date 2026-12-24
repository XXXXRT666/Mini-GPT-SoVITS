# SPDX-License-Identifier: Apache-2.0
"""CUDA C++ kernels (.cu), compiled ahead of time into cubin/ and launched on the current stream with programmatic dependent launch."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import sys
from pathlib import Path

import torch

from mini_gpt_sovits.platform import current_platform


MAX_DYNAMIC_SHARED_BYTES = 8  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
PROGRAMMATIC_STREAM_SERIALIZATION = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
HOPPER = (9, 0)
PACKAGE = Path(__file__).parents[1]
NULL = ctypes.c_void_p(0)


class LaunchAttribute(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_int), ("value", ctypes.c_int), ("rest", ctypes.c_char * 60)]


class LaunchConfig(ctypes.Structure):
    _fields_ = [
        ("grid", ctypes.c_uint * 3),
        ("block", ctypes.c_uint * 3),
        ("shared_bytes", ctypes.c_uint),
        ("stream", ctypes.c_void_p),
        ("attributes", ctypes.POINTER(LaunchAttribute)),
        ("attribute_count", ctypes.c_uint),
    ]


@functools.cache
def cuda_driver() -> ctypes.CDLL:
    return ctypes.CDLL("libcuda.so.1")


@functools.cache
def launcher() -> ctypes.PyDLL:
    """The driver, called without giving up the GIL: a launch takes a few microseconds, but winning the GIL back from another busy thread can take milliseconds."""
    return ctypes.PyDLL("libcuda.so.1")


def supports_dependent_kernels(device: torch.device) -> bool:
    """The .cu kernels are written for and measured on Hopper (SM90) under Linux; every other GPU keeps the PyTorch and Triton paths. MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS=1 turns them off."""
    return (
        device.type == "cuda"
        and sys.platform == "linux"
        and os.environ.get("MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS") != "1"
        and current_platform.has_triton()
        and torch.cuda.get_device_capability(device) == HOPPER
    )


def check(status: int, what: str) -> None:
    if status:
        raise RuntimeError(f"CUDA driver error {status} in {what}")
    else:
        pass


@functools.cache
def read_source(file: str) -> str:
    return (PACKAGE / file).read_text(encoding="utf-8")


def wgmma_source(channels: int) -> str:
    """wgmma.cu and the multiply of 64 frames by `channels` outputs, both operands in shared memory."""
    count = channels // 2
    registers = ", ".join(f"%{index}" for index in range(count))
    outputs = ", ".join(f'"+f"(d[{index}])' for index in range(count))
    return read_source("sovits/wgmma.cu") + (
        f"D void wgmma(float* d, u64 a, u64 b) {{\n"
        f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{channels}k16.f32.f16.f16 {{{registers}}}, '
        f'%{count}, %{count + 1}, 1, 1, 1, 0, 0;" : {outputs} : "l"(a), "l"(b));\n}}\n'
    )


def module_source(file: str, wgmma: int) -> str:
    """The translation unit of a .cu file: prelude.cu, the wgmma of that many channels if any, then the file."""
    # note (XXXXRT666): #line makes the compiler report positions in the file itself.
    parts = (
        read_source("utils/prelude.cu"),
        wgmma_source(wgmma) if wgmma else "",
        f'#line 1 "{file}"',
        read_source(file),
    )
    return "\n".join(parts)


def cubin_path(file: str, wgmma: int, defines: tuple[str, ...]) -> Path:
    """Where a compiled variant lives. The name covers the source, so an edited .cu never runs an old cubin."""
    digest = hashlib.sha256("\0".join((module_source(file, wgmma), *defines)).encode()).hexdigest()
    return PACKAGE / "cubin" / f"{Path(file).stem}-{digest[:12]}.cubin"


@functools.cache
def load_module(file: str, wgmma: int, defines: tuple[str, ...]) -> tuple[ctypes.c_void_p, bytes]:
    """The cubin is returned to keep it alive: not every driver copies its name table."""
    path = cubin_path(file, wgmma, defines)
    if not path.exists():
        variant = " ".join((file, str(wgmma), *defines))
        raise FileNotFoundError(
            f"{path.name} is missing; run python packaging/compile_kernels.py --add {variant}, "
            "or set MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS=1"
        )
    else:
        cubin = path.read_bytes()
    module = ctypes.c_void_p()
    check(cuda_driver().cuModuleLoadData(ctypes.byref(module), cubin), path.name)
    return module, cubin


class Kernel:
    """The kernel `name` of a .cu file, given relative to the package, for one set of macros. wgmma is the number of output channels of its asynchronous multiplies."""

    def __init__(self, file: str, name: str, *defines: str, threads: int = 256, wgmma: int = 0) -> None:
        driver = cuda_driver()
        self.name, self.threads = name, threads
        self.module, self.cubin = load_module(file, wgmma, defines)
        self.function = ctypes.c_void_p()
        check(driver.cuModuleGetFunction(ctypes.byref(self.function), self.module, name.encode()), name)
        address, size, shared = ctypes.c_uint64(), ctypes.c_size_t(), ctypes.c_int()
        symbol = f"{name}_shared".encode()
        check(driver.cuModuleGetGlobal_v2(ctypes.byref(address), ctypes.byref(size), self.module, symbol), name)
        check(driver.cuMemcpyDtoH_v2(ctypes.byref(shared), address, size), name)
        self.shared_bytes = shared.value
        if self.shared_bytes:
            check(driver.cuFuncSetAttribute(self.function, MAX_DYNAMIC_SHARED_BYTES, self.shared_bytes), name)
        else:
            pass

    def __call__(self, grid: tuple[int, ...], *arguments: torch.Tensor | ctypes.c_void_p | int | float) -> None:
        """Launch grid blocks. A tensor is passed as the address of its first element."""
        values: list[ctypes.c_void_p | ctypes.c_float | ctypes.c_int] = []
        for argument in arguments:
            if isinstance(argument, torch.Tensor):
                values.append(ctypes.c_void_p(argument.data_ptr()))
            elif isinstance(argument, ctypes.c_void_p):
                values.append(argument)
            elif isinstance(argument, float):
                values.append(ctypes.c_float(argument))
            else:
                values.append(ctypes.c_int(argument))
        pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(value) for value in values))
        attribute = LaunchAttribute(PROGRAMMATIC_STREAM_SERIALIZATION, 0, 1)
        config = LaunchConfig(
            (ctypes.c_uint * 3)(*(*grid, 1, 1)[:3]),
            (ctypes.c_uint * 3)(self.threads, 1, 1),
            self.shared_bytes,
            torch.cuda.current_stream().cuda_stream,
            ctypes.pointer(attribute),
            1,
        )
        check(launcher().cuLaunchKernelEx(ctypes.byref(config), self.function, pointers, None), self.name)
