# SPDX-License-Identifier: Apache-2.0
"""The CUDA C++ kernels (.cu) of this folder, compiled once into cubin/ and launched on the current stream, with programmatic dependent launch where the GPU has it."""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

lazy import torch

lazy from mini_gpt_sovits.cuda_kernels import compiler
lazy from mini_gpt_sovits.platform import current_platform


MAX_THREADS_PER_BLOCK = 0  # CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
MAX_DYNAMIC_SHARED_BYTES = 8  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
PROGRAMMATIC_STREAM_SERIALIZATION = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
DRIVER = "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
KERNELS = Path(__file__).parent
CUBINS = KERNELS / "cubin"
NULL = ctypes.c_void_p(0)
SHARED_SOURCES = {name: ("strips.cu",) for name in ("conv.cu", "resblock.cu", "dit.cu")}


@dataclass(frozen=True)
class Target:
    """What one build of the kernels may use."""

    architecture: str
    """The oldest GPU it runs on; the later ones of the same major version run it too."""
    dependent: bool
    """Programmatic dependent launch."""
    wgmma: bool
    """Asynchronous matrix multiplies and the TMA copies that feed them."""
    large_shared: bool
    """More than 200 KB of shared memory for a block instead of about 100."""
    fp8: bool = True
    """Matrix multiplies in E4M3."""


# note (XXXXRT666): by the oldest compute capability: Ampere (30 series), Ada (40 series), Hopper, Blackwell (B200), Blackwell (50 series)
TARGETS = {
    (8, 0): Target("sm_80", dependent=False, wgmma=False, large_shared=False, fp8=False),
    (8, 9): Target("sm_89", dependent=False, wgmma=False, large_shared=False),
    (9, 0): Target("sm_90a", dependent=True, wgmma=True, large_shared=True),
    (10, 0): Target("sm_100", dependent=True, wgmma=False, large_shared=True),
    (12, 0): Target("sm_120", dependent=True, wgmma=False, large_shared=False),
}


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
    return ctypes.CDLL(DRIVER)


@functools.cache
def launcher() -> ctypes.PyDLL:
    """The driver, called without giving up the GIL: a launch takes a few microseconds, but winning the GIL back from another busy thread can take milliseconds."""
    return ctypes.PyDLL(DRIVER)


def find_target(capability: tuple[int, int]) -> Target | None:
    """The newest build that a GPU of this compute capability runs, if any."""
    major, minor = capability
    return next((TARGETS[major, oldest] for oldest in range(minor, -1, -1) if (major, oldest) in TARGETS), None)


@functools.cache
def kernel_target(device: torch.device | None = None) -> Target:
    """The build that the device, by default the current one, runs."""
    target = find_target(torch.cuda.get_device_capability(device))
    if target is None:
        raise RuntimeError(f"no CUDA kernels for {torch.cuda.get_device_name(device)}")
    else:
        return target


@functools.cache
def processor_count(device: torch.device | None = None) -> int:
    """The SMs of the device, by default the current one. Launches are cut into blocks so that each SM has one."""
    return torch.cuda.get_device_properties(device).multi_processor_count


def supports_cuda_kernels(device: torch.device) -> bool:
    """Whether the .cu kernels run on this device; without them the PyTorch and Triton paths do the work. MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS=1 turns them off."""
    return (
        device.type == "cuda"
        and os.environ.get("MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS") != "1"
        and current_platform.has_triton()
        and find_target(torch.cuda.get_device_capability(device)) is not None
    )


def check(status: int, what: str) -> None:
    if status:
        raise RuntimeError(f"CUDA driver error {status} in {what}")
    else:
        pass


@functools.cache
def read_source(file: str) -> str:
    return (KERNELS / file).read_text(encoding="utf-8")


def module_source(target: Target, file: str, wgmma: int, defines: tuple[str, ...]) -> str:
    """The translation unit of a .cu file: prelude.cu, wgmma.cu for multiplies of that many channels if any, what it shares with others, then the file."""
    # note (XXXXRT666): NVRTC keeps what comes before nv_hdrstop for the next kernels, as the headers take seconds to read. The macros of a variant follow them, since template parameters there have names like C. #line makes the compiler report positions in the file itself.
    macros = (macro.replace("=", " ", 1) for macro in (f"DEPENDENT={int(target.dependent)}", *defines))
    parts = (
        '#include "prelude.cu"',
        "#pragma nv_hdrstop",
        f"#define WGMMA {wgmma}",
        read_source("wgmma.cu") if wgmma else "",
        *map(read_source, SHARED_SOURCES.get(file, ())),
        *(f"#define {macro}" for macro in macros),
        f'#line 1 "{file}"',
        read_source(file),
    )
    return "\n".join(parts)


def cubin_path(target: Target, file: str, wgmma: int, defines: tuple[str, ...]) -> Path:
    """Where a compiled variant lives. The name covers the source, so an edited .cu never runs an old cubin."""
    parts = target.architecture, read_source("prelude.cu"), module_source(target, file, wgmma, defines)
    digest = hashlib.sha256("\0".join(parts).encode()).hexdigest()
    return CUBINS / f"{Path(file).stem}-{target.architecture}-{digest[:12]}.cubin"


def load_cubin(path: Path) -> tuple[ctypes.c_void_p, bytes]:
    """The cubin is returned to keep it alive: not every driver copies its name table."""
    module, cubin = ctypes.c_void_p(), path.read_bytes()
    check(cuda_driver().cuModuleLoadData(ctypes.byref(module), cubin), path.name)
    return module, cubin


@functools.cache
def load_module(target: Target, file: str, wgmma: int, defines: tuple[str, ...]) -> tuple[ctypes.c_void_p, bytes]:
    path = cubin_path(target, file, wgmma, defines)
    if not path.exists():
        compiler.compile_file(compiler.Variant(target.architecture, file, wgmma, defines))
    else:
        pass
    return load_cubin(path)


class Kernel:
    """The kernel `name` of a .cu file for one set of macros. wgmma is the number of output channels of its asynchronous multiplies."""

    def __init__(self, file: str, name: str, *defines: str, threads: int = 256, wgmma: int = 0) -> None:
        driver = cuda_driver()
        self.name, self.threads = name, threads
        target = kernel_target()
        # note (XXXXRT666): the vocoder does without dependent launch. Its next blocks would hold their place on the SMs while they wait, which costs up to 9% of the throughput when tokens are decoded at the same time.
        self.dependent = int(target.dependent and "wait_on_dependent_grids();" in read_source(file))
        self.module, self.cubin = load_module(target, file, wgmma, defines)
        self.function = ctypes.c_void_p()
        check(driver.cuModuleGetFunction(ctypes.byref(self.function), self.module, name.encode()), name)
        most = ctypes.c_int()
        check(driver.cuFuncGetAttribute(ctypes.byref(most), MAX_THREADS_PER_BLOCK, self.function), name)
        if threads > most.value:
            raise RuntimeError(f"{name} has registers for blocks of {most.value} threads, not {threads}: {defines}")
        else:
            pass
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
            self.dependent,
        )
        check(launcher().cuLaunchKernelEx(ctypes.byref(config), self.function, pointers, None), self.name)


def pack_fragments(weight: torch.Tensor) -> torch.Tensor:
    """[M, K] FP16 to [M / 16, K / 16, 32, 8]: each lane reads its m16n8k16 fragment with one 16-byte load."""
    outputs, inputs = weight.shape
    weight = torch.nn.functional.pad(weight, (0, 0, 0, -outputs % 16))
    tiles = weight.view(-1, 16, inputs // 16, 16).permute(0, 2, 1, 3).reshape(-1, inputs // 16, 256)
    lane = torch.arange(32)
    group, quad = lane >> 2, lane & 3
    order = [
        (group + row) * 16 + quad * 2 + column for start in (0, 8) for row in (0, 8) for column in (start, start + 1)
    ]
    return tiles[:, :, torch.stack(order, 1).flatten().to(weight.device)].view(-1, inputs // 16, 32, 8).contiguous()


def pack_fp8_fragments(weight: torch.Tensor) -> torch.Tensor:
    """[M, K] E4M3 to [M / 16, K / 32, 32, 16]: the same for m16n8k32. A lane's four bytes are two of 16 inputs and two of the next 16, as dit.cu converts the other operand."""
    pairs = pack_fragments(weight.view(torch.uint8)).unflatten(1, (-1, 2)).unflatten(4, (4, 2))
    return pairs.permute(0, 1, 3, 4, 2, 5).flatten(3).contiguous()
