# SPDX-License-Identifier: Apache-2.0
"""Put the compiled kernels into cubin/: from the release on GitHub that .github/workflows/kernels.yml makes of these sources, or else compiled here with the NVRTC that comes with PyTorch and the headers of CUTLASS. setup.py does so when the package is installed, and the server for the kernels it still misses."""

from __future__ import annotations

import functools
import hashlib
import http.client
import io
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

lazy import torch

from mini_gpt_sovits.cuda_kernels import nvrtc
from mini_gpt_sovits.cuda_kernels.launcher import (
    CUBINS,
    KERNELS,
    TARGETS,
    Target,
    cubin_path,
    find_target,
    module_source,
)


VARIANTS = KERNELS / "kernels.json"
RELEASES = "https://github.com/XXXXRT666/Mini-GPT-SoVITS/releases/download"
# note (XXXXRT666): CUTLASS has functions without __device__, which NVRTC takes only with -default-device.
OPTIONS = ("-std=c++17", "--use_fast_math", "-default-device", "-diag-suppress=177,20283")
CUTLASS_VERSION = "4.8.1"
CUTLASS_ARCHIVE = f"https://github.com/NVIDIA/cutlass/archive/refs/tags/v{CUTLASS_VERSION}.tar.gz"
CUTLASS_SHA256 = "71fc2892e8bcd929398b5aa72e3393af1bad0cae9814cd75661ca88e688c2159"
MAX_COMPILERS = 8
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


def fetch(url: str, sha256: str | None = None) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
    except http.client.HTTPException as error:
        raise OSError(f"{url}: {error!r}") from error
    if sha256 is not None and hashlib.sha256(content).hexdigest() != sha256:
        raise OSError(f"{url} does not have the expected SHA-256")
    else:
        return content


def release_tag() -> str:
    """The release that holds the compiled kernels of these sources."""
    names = "\n".join(sorted(variant.path.name for variant in listed_variants()))
    return f"cuda-kernels-{hashlib.sha256(names.encode()).hexdigest()[:12]}"


@functools.cache
def fetch_release() -> bytes:
    """The archive of compiled kernels, or nothing if it cannot be downloaded."""
    tag = release_tag()
    try:
        return fetch(f"{RELEASES}/{tag}/{tag}.tar.xz")
    except OSError as error:
        logger.info("The compiled CUDA kernels cannot be downloaded: %s", error)
        return b""


def download_missing(variants: list[Variant]) -> list[Variant]:
    """Take what the release has of the missing variants, and return the others."""
    missing = {variant.path.name: variant for variant in variants if not variant.path.exists()}
    archive = fetch_release() if missing else b""
    if archive:
        CUBINS.mkdir(exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
            for member in bundle:
                content = bundle.extractfile(member) if member.name in missing else None
                if content is not None:
                    nvrtc.write_whole(missing.pop(member.name).path, content.read())
                else:
                    pass
    else:
        pass
    return list(missing.values())


@functools.cache
def find_nvrtc() -> str:
    packages = Path(torch.__file__).parents[1]
    names = ("nvidia/**/libnvrtc.so.*", "torch/lib/libnvrtc*.so*", "torch/lib/nvrtc64*.dll")
    libraries = (path for name in names for path in packages.glob(name) if "builtins" not in path.name)
    library = next(libraries, None)
    if library is None:
        raise FileNotFoundError(f"no NVRTC next to PyTorch in {packages}; it comes with PyTorch's CUDA builds")
    else:
        return str(library)


def fetch_cutlass() -> Path:
    """The headers of CUTLASS in the user's cache folder, downloaded the first time."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "mini-gpt-sovits"
    headers = cache / f"cutlass-{CUTLASS_VERSION}"
    if headers.exists():
        return headers
    else:
        logger.info("Downloading the headers of CUTLASS %s (44 MB) to compile CUDA kernels", CUTLASS_VERSION)
        cache.mkdir(parents=True, exist_ok=True)
    top = f"cutlass-{CUTLASS_VERSION}/include/"
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        archive = Path(scratch) / "cutlass.tar.gz"
        archive.write_bytes(fetch(CUTLASS_ARCHIVE, CUTLASS_SHA256))
        with tarfile.open(archive) as bundle:
            members = [member for member in bundle.getmembers() if member.name.startswith(top)]
            bundle.extractall(scratch, members, filter="data")
        try:
            (Path(scratch) / top).rename(headers)
        except OSError:
            # note (XXXXRT666): another server may have put the same headers there meanwhile.
            if not headers.exists():
                raise
            else:
                pass
    return headers


@functools.cache
def header_folders() -> tuple[Path, ...]:
    """CUTLASS and the CUDA headers it includes, which come with PyTorch or the nvidia-cuda-cccl package."""
    libraries = next(Path(torch.__file__).parents[1].glob("nvidia/cu*/include/cccl"), None)
    if libraries is None:
        raise FileNotFoundError("compiling the CUDA kernels needs the nvidia-cuda-cccl package")
    else:
        return KERNELS, fetch_cutlass(), libraries, libraries.parent


def compile_job(variant: Variant, path: Path | None = None) -> nvrtc.Job:
    """Write the cubin to path, by default where the loader looks for it."""
    folders = (f"-I{folder}" for folder in header_folders())
    source = module_source(variant.build, variant.file, variant.wgmma, variant.defines)
    options = [f"--gpu-architecture={variant.target}", *OPTIONS, *folders]
    return nvrtc.Job(str(variant), source, options, str(path or variant.path))


def run_compiler(jobs: list[nvrtc.Job]) -> None:
    command = [sys.executable, "-I", nvrtc.__file__, find_nvrtc()]
    with tempfile.TemporaryDirectory() as scratch:
        # note (XXXXRT666): the first job leaves its parsed headers, about 250 MB, to the others.
        shared = ["-pch", f"-pch-dir={scratch}"] if len(jobs) > 1 else []
        jobs = [job._replace(options=job.options + shared) for job in jobs]
        done = subprocess.run(command, input=json.dumps(jobs), capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"compiling the CUDA kernels failed: {done.stderr}")
    else:
        pass


def compile_jobs(jobs: list[nvrtc.Job]) -> None:
    # note (XXXXRT666): separate processes, as the threads of one wait for each other in NVRTC while it reads headers.
    count = min(len(jobs), os.process_cpu_count() or 1, MAX_COMPILERS)
    with ThreadPoolExecutor(count) as pool:
        list(pool.map(run_compiler, (jobs[index::count] for index in range(count))))


def provide(variants: list[Variant]) -> None:
    """Download the missing variants, and compile those that the release does not have."""
    missing = download_missing(variants)
    if not missing:
        return
    else:
        logger.info("Compiling %d CUDA kernels into %s; later starts reuse them", len(missing), CUBINS)
    CUBINS.mkdir(exist_ok=True)
    start = time.perf_counter()
    compile_jobs([compile_job(variant) for variant in missing])
    logger.info("Compiled %d CUDA kernels in %.1f s", len(missing), time.perf_counter() - start)


def compile_file(wanted: Variant) -> None:
    """The wanted variant and, since they will be needed next, all listed ones of the same file for the same GPUs."""
    alike = [variant for variant in listed_variants() if (variant.target, variant.file) == (wanted.target, wanted.file)]
    provide(sorted({wanted, *alike}))


def provide_for_machine() -> None:
    """All listed variants for the GPUs of this machine. Without any, such as when a package is built for others, for every GPU that has kernels."""
    capabilities = [torch.cuda.get_device_capability(index) for index in range(torch.cuda.device_count())]
    targets = map(find_target, capabilities) if capabilities else TARGETS.values()
    architectures = {target.architecture for target in targets if target is not None}
    provide([variant for variant in listed_variants() if variant.target in architectures])


def delete_outdated() -> None:
    """The cubins of older sources."""
    current = {variant.path for variant in listed_variants()}
    for path in CUBINS.glob("*.cubin"):
        if path not in current:
            path.unlink()
        else:
            pass
