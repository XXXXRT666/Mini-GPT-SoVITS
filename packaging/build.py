# SPDX-License-Identifier: Apache-2.0
"""Build the Windows package: a folder that runs once unzipped, then its zip.

The folder holds python-build-standalone with Mini-GPT-SoVITS and every dependency installed, the shared FFmpeg libraries from FFmpeg-Builds, the components all released models share, downloaded from Hugging Face into a ModelScope cache (the SoVITS models are downloaded on first use), and run.bat.

Run on Windows from the repository, with uv on PATH:

    uv run --no-project --python 3.13 packaging/build.py --output dist
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import wave
import zipfile
from pathlib import Path
from typing import Any


REPOSITORY = Path(__file__).resolve().parents[1]
PYTHON_MINOR = "3.15"
PYTHON_TRIPLE = "x86_64-pc-windows-msvc"
PYTHON_RELEASE = (
    "https://raw.githubusercontent.com/astral-sh/python-build-standalone/latest-release/latest-release.json"
)
# note (XXXXRT666): TorchCodec reads FFmpeg 4 to 9; the LGPL build decodes every audio format and is simpler to redistribute than the GPL one.
FFMPEG_MAJOR = 9
FFMPEG_RELEASE = "https://api.github.com/repos/FFmpeg-Builds/FFmpeg-Builds/releases/tags/latest"


def request(url: str) -> urllib.request.Request:
    headers = {"User-Agent": "mini-gpt-sovits-packaging"}
    if url.startswith("https://api.github.com/") and os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    else:
        pass
    return urllib.request.Request(url, headers=headers)


def read(url: str) -> bytes:
    with urllib.request.urlopen(request(url), timeout=60) as response:
        return response.read()


def fetch(url: str, target: Path, sha256: str) -> Path:
    """Download url to target and check its SHA-256."""
    print(f"Downloading {url}", flush=True)
    digest = hashlib.sha256()
    with urllib.request.urlopen(request(url), timeout=60) as response, target.open("wb") as file:
        while block := response.read(1 << 20):
            digest.update(block)
            file.write(block)
    if digest.hexdigest() != sha256:
        raise SystemExit(f"{url} has SHA-256 {digest.hexdigest()}, not {sha256}")
    else:
        return target


def checksums(text: str) -> dict[str, str]:
    """Lines of '<sha256>  <name>' as name to hash."""
    return {
        name.lstrip("*"): sha for sha, name in (line.split(maxsplit=1) for line in text.splitlines() if line.strip())
    }


def install_python(root: Path, work: Path) -> Path:
    """The newest 3.15 install_only_stripped build of the latest python-build-standalone release, as root/python."""
    release = json.loads(read(PYTHON_RELEASE))
    sums = checksums(read(f"{release['asset_url_prefix']}/SHA256SUMS").decode())
    pattern = re.compile(
        rf"cpython-{re.escape(PYTHON_MINOR)}\.(\d+)\+{release['tag']}-{PYTHON_TRIPLE}-install_only_stripped\.tar\.gz"
    )
    builds = {int(match[1]): name for name in sums if (match := pattern.fullmatch(name))}
    if not builds:
        raise SystemExit(f"python-build-standalone {release['tag']} has no Python {PYTHON_MINOR} for {PYTHON_TRIPLE}")
    else:
        name = builds[max(builds)]
    archive = fetch(f"{release['asset_url_prefix']}/{name}", work / name, sums[name])
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    return root / "python" / "python.exe"


def install_ffmpeg(root: Path, work: Path) -> None:
    """FFmpeg-Builds' newest shared LGPL build of FFmpeg 9 for 64-bit Windows: its DLLs, ffmpeg.exe and licence in root/ffmpeg."""
    assets = {asset["name"]: asset["browser_download_url"] for asset in json.loads(read(FFMPEG_RELEASE))["assets"]}
    sums = checksums(read(assets["checksums.sha256"]).decode())
    pattern = re.compile(rf"ffmpeg-n{FFMPEG_MAJOR}\.(\d+)-latest-win64-lgpl-shared-{FFMPEG_MAJOR}\.\1\.zip")
    builds = {int(match[1]): name for name in assets if (match := pattern.fullmatch(name))}
    if not builds:
        raise SystemExit(f"FFmpeg-Builds has no shared LGPL FFmpeg {FFMPEG_MAJOR} for win64")
    else:
        name = builds[max(builds)]
    archive = fetch(assets[name], work / name, sums[name])
    target = root / "ffmpeg"
    (target / "bin").mkdir(parents=True)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            parts = Path(member.filename).parts
            if len(parts) == 3 and parts[1] == "bin" and (parts[2].endswith(".dll") or parts[2] == "ffmpeg.exe"):
                (target / "bin" / parts[2]).write_bytes(bundle.read(member))
            elif len(parts) == 2 and parts[1] == "LICENSE.txt":
                (target / parts[1]).write_bytes(bundle.read(member))
            else:
                pass


def run(command: list[str | Path], **options: Any) -> None:
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], check=True, **options)


def launcher_environment(root: Path) -> dict[str, str]:
    """What run.bat sets."""
    return os.environ | {
        "PATH": f"{root / 'ffmpeg' / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "MODELSCOPE_CACHE": str(root / "cache" / "modelscope"),
        "HF_HOME": str(root / "cache" / "huggingface"),
    }


def write_tone(path: Path, rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i * 0.1))) for i in range(rate)))


def check(root: Path, python: Path) -> None:
    """The CUDA build of PyTorch, the compiled kernels, an audio file decoded through the bundled FFmpeg, and run.bat reaching the server's options."""
    with tempfile.TemporaryDirectory() as scratch:
        tone = Path(scratch) / "tone.wav"
        write_tone(tone)
        code = (
            "import sys, torch\n"
            "from mini_gpt_sovits.cuda_kernels.compiler import listed_variants\n"
            "from mini_gpt_sovits.utils.audio import load_audio\n"
            "audio, rate = load_audio(sys.argv[1])\n"
            "assert (rate, audio.shape[-1]) == (16000, 16000), (rate, audio.shape)\n"
            "assert (torch.version.cuda or '').startswith('13'), torch.version.cuda\n"
            "missing = [variant for variant in listed_variants() if not variant.path.exists()]\n"
            "assert not missing, f'{len(missing)} CUDA kernels are not compiled'\n"
            "print('torch', torch.__version__, 'decoded', tuple(audio.shape), rate)\n"
        )
        run([python, "-I", "-c", code, tone], env=launcher_environment(root))
    run(["cmd", "/c", root / "run.bat", "--help"], stdin=subprocess.DEVNULL)


def zip_directory(root: Path, archive: Path) -> None:
    """root as the zip's single top folder; weights, which do not compress, are stored."""
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                method = zipfile.ZIP_STORED if path.suffix == ".safetensors" else zipfile.ZIP_DEFLATED
                bundle.write(path, Path(root.name, path.relative_to(root)), compress_type=method)
            else:
                pass


def size(path: Path) -> str:
    total = (
        path.stat().st_size
        if path.is_file()
        else sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
    )
    return f"{total / 2**30:.2f} GiB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True, help="the directory to build the folder and zip in")
    args = parser.parse_args()
    if sys.platform != "win32":
        raise SystemExit("the package installs Windows wheels and builds jieba_fast and opencc: run this on Windows")
    else:
        pass
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY, check=True, capture_output=True, text=True
    ).stdout.strip()
    name = f"Mini-GPT-SoVITS-{datetime.datetime.now(datetime.UTC):%Y%m%d}-{commit}-windows-x64"
    root = args.output.resolve() / name
    if root.exists():
        shutil.rmtree(root)
    else:
        pass
    root.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        python = install_python(root, Path(work))
        install_ffmpeg(root, Path(work))
    # note (XXXXRT666): uv takes PyTorch's CUDA 13.2 build from the index pyproject.toml names; check() makes sure of it.
    run(["uv", "pip", "install", "--python", python, "--compile-bytecode", REPOSITORY])
    # note (XXXXRT666): the installation downloads the compiled CUDA kernels; this compiles what their release lacks.
    run([python, "-I", REPOSITORY / "packaging" / "compile_kernels.py"])
    run(
        [python, "-I", REPOSITORY / "packaging" / "fetch_models.py"],
        env=os.environ | {"MODELSCOPE_CACHE": str(root / "cache" / "modelscope")},
    )
    shutil.rmtree(root / "cache" / "modelscope" / ".lock", ignore_errors=True)
    shutil.copy2(REPOSITORY / "packaging" / "run.bat", root / "run.bat")
    for notice in ("LICENSE", "NOTICE", "packaging/LICENSE.CUTLASS"):
        shutil.copy2(REPOSITORY / notice, root)
    check(root, python)
    archive = root.with_suffix(".zip")
    print(f"Zipping {root} ({size(root)})", flush=True)
    zip_directory(root, archive)
    print(f"Built {archive} ({size(archive)})", flush=True)
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as file:
            file.write(f"zip={archive}\n")
    else:
        pass


if __name__ == "__main__":
    main()
