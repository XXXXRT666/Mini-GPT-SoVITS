# Mini-GPT-SoVITS

English | [简体中文](README_zh.md)

Mini-GPT-SoVITS is a lightweight, high-performance inference server for [GPT-SoVITS](https://github.com/bilibili/GPT-SoVITS) on NVIDIA GPUs (Linux and Windows) and Apple Silicon Macs. On NVIDIA GPUs it runs on PyTorch and its own CUDA kernels; on macOS it is a C++ program built on [MLX](https://github.com/ml-explore/mlx) that needs no Python at run time.

On a single H200 with 128 concurrent WAV requests, the four models generate **289.7–1,510.6 seconds of audio per second**. With one streaming request, the first audio for a short sentence arrives in **23.8–39.5 ms**. A 10,000-character Chinese document (about 40.5 minutes of audio) takes **1.35–7.56 s**. See [Benchmark](#benchmark).

The project is ported from the [GPT-SoVITS support](https://sgl-project.github.io/sglang-omni/cookbook/gpt_sovits.html) in [SGLang-Omni](https://github.com/sgl-project/sglang-omni), with the SGLang dependency removed.

Supported models, with weights converted to safetensors:

| Model | Sample rate | Download |
| --- | --- | --- |
| `XXXXRT/GPT-SoVITS-v2Pro` | 32 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v2Pro) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v2Pro) |
| `XXXXRT/GPT-SoVITS-v2ProPlus` | 32 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v2ProPlus) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v2ProPlus) |
| `XXXXRT/GPT-SoVITS-v5turbo` | 48 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v5turbo) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v5turbo) |
| `XXXXRT/GPT-SoVITS-v5dev` | 48 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v5dev) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v5dev) |

Hugging Face and ModelScope hold the same files; add `--hub modelscope` to download from ModelScope.

## Install

Requires Python 3.15 or later: the project uses the `lazy import` statement of PEP 810 to defer optional dependencies.

### Linux and Windows

First install the FFmpeg shared libraries with `apt install ffmpeg` or `conda install -c conda-forge ffmpeg`, or download the FFmpeg 9 shared build for [Windows](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-win64-gpl-shared-9.1.zip) (add its `bin` directory to `PATH`) or [Linux](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-linux64-gpl-shared-9.1.tar.xz) (add its `lib` directory to `LD_LIBRARY_PATH`). Then install the project with [uv](https://docs.astral.sh/uv/):

```bash
uv pip install -e .
```

uv installs the CUDA 13.2 build of PyTorch, which requires an NVIDIA driver that supports CUDA 13.0 or later. The installation also downloads the compiled CUDA kernels (1.3 MB) from this repository's releases.

`jieba_fast` and `opencc` are compiled from source, so Windows requires the Microsoft C++ Build Tools and CMake.

On Linux with SM8x and SM90 GPUs, the `fa3` extra enables FlashAttention-3 for BERT, and for the V5 flow model when the CUDA kernels are disabled. It uses PyTorch's flash-attn-3 wheel:

```bash
uv pip install -e ".[fa3]"
```

### macOS (Apple Silicon)

First install Xcode with the Metal compiler (`xcodebuild -downloadComponent MetalToolchain`), [uv](https://docs.astral.sh/uv/) and git, then build the MLX runtime and install the launcher:

```bash
./native/build.sh
uv pip install -e .
```

`native/build.sh` first builds a pinned version of MLX with the patches in `native/scripts/mlx-patches` applied, then builds `gpt_sovits_server` and the Chinese dictionaries into `native/out`. The first build takes several minutes. On macOS, `uv pip install` installs only the Hugging Face and ModelScope clients used to download models.

## Serve

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000
```

```bash
curl -s http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "今天的天气很好。", "ref_audio": "/path/to/reference.wav", "ref_text": "参考音频的文字。", "response_format": "wav"}' \
  -o out.wav
```

With sentence splitting enabled (the default), `input` accepts up to 30,000 characters, including punctuation and line breaks. `max_new_tokens` sets the semantic token budget for the entire request. It defaults to 270,000 and accepts values from 1 to 270,000. At 25 tokens per second, the default covers up to three hours of speech at normal speed. Per-sentence limits still apply.

`ref_audio` is a file path on the server or a base64 `data:` URI, 3–10 seconds long. With `"stream": true`, audio is returned as each sentence completes: by default a WAV header without a length followed by 16-bit PCM, raw PCM with `"response_format": "pcm"`, or server-sent events with `"stream_format": "sse"`. The `x-speech-id` response header carries the request ID; the outcome of a streamed request (finish reason and token counts, or the error) is available at `GET /v1/audio/speech/{id}` for ten minutes.

On macOS the server processes one request at a time and queues up to two more (`--max-queued-requests`); further requests receive 503. `ref_audio` may refer only to files under `--allowed-local-media-path`. `--semantic-bits 16` runs the text-to-semantic model in float16 instead of 6-bit quantization, and `--native-server` or the `MINI_GPT_SOVITS_NATIVE_SERVER` environment variable selects a runtime built elsewhere.

## Web page

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000 --webui
```

With `--webui`, the server provides a web interface at `http://127.0.0.1:8000/`, identical on Linux, Windows and macOS. Upload, record or drop a 3–10 second reference and enter its transcript and the text to synthesize; the audio plays while it is generated and can be paused or moved to any point. Each result shows its timing and seed and can be downloaded as WAV. The page communicates only with the server that provides it and stores its settings in the browser.

## Custom weights

```bash
mini-gpt-sovits convert --gpt GPT_weights_v2ProPlus/my-voice-e15.ckpt --sovits SoVITS_weights_v2ProPlus/my-voice_e8_s200.pth --output my-voice
mini-gpt-sovits --model my-voice
```

`convert` reads the files produced by the original GPT-SoVITS training: a text-to-semantic `.ckpt`, a SoVITS `.pth`, or both; a component that is not provided is taken from the released model. A fine-tuned `.pth` records its version (v2Pro, v2ProPlus, v5dev or v5turbo); for a released or older file, specify it with `--version`. V5 LoRA fine-tunes are merged into the released V5 weights. The remaining components (BERT, HuBERT, G2PW, the frontend tables, the speaker verification model and the V5 vocoder) are hard-linked or copied from the released model, so the converted directory is complete and loads directly on every platform. A copied directory takes about 1.7 GB; on the same disk as the download cache, it takes little more than the converted weights. Files are read without executing pickled code, and files whose architecture differs from the released model are rejected. Conversion runs on the CPU; on macOS, first install PyTorch with `uv pip install -e ".[convert]"`.

## Benchmark

C is the number of concurrent requests on one GPU. Throughput (×) is the number of audio seconds generated per second. TTFT measures time from request submission to the first nonempty audio chunk. End-to-end latency includes the last chunk. RTF is elapsed time divided by audio duration.

### H200

Each model ran on its own H200 on a shared Xeon Platinum 8480C host. The clients ran on the same host. [Reproduction instructions and scripts](benchmarks/README.md)

- **Fixed reference**. We cycled through 2,020 [SeedTTS Chinese](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval/tree/main/zh) sentences with one 5.616 s reference clip at the default 32 rows. Each concurrency level had a 5 s warmup and a 25 s completion window. Full WAV responses ran separately. Streaming throughput and TTFT came from the same PCM requests.
- **Single-request streaming**. We used the same clip and 128 rows to measure a short sentence and synthetic 1,000- and 10,000-character Chinese texts. Times are medians.
- **New references**. Each request used a different clip and transcript at the default 32 rows. We pooled two runs per concurrency, including drain time. C128 used a fresh server with 512 measured requests per run.

**Fixed reference, full WAV throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 174.6 | 757.8 | 1,046.7 | 1,263.5 | 1,508.9 | 1,510.6 |
| V2 ProPlus | 171.6 | 699.2 | 945.7 | 1,117.7 | 1,324.9 | 1,315.6 |
| V5turbo | 142.9 | 427.5 | 554.8 | 688.2 | 753.6 | 755.5 |
| V5dev | 99.5 | 216.5 | 261.6 | 287.3 | 284.5 | 289.7 |

**Fixed reference, streaming throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 174.6 | 748.2 | 1,023.4 | 1,248.9 | 1,421.4 | 1,389.1 |
| V2 ProPlus | 172.3 | 694.1 | 930.3 | 1,115.2 | 1,234.1 | 1,220.4 |
| V5turbo | 142.9 | 426.9 | 560.2 | 691.1 | 759.6 | 757.7 |
| V5dev | 100.2 | 216.3 | 262.0 | 283.1 | 283.1 | 283.8 |

**Fixed reference, streaming TTFT p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 33 | 61 | 89 | 146 | 256 | 527 |
| V2 ProPlus | 33 | 65 | 98 | 163 | 296 | 598 |
| V5turbo | 39 | 108 | 166 | 268 | 485 | 978 |
| V5dev | 54 | 218 | 362 | 650 | 1310 | 2654 |

**Single-request streaming**

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 23.8 | 39.9 | 0.225 | 42.4 | 1.35 | 0.00056 |
| V2 ProPlus | 24.6 | 39.0 | 0.274 | 43.0 | 1.87 | 0.00077 |
| V5turbo | 29.9 | 49.7 | 0.364 | 54.8 | 2.79 | 0.00115 |
| V5dev | 39.5 | 75.4 | 0.849 | 79.8 | 7.56 | 0.00311 |

<details>
<summary>A new reference clip for each request</summary>

**Streaming throughput with new references (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 109.6 | 275.9 | 391.8 | 447.2 | 456.7 | 427.4 |
| V2 ProPlus | 110.0 | 264.8 | 371.3 | 426.2 | 423.8 | 407.9 |
| V5turbo | 83.8 | 201.5 | 249.6 | 278.9 | 285.5 | 293.6 |
| V5dev | 68.1 | 109.3 | 118.5 | 125.9 | 136.5 | 137.5 |

**TTFT with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 44.9 | 124.6 | 192.5 | 369.9 | 719.7 | 1545.6 |
| V2 ProPlus | 45.3 | 131.3 | 201.5 | 392.4 | 796.7 | 1631.2 |
| V5turbo | 54.7 | 196.7 | 364.9 | 607.1 | 1079.2 | 2098.1 |
| V5dev | 76.8 | 401.3 | 790.4 | 1382.2 | 2304.0 | 4554.0 |

**End-to-end latency with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 45.0 | 124.7 | 192.7 | 370.0 | 719.8 | 1545.7 |
| V2 ProPlus | 45.4 | 131.4 | 201.5 | 392.5 | 796.8 | 1631.4 |
| V5turbo | 54.9 | 196.9 | 365.2 | 607.3 | 1079.4 | 2098.2 |
| V5dev | 76.9 | 401.5 | 790.7 | 1382.4 | 2304.1 | 4554.3 |

</details>

**Full WAV latency and resource use**

| Model | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|
| V2 Pro | 524 | 23.7 | 7.5 |
| V2 ProPlus | 602 | 23.5 | 10.7 |
| V5turbo | 1,077 | 23.2 | 8.9 |
| V5dev | 3,028 | 23.7 | 9.5 |

### Other devices

The GeForce WAV and single-request streaming results come from an [earlier benchmark](https://github.com/XXXXRT666/Mini-GPT-SoVITS/pull/1) with different inputs and timing. Concurrent requests used the default 32 rows. Single-request streaming used 128 rows unless noted.

<details>
<summary><b>RTX 5090</b></summary>

Concurrent requests:

| Model | C1 | C8 | C32 | C128 | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| V2 Pro | 179 | 576 | 921 | 1,007 | 790 | 7.3 | 9.6 |
| V2 ProPlus | 171 | 536 | 796 | 861 | 896 | 7.4 | 10.5 |
| V5turbo | 120 | 284 | 425 | 441 | 1,569 | 7.4 | 10.8 |
| V5dev | 75 | 132 | 164 | 169 | 4,352 | 7.6 | 11.8 |

Streaming:

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 19.6 | 27.4 | 0.190 | 29.9 | 1.20 | 0.00068 |
| V2 ProPlus | 20.4 | 28.2 | 0.217 | 31.4 | 1.50 | 0.00085 |
| V5turbo | 30.1 | 38.7 | 0.400 | 41.5 | 3.32 | 0.0019 |
| V5dev | 46.9 | 61.3 | 1.093 | 65.2 | 10.16 | 0.0058 |

</details>

<details>
<summary><b>RTX 4090</b></summary>

Concurrent requests:

| Model | C1 | C8 | C32 | C128 | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| V2 Pro | 94 | 398 | 637 | 677 | 1,241 | 17.0 | 9.1 |
| V2 ProPlus | 91 | 369 | 527 | 589 | 1,297 | 13.2 | 10.0 |
| V5turbo | 75 | 237 | 335 | 354 | 1,971 | 13.7 | 10.2 |
| V5dev | 53 | 107 | 128 | 131 | 5,593 | 16.0 | 11.4 |

Streaming:

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 30.8 | 49.0 | 0.312 | 54.8 | 2.01 | 0.0011 |
| V2 ProPlus | 32.5 | 50.5 | 0.362 | 57.0 | 2.39 | 0.0014 |
| V5turbo | 41.0 | 60.0 | 0.578 | 66.0 | 4.56 | 0.0026 |
| V5dev | 60.8 | 86.6 | 1.449 | 93.4 | 12.99 | 0.0074 |

V5dev streams were measured at the default 32 rows.

**SeedTTS Chinese streaming with V2 Pro**

Each cell shows throughput (×) / TTFT p50 (ms).

| Reference cache | C1 | C8 | C16 | C32 | C64 |
|:---|---:|---:|---:|---:|---:|
| Hit | 100.1× / 57 | 436.3× / 104 | 589.9× / 155 | 712.6× / 256 | 736.0× / 495 |
| Miss | 84.7× / 64.8 | 281.6× / 150.0 | 354.4× / 237.4 | 390.9× / 427.5 | 398.8× / 830.0 |

- **Hits** reused one 16 kHz clip and transcript. We counted requests completed in the 25 s after a 5 s warmup at each concurrency.
- **Misses** used a different 24 kHz clip and transcript per request. We pooled two runs, timing each through the last response.

</details>

<details>
<summary><b>RTX 5060 Ti 16 GB</b></summary>

Concurrent requests:

| Model | C1 | C8 | C32 | C128 | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| V2 Pro | 64 | 223 | 296 | 304 | 2,561 | 17.1 | 9.2 |
| V2 ProPlus | 61 | 193 | 245 | 251 | 3,003 | 17.0 | 10.1 |
| V5turbo | 48 | 115 | 135 | 138 | 5,024 | 16.8 | 10.3 |
| V5dev | 29 | 44 | 46 | 47 | 15,538 | 16.7 | 11.4 |

Streaming:

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 46.0 | 78.0 | 0.597 | 84.0 | 4.39 | 0.0025 |
| V2 ProPlus | 48.6 | 80.3 | 0.720 | 87.2 | 5.57 | 0.0032 |
| V5turbo | 62.6 | 100.7 | 1.327 | 107.3 | 11.57 | 0.0066 |
| V5dev | 109.8 | 172.3 | 3.894 | 189.2 | 36.93 | 0.021 |

</details>

<details>
<summary><b>RTX 4060 Ti 16 GB</b></summary>

Concurrent requests:

| Model | C1 | C8 | C32 | C128 | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| V2 Pro | 44 | 160 | 218 | 226 | 3,222 | 9.2 | 8.8 |
| V2 ProPlus | 42 | 141 | 188 | 188 | 4,039 | 9.2 | 9.9 |
| V5turbo | 36 | 90 | 107 | 109 | 6,344 | 9.4 | 10.0 |
| V5dev | 23 | 37 | 38 | 39 | 18,972 | 9.8 | 11.1 |

Streaming:

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 66.5 | 110.5 | 0.830 | 114.3 | 5.95 | 0.0034 |
| V2 ProPlus | 69.1 | 115.1 | 0.977 | 119.7 | 7.40 | 0.0042 |
| V5turbo | 83.4 | 132.2 | 1.651 | 137.7 | 14.18 | 0.0081 |
| V5dev | 128.0 | 209.7 | 4.580 | 214.2 | 43.18 | 0.025 |

</details>

<details>
<summary><b>Apple Silicon (M4 MacBook Air)</b></summary>

250-token prompt, 100 decoding steps.

| Decoder | Time per step | TPS |
|:---|---:|---:|
| Original (float16) | 4.86 ms | 206 |
| Original (8-bit) | 3.93 ms | 254 |
| Original (MXFP4) | 3.59 ms | 279 |
| Mini (float16) | 2.81 ms | 356 |
| Mini (6-bit, default) | **1.79 ms** | **559** |

End to end:

| Model | One sentence (4 s of audio) | Stream TTFT | 1,000 characters (176 s of audio) | 1,000-character RTF | Peak memory |
|:---|---:|---:|---:|---:|---:|
| V2 Pro | 0.26 s | 0.21 s | 6.1 s | 0.035 | 2.0 GiB |
| V2 ProPlus | 0.31 s | 0.23 s | 8.7 s | 0.049 | 2.3 GiB |
| V5turbo | 0.66 s | 0.50 s | 24.3 s | 0.138 | 2.4 GiB |
| V5dev | 1.76 s | 1.47 s | 82.0 s | 0.466 | 2.4 GiB |

</details>

## Notes

- `--max-rows` sets how many sentences decode at once, 32 by default. They share one KV cache, and sentences that do not fit wait. A token takes 48 KB: the cache is 2.3 GiB for 32 rows and at most 6 GiB for more, less when the GPU is short of memory. `--kv-cache-tokens` sets its size directly.
- If Triton fails to compile, set `MINI_GPT_SOVITS_DISABLE_TRITON=1` to use the pure PyTorch implementation, which is several times slower.
- Set `MINI_GPT_SOVITS_DISABLE_VARLEN=1` before starting the server to use masked PyTorch SDPA wherever Mini would use variable-length attention. CUDA graphs stay enabled. To run the semantic decoder with SDPA and CUDA graphs, also set `MINI_GPT_SOVITS_DISABLE_TRITON=1`.
- On GeForce RTX 30, 40 and 50 series, A100, H100 and H200 GPUs, most of the text-to-semantic model and all SoVITS models run on the CUDA kernels in `mini_gpt_sovits/cuda_kernels`. They are written with [CUTLASS](https://github.com/NVIDIA/cutlass). The installation downloads them compiled. If that fails, or if you change a `.cu` file, the server compiles the missing kernels when it needs them, with the compiler that comes with PyTorch; this takes 10–20 s on 8 CPU cores after a 44 MB download. To compile them during the installation instead, install PyTorch and setuptools first and add `--no-build-isolation`. If they fail to compile or load, set `MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS=1` to use the Triton path, as every other GPU does. `python packaging/compile_kernels.py` compiles them for every GPU ahead of time. `python packaging/tune_kernels.py` times both paths on your GPU.
- After `uv pip install -e ".[test]"`, `pytest` runs the CPU unit tests; on macOS it runs only the launcher tests.
