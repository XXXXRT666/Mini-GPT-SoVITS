# Mini-GPT-SoVITS

English | [简体中文](README_zh.md)

Mini-GPT-SoVITS is a lightweight, high-performance inference server for [GPT-SoVITS](https://github.com/bilibili/GPT-SoVITS) on NVIDIA GPUs (Linux and Windows) and Apple Silicon Macs. On NVIDIA GPUs it runs on PyTorch and its own CUDA kernels; on macOS it is a C++ program built on [MLX](https://github.com/ml-explore/mlx) that needs no Python at run time.

On a single H200, it generates **295–1,377 seconds of audio per second** at 128 concurrent requests, depending on the model, and the first audio of a single sentence arrives in **18–33 ms**. Synthesizing a 10,000-character Chinese document (about 29 minutes of audio) takes only **0.9–5.8 s**, an RTF of **0.0005–0.0033**; on an RTX 4060 Ti it takes **6–43 s**. See [Benchmark](#benchmark).

The project is ported from the GPT-SoVITS support in [SGLang-Omni](https://github.com/sgl-project/sglang-omni), with the SGLang dependency removed: the PyTorch model and engine come from [#5263](https://github.com/sgl-project/sglang-omni/pull/5263), the NVIDIA compute overlap and batching from [#5409](https://github.com/sgl-project/sglang-omni/pull/5409), and the MLX runtime from [#5343](https://github.com/sgl-project/sglang-omni/pull/5343).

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

uv installs the CUDA 13.2 build of PyTorch, which requires an NVIDIA driver that supports CUDA 13.0 or later. When installing with pip, specify the PyTorch package index:

```bash
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu132
```

The installation also downloads the compiled CUDA kernels (1.3 MB) from this repository's releases.

`jieba_fast` and `opencc` are compiled from source, so Windows requires the Microsoft C++ Build Tools and CMake.

On Linux with an SM80 or SM90 GPU, the `fa3` extra enables FlashAttention-3 for BERT, and for the V5 flow model when the CUDA kernels are disabled. It installs the flash-attn-3 wheel published by PyTorch from the same index:

```bash
uv pip install -e .[fa3]
```

### macOS (Apple Silicon)

First install Xcode with the Metal compiler (`xcodebuild -downloadComponent MetalToolchain`), [uv](https://docs.astral.sh/uv/) and git, then build the MLX runtime and install the launcher:

```bash
./native/build.sh
pip install -e .
```

`native/build.sh` first builds a pinned version of MLX with the patches in `native/scripts/mlx-patches` applied, then builds `gpt_sovits_server` and the Chinese dictionaries into `native/out`. The first build takes several minutes. On macOS, `pip install` installs only the Hugging Face and ModelScope clients used to download models.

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

`convert` reads the files produced by the original GPT-SoVITS training: a text-to-semantic `.ckpt`, a SoVITS `.pth`, or both; a component that is not provided is taken from the released model. A fine-tuned `.pth` records its version (v2Pro, v2ProPlus, v5dev or v5turbo); for a released or older file, specify it with `--version`. V5 LoRA fine-tunes are merged into the released V5 weights. The remaining components (BERT, HuBERT, G2PW, the frontend tables, the speaker verification model and the V5 vocoder) are hard-linked or copied from the released model, so the converted directory is complete and loads directly on every platform. A copied directory takes about 1.7 GB; on the same disk as the download cache, it takes little more than the converted weights. Files are read without executing pickled code, and files whose architecture differs from the released model are rejected. Conversion runs on the CPU; on macOS, first install PyTorch with `pip install -e .[convert]`.

## Benchmark

Each GPU ran a single server.

- **Concurrent requests**: C1 to C128 are 1 to 128 concurrent WAV requests at the default settings, in seconds of audio generated per second. Startup time runs from process start until the server accepts requests; peak memory is the maximum GPU memory in use during the whole run.
- **Streaming**: one PCM request at a time, with `--max-rows 128` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. TTFB is the time from sending the request to receiving the first audio chunk. The short prompt is a single sentence; 1k and 10k are Chinese documents of 1,000 and 10,000 characters. RTF is the total time divided by the audio length. At the default 32 rows, the 10k document takes 5–26% longer with V2 Pro and V2 ProPlus and up to 7% longer with V5; the other columns differ by at most about 8%.

### H200

Concurrent requests:

| Model | C1 | C8 | C32 | C128 | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| V2 Pro | 176 | 738 | 1,136 | 1,377 | 503 | 11.9 | 9.6 |
| V2 ProPlus | 173 | 688 | 1,056 | 1,223 | 565 | 13.6 | 10.4 |
| V5turbo | 141 | 438 | 665 | 721 | 960 | 13.6 | 11.1 |
| V5dev | 102 | 224 | 285 | 295 | 2,473 | 12.7 | 12.2 |

Streaming:

| Model | Short TTFB ms | 1k TTFB ms | 1k total s | 10k TTFB ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 18.4 | 27.8 | 0.162 | 32.9 | 0.87 | 0.00049 |
| V2 ProPlus | 18.6 | 28.9 | 0.178 | 33.6 | 1.02 | 0.00058 |
| V5turbo | 24.5 | 33.7 | 0.283 | 38.7 | 2.04 | 0.0012 |
| V5dev | 33.2 | 44.5 | 0.666 | 49.8 | 5.79 | 0.0033 |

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

| Model | Short TTFB ms | 1k TTFB ms | 1k total s | 10k TTFB ms | 10k total s | 10k RTF |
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

| Model | Short TTFB ms | 1k TTFB ms | 1k total s | 10k TTFB ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 30.8 | 49.0 | 0.312 | 54.8 | 2.01 | 0.0011 |
| V2 ProPlus | 32.5 | 50.5 | 0.362 | 57.0 | 2.39 | 0.0014 |
| V5turbo | 41.0 | 60.0 | 0.578 | 66.0 | 4.56 | 0.0026 |
| V5dev | 60.8 | 86.6 | 1.449 | 93.4 | 12.99 | 0.0074 |

V5dev streams were measured at the default 32 rows.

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

| Model | Short TTFB ms | 1k TTFB ms | 1k total s | 10k TTFB ms | 10k total s | 10k RTF |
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

| Model | Short TTFB ms | 1k TTFB ms | 1k total s | 10k TTFB ms | 10k total s | 10k RTF |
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

| Model | One sentence (4 s of audio) | Stream TTFB | 1,000 characters (176 s of audio) | 1,000-character RTF | Peak memory |
|:---|---:|---:|---:|---:|---:|
| V2 Pro | 0.26 s | 0.21 s | 6.1 s | 0.035 | 2.0 GiB |
| V2 ProPlus | 0.31 s | 0.23 s | 8.7 s | 0.049 | 2.3 GiB |
| V5turbo | 0.66 s | 0.50 s | 24.3 s | 0.138 | 2.4 GiB |
| V5dev | 1.76 s | 1.47 s | 82.0 s | 0.466 | 2.4 GiB |

</details>

### SeedTTS Chinese streaming with V2 Pro

Each cell shows **throughput (seconds of audio per second) / median time to first audio (ms)** from the same streaming requests. The client ran on the same host as the server and kept 1 to 64 [SeedTTS Chinese](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval/tree/main/zh) requests in flight. Each server used one GPU and the default 32 rows.

| GPU | CPU | Reference cache | C1 | C8 | C16 | C32 | C64 |
|:---|:---|:---|---:|---:|---:|---:|---:|
| H200 | Xeon Platinum 8480C | Hit | 151.9× / 37 | 649.3× / 69 | 929.2× / 97 | 1,178.2× / 154 | 1,304.3× / 267 |
| H200 | Xeon Platinum 8480C | Miss | 90.1× / 55.3 | 211.1× / 179.8 | 353.4× / 238.3 | 331.3× / 515.4 | 345.8× / 951.2 |
| RTX 4090 | Ryzen 9 9900X | Hit | 100.1× / 57 | 436.3× / 104 | 589.9× / 155 | 712.6× / 256 | 736.0× / 495 |
| RTX 4090 | Ryzen 9 9900X | Miss | 84.7× / 64.8 | 281.6× / 150.0 | 354.4× / 237.4 | 390.9× / 427.5 | 398.8× / 830.0 |

- **Hit** — All requests reused one 5.616 s reference (16 kHz) and its transcript. At each concurrency, we counted requests completed during the 25 s after a 5 s warmup, cycling through 2,020 shuffled sentences.
- **Miss** — Each request used a different 24 kHz reference and transcript. Each of two fresh server runs used 24 warmup requests, then 72, 128, 160, 192 and 288 requests at the five concurrency levels. We pooled latencies and divided total audio duration by total elapsed time, including the last responses.

Both H200 rows and the RTX 4090 miss row used the [six-graph HuBERT implementation](https://github.com/XXXXRT666/Mini-GPT-SoVITS/tree/38cda5194dac1d26564ef0682e96c250892073a8). The RTX 4090 hit row comes from a run with the [earlier implementation](https://github.com/XXXXRT666/Mini-GPT-SoVITS/tree/f2c8d78e73ca08b7555a88ec9bf266a1e2f702e7). Different inputs and timing windows also contribute to the gap between hits and misses.

## Notes

- `--torch-compile` compiles the decoder's final LayerNorm and the top-p sampler with torch.compile. The gain is small and startup takes 4–6 s longer, so it is disabled by default.
- `--max-rows` sets how many sentences decode at once, 32 by default. They share one KV cache, and sentences that do not fit wait. A token takes 48 KB: the cache is 2.3 GiB for 32 rows and at most 6 GiB for more, less when the GPU is short of memory. `--kv-cache-tokens` sets its size directly.
- If Triton fails to compile, set `MINI_GPT_SOVITS_DISABLE_TRITON=1` to use the pure PyTorch implementation, which is several times slower.
- On GeForce RTX 30, 40 and 50 series, A100, H100 and H200 GPUs, most of the text-to-semantic model and all SoVITS models run on the CUDA kernels in `mini_gpt_sovits/cuda_kernels`. They are written with [CUTLASS](https://github.com/NVIDIA/cutlass). The installation downloads them compiled. If that fails, or if you change a `.cu` file, the server compiles the missing kernels when it needs them, with the compiler that comes with PyTorch; this takes 10–20 s on 8 CPU cores after a 44 MB download. To compile them during the installation instead, install PyTorch and setuptools first and add `--no-build-isolation`. If they fail to compile or load, set `MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS=1` to use the Triton path, as every other GPU does. `python packaging/compile_kernels.py` compiles them for every GPU ahead of time. `python packaging/tune_kernels.py` times both paths on your GPU.
- After `pip install -e .[test]`, `pytest` runs the CPU unit tests; on macOS it runs only the launcher tests.
