# Mini-GPT-SoVITS

English | [简体中文](README_zh.md)

Mini-GPT-SoVITS is a lightweight, high-performance inference server for [GPT-SoVITS](https://github.com/bilibili/GPT-SoVITS) on NVIDIA GPUs (Linux and Windows) and Apple Silicon Macs. It uses PyTorch and CUDA kernels written with [CUTLASS](https://github.com/NVIDIA/cutlass) on NVIDIA GPUs, and C++ with [MLX](https://github.com/ml-explore/mlx) on macOS.

On a single H200 with 128 concurrent WAV requests, the four models generate **289.7–1,510.6 seconds of audio per second**. For a single request, the GPT model decodes **6,510 tokens/s**, and the first streamed audio for a short sentence arrives in **23.8–39.5 ms**. A 10,000-character Chinese document (about 40.5 minutes of audio) takes **1.35–7.56 s**. See [Benchmark](#benchmark).

The project is ported from the [GPT-SoVITS support](https://sgl-project.github.io/sglang-omni/cookbook/gpt_sovits.html) in [SGLang-Omni](https://github.com/sgl-project/sglang-omni), with the SGLang dependency removed.

Supported models, with weights converted to safetensors:

| Model | Sample rate | Download |
| --- | --- | --- |
| `XXXXRT/GPT-SoVITS-v2Pro` | 32 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v2Pro) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v2Pro) |
| `XXXXRT/GPT-SoVITS-v2ProPlus` | 32 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v2ProPlus) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v2ProPlus) |
| `XXXXRT/GPT-SoVITS-v5turbo` | 48 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v5turbo) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v5turbo) |
| `XXXXRT/GPT-SoVITS-v5dev` | 48 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v5dev) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v5dev) |

Models are downloaded from Hugging Face by default; add `--hub modelscope` to use ModelScope.

## Install

Requires Python 3.15 or later.

### Linux and Windows

The NVIDIA driver must support CUDA 13.0 or later. Windows also needs the Microsoft C++ Build Tools and CMake to compile `jieba_fast` and `opencc`.

First install the FFmpeg shared libraries with `apt install ffmpeg` or `conda install -c conda-forge ffmpeg`, or download the FFmpeg 9 shared build for [Windows](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-win64-gpl-shared-9.1.zip) (add its `bin` directory to `PATH`) or [Linux](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-linux64-gpl-shared-9.1.tar.xz) (add its `lib` directory to `LD_LIBRARY_PATH`). Then install the project with [uv](https://docs.astral.sh/uv/):

```bash
uv pip install -e .
```

On Linux, GeForce RTX 30 and 40 series, A100, H100 and H200 GPUs can also use FlashAttention-3 for BERT with the `fa3` extra:

```bash
uv pip install -e ".[fa3]"
```

#### Compiling the CUDA kernels

GeForce RTX 30, 40 and 50 series, A100, H100 and H200 GPUs run on the CUDA kernels. The installation downloads them compiled, so you normally do not need to compile anything. If the download fails, or if you change a `.cu` file, you can compile them after the installation:

```bash
python packaging/compile_kernels.py
```

The command tries the download first, then compiles the missing kernels with the compiler that comes with PyTorch; it does not need the CUDA Toolkit. If you skip this step, the server compiles them when it first needs them.

### macOS (Apple Silicon)

First install Xcode with the Metal compiler (`xcodebuild -downloadComponent MetalToolchain`), [uv](https://docs.astral.sh/uv/) and git, then build the MLX runtime and install the launcher:

```bash
./native/build.sh
uv pip install -e .
```

The first build takes several minutes.

## Serve

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000
```

```bash
curl -s http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "今天的天气很好。", "ref_audio": "/path/to/reference.wav", "ref_text": "参考音频的文字。", "response_format": "wav"}' \
  -o out.wav
```

With sentence splitting enabled (the default), `input` accepts up to 30,000 characters. `max_new_tokens` limits the semantic tokens of the entire request; the default, 270,000, is also the maximum and covers about three hours of speech.

`ref_audio` is a file path on the server or a base64 `data:` URI, 3–10 seconds long. With `"stream": true`, audio is returned as each sentence completes, by default as WAV without a length in the header; `"response_format": "pcm"` returns 16-bit PCM and `"stream_format": "sse"` returns server-sent events. For ten minutes, `GET /v1/audio/speech/{id}` returns the finish reason and token counts of a streamed request, or its error; the ID is in the `x-speech-id` response header.

On macOS the server processes one request at a time and by default queues up to two more (`--max-queued-requests`); further requests receive 503. A file path in `ref_audio` must be under the directory given by `--allowed-local-media-path`. The text-to-semantic model uses 6-bit quantization by default; `--semantic-bits 16` switches it to float16.

## Web page

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000 --webui
```

Open `http://127.0.0.1:8000/`, upload, record or drop a 3–10 second reference, then enter its transcript and the text to synthesize. The audio plays while it is generated and can be downloaded as WAV.

## Custom weights

```bash
mini-gpt-sovits convert --gpt GPT_weights_v2ProPlus/my-voice-e15.ckpt --sovits SoVITS_weights_v2ProPlus/my-voice_e8_s200.pth --output my-voice
mini-gpt-sovits --model my-voice
```

`convert` reads the GPT `.ckpt` and SoVITS `.pth` files produced by the original GPT-SoVITS training. You can provide just one of them; the other is taken from the released model. The version of a fine-tuned `.pth` (v2Pro, v2ProPlus, v5dev or v5turbo) is detected automatically; for a released or older file, specify it with `--version`. V5 LoRA weights are merged into the released model. The result works on every platform. To convert on macOS, first install PyTorch with `uv pip install -e ".[convert]"`.

## Benchmark

C is the number of concurrent requests on one GPU. Throughput (×) is the number of audio seconds generated per second. TTFT measures time from request submission to the first audio chunk. End-to-end latency includes the last chunk. RTF is elapsed time divided by audio duration.

Each NVIDIA result is for one GPU. See [test environments and reproduction scripts](benchmarks/README.md).

- **Fixed reference**: 2,020 [SeedTTS Chinese](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval/tree/main/zh) sentences with one 5.616 s reference clip, at the default `--max-rows` of 32.
- **Single-request streaming**: a short sentence and 1,000- and 10,000-character Chinese texts with the same clip and `--max-rows 128`. Times are medians.
- **New references**: a different clip and transcript for each request, at the default `--max-rows` of 32.

### GPT speed for one sentence

All four models use the same GPT. These are its speeds for a single sentence with a 235-token prompt and about 185 decoded tokens; 25 tokens make one second of audio. The RTX 3050 and 2060 have 6 GB and ran with `--max-rows 8 --vocoder-batch-size 4`.

| GPU | Prefill TPS | Decode TPS |
|:---|---:|---:|
| H200 | 202,000 | 6,510 |
| RTX 5090 | 150,000 | 7,430 |
| RTX 4090 | 198,000 | 3,350 |
| RTX 5060 Ti | 99,600 | 2,360 |
| RTX 4060 Ti | 101,000 | 1,370 |
| RTX 3050 | 34,600 | 765 |
| RTX 2060 | 31,300 | 336 |

### H200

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

**Full WAV latency and resource use**

| Model | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|
| V2 Pro | 524 | 23.7 | 7.5 |
| V2 ProPlus | 602 | 23.5 | 10.7 |
| V5turbo | 1,077 | 23.2 | 8.9 |
| V5dev | 3,028 | 23.7 | 9.5 |

### Other devices

<details>
<summary><b>RTX 5090</b></summary>

**Fixed reference, full WAV throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 167.0 | 596.4 | 802.1 | 1,006.0 | 1,149.6 | 1,150.3 |
| V2 ProPlus | 161.9 | 545.9 | 710.8 | 870.4 | 958.3 | 959.3 |
| V5turbo | 116.5 | 291.7 | 372.2 | 461.9 | 483.0 | 482.6 |
| V5dev | 74.8 | 142.1 | 163.2 | 179.9 | 182.9 | 183.7 |

**Fixed reference, streaming throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 163.9 | 595.4 | 797.9 | 1,007.1 | 1,056.1 | 1,055.4 |
| V2 ProPlus | 158.5 | 545.8 | 711.4 | 872.5 | 906.4 | 907.7 |
| V5turbo | 115.1 | 287.3 | 377.7 | 465.3 | 490.2 | 488.9 |
| V5dev | 74.4 | 141.4 | 164.1 | 178.5 | 179.6 | 180.6 |

**Fixed reference, streaming TTFT p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 35 | 76 | 114 | 181 | 346 | 695 |
| V2 ProPlus | 36 | 84 | 128 | 209 | 402 | 808 |
| V5turbo | 48 | 161 | 247 | 398 | 756 | 1521 |
| V5dev | 70 | 341 | 570 | 1049 | 2070 | 4151 |

**Single-request streaming**

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 27.4 | 38.3 | 0.307 | 40.3 | 2.14 | 0.00088 |
| V2 ProPlus | 28.0 | 40.9 | 0.416 | 44.4 | 3.16 | 0.00130 |
| V5turbo | 37.2 | 59.7 | 0.509 | 61.8 | 4.32 | 0.00178 |
| V5dev | 56.3 | 100.6 | 1.327 | 103.2 | 12.42 | 0.00510 |

**Streaming throughput with new references (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 116.4 | 352.3 | 478.3 | 480.7 | 484.8 | 476.6 |
| V2 ProPlus | 112.8 | 333.2 | 447.4 | 453.2 | 452.6 | 442.3 |
| V5turbo | 88.9 | 190.3 | 216.8 | 245.9 | 282.0 | 290.1 |
| V5dev | 54.5 | 79.9 | 85.9 | 91.8 | 97.8 | 100.1 |

**TTFT with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 47.0 | 120.4 | 177.7 | 351.6 | 692.4 | 1421.9 |
| V2 ProPlus | 48.6 | 126.4 | 190.3 | 372.5 | 745.7 | 1531.9 |
| V5turbo | 60.9 | 227.9 | 421.1 | 749.1 | 1133.8 | 2207.3 |
| V5dev | 97.2 | 549.2 | 1098.9 | 1941.8 | 3171.0 | 6327.5 |

**End-to-end latency with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 47.1 | 120.5 | 177.8 | 351.9 | 692.6 | 1422.0 |
| V2 ProPlus | 48.7 | 126.6 | 190.3 | 372.8 | 746.0 | 1532.1 |
| V5turbo | 61.1 | 228.0 | 421.3 | 749.3 | 1134.3 | 2207.4 |
| V5dev | 97.3 | 549.4 | 1099.0 | 1941.9 | 3171.6 | 6328.0 |

**Full WAV latency and resource use**

| Model | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|
| V2 Pro | 686 | 10.4 | 7.6 |
| V2 ProPlus | 822 | 10.5 | 9.2 |
| V5turbo | 1,675 | 10.4 | 8.7 |
| V5dev | 4,753 | 10.7 | 9.3 |

</details>

<details>
<summary><b>RTX 4090</b></summary>

**Fixed reference, full WAV throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 103.1 | 453.6 | 605.3 | 729.6 | 767.7 | 767.8 |
| V2 ProPlus | 100.3 | 409.4 | 528.3 | 615.4 | 642.7 | 642.8 |
| V5turbo | 82.9 | 257.4 | 324.7 | 366.4 | 378.5 | 378.4 |
| V5dev | 56.9 | 114.5 | 130.2 | 135.7 | 137.8 | 139.6 |

**Fixed reference, streaming throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 103.1 | 453.7 | 606.8 | 730.4 | 750.4 | 749.2 |
| V2 ProPlus | 100.3 | 408.3 | 528.3 | 615.2 | 631.7 | 629.4 |
| V5turbo | 83.1 | 256.5 | 323.1 | 363.1 | 377.7 | 377.3 |
| V5dev | 56.8 | 113.6 | 127.3 | 135.9 | 135.9 | 135.4 |

**Fixed reference, streaming TTFT p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 56 | 100 | 150 | 250 | 486 | 975 |
| V2 ProPlus | 57 | 112 | 172 | 297 | 580 | 1164 |
| V5turbo | 67 | 183 | 287 | 511 | 981 | 1971 |
| V5dev | 96 | 423 | 709 | 1346 | 2732 | 5589 |

**Single-request streaming**

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 39.4 | 63.8 | 0.479 | 66.5 | 3.54 | 0.00145 |
| V2 ProPlus | 41.0 | 65.5 | 0.659 | 68.4 | 5.46 | 0.00225 |
| V5turbo | 49.0 | 85.4 | 0.711 | 87.4 | 5.78 | 0.00238 |
| V5dev | 69.5 | 129.9 | 1.748 | 132.5 | 16.11 | 0.00662 |

**Streaming throughput with new references (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 88.3 | 293.5 | 369.3 | 407.0 | 416.3 | 395.4 |
| V2 ProPlus | 85.9 | 273.6 | 339.2 | 368.4 | 377.8 | 358.9 |
| V5turbo | 72.9 | 166.8 | 184.0 | 207.8 | 234.1 | 240.0 |
| V5dev | 45.3 | 66.7 | 69.7 | 74.0 | 79.1 | 80.9 |

**TTFT with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 62.0 | 145.0 | 228.3 | 411.0 | 795.0 | 1693.5 |
| V2 ProPlus | 63.7 | 155.0 | 249.4 | 455.5 | 878.7 | 1869.7 |
| V5turbo | 75.0 | 259.0 | 503.5 | 836.6 | 1371.5 | 2713.6 |
| V5dev | 120.1 | 672.9 | 1383.5 | 2432.3 | 4080.0 | 7946.2 |

**End-to-end latency with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 62.2 | 145.1 | 228.4 | 411.1 | 795.0 | 1693.5 |
| V2 ProPlus | 63.8 | 155.0 | 249.7 | 455.7 | 879.0 | 1869.8 |
| V5turbo | 75.2 | 259.1 | 503.6 | 837.0 | 1371.7 | 2713.7 |
| V5dev | 120.2 | 673.0 | 1383.7 | 2432.4 | 4080.1 | 7946.4 |

**Full WAV latency and resource use**

| Model | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|
| V2 Pro | 1,030 | 10.2 | 7.2 |
| V2 ProPlus | 1,231 | 10.7 | 8.5 |
| V5turbo | 2,143 | 10.3 | 8.5 |
| V5dev | 6,333 | 10.5 | 9.0 |

</details>

<details>
<summary><b>RTX 5060 Ti 16 GB</b></summary>

**Fixed reference, full WAV throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 70.3 | 238.4 | 281.7 | 320.7 | 331.4 | 332.6 |
| V2 ProPlus | 66.4 | 202.6 | 232.0 | 257.8 | 266.1 | 266.4 |
| V5turbo | 51.0 | 114.6 | 125.5 | 136.3 | 138.7 | 139.3 |
| V5dev | 29.2 | 44.2 | 45.3 | 45.1 | 47.1 | 44.9 |

**Fixed reference, streaming throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 70.0 | 238.0 | 280.1 | 320.1 | 327.4 | 328.0 |
| V2 ProPlus | 66.4 | 202.1 | 232.1 | 257.5 | 262.3 | 262.1 |
| V5turbo | 51.3 | 114.6 | 125.9 | 136.0 | 139.0 | 138.9 |
| V5dev | 28.7 | 43.8 | 45.7 | 46.0 | 45.6 | 45.4 |

**Fixed reference, streaming TTFT p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 81 | 195 | 330 | 570 | 1123 | 2249 |
| V2 ProPlus | 85 | 227 | 397 | 714 | 1402 | 2819 |
| V5turbo | 110 | 413 | 748 | 1368 | 2677 | 5413 |
| V5dev | 197 | 1090 | 2125 | 4131 | 8188 | 15412 |

**Single-request streaming**

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 59.0 | 96.3 | 0.929 | 99.2 | 8.66 | 0.00356 |
| V2 ProPlus | 61.8 | 101.8 | 1.326 | 105.1 | 13.76 | 0.00565 |
| V5turbo | 79.3 | 136.5 | 1.742 | 139.5 | 16.32 | 0.00670 |
| V5dev | 141.2 | 243.3 | 5.149 | 246.3 | 51.03 | 0.02096 |

**Streaming throughput with new references (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 56.0 | 134.0 | 153.2 | 153.7 | 153.8 | 153.4 |
| V2 ProPlus | 53.3 | 121.8 | 137.3 | 137.4 | 138.4 | 137.5 |
| V5turbo | 43.0 | 82.4 | 88.3 | 91.5 | 96.0 | 95.8 |
| V5dev | 21.0 | 26.9 | 27.7 | 28.4 | 28.8 | 28.8 |

**TTFT with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 98.6 | 318.7 | 547.7 | 1116.2 | 2197.1 | 4506.1 |
| V2 ProPlus | 103.8 | 350.9 | 620.9 | 1245.4 | 2447.0 | 5031.4 |
| V5turbo | 130.6 | 528.0 | 1004.0 | 2003.2 | 3282.6 | 6701.7 |
| V5dev | 265.7 | 1632.4 | 3404.5 | 6083.8 | 11123.5 | 21695.2 |

**End-to-end latency with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 98.7 | 318.8 | 547.8 | 1116.3 | 2197.1 | 4506.2 |
| V2 ProPlus | 103.9 | 351.0 | 620.9 | 1245.6 | 2447.0 | 5031.4 |
| V5turbo | 130.8 | 528.1 | 1004.1 | 2003.3 | 3282.7 | 6701.8 |
| V5dev | 265.8 | 1632.5 | 3404.7 | 6084.0 | 11123.7 | 21695.5 |

**Full WAV latency and resource use**

| Model | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|
| V2 Pro | 2,399 | 10.9 | 7.1 |
| V2 ProPlus | 2,982 | 11.0 | 8.1 |
| V5turbo | 5,866 | 11.2 | 8.2 |
| V5dev | 18,590 | 11.4 | 8.8 |

</details>

<details>
<summary><b>RTX 4060 Ti 16 GB</b></summary>

**Fixed reference, full WAV throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 43.8 | 168.9 | 212.1 | 247.0 | 247.1 | 248.6 |
| V2 ProPlus | 42.1 | 146.7 | 177.7 | 201.9 | 202.4 | 202.6 |
| V5turbo | 36.1 | 92.0 | 104.4 | 111.4 | 112.7 | 112.3 |
| V5dev | 22.9 | 37.0 | 37.8 | 38.6 | 37.8 | 37.9 |

**Fixed reference, streaming throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 43.6 | 169.2 | 211.3 | 247.1 | 250.3 | 250.7 |
| V2 ProPlus | 42.1 | 146.9 | 177.7 | 201.8 | 205.0 | 204.3 |
| V5turbo | 36.0 | 91.8 | 104.7 | 111.4 | 113.0 | 113.2 |
| V5dev | 22.9 | 36.9 | 39.5 | 38.7 | 37.8 | 36.1 |

**Fixed reference, streaming TTFT p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 130 | 270 | 432 | 744 | 1464 | 2932 |
| V2 ProPlus | 136 | 313 | 514 | 902 | 1791 | 3593 |
| V5turbo | 160 | 515 | 910 | 1687 | 3344 | 6634 |
| V5dev | 246 | 1346 | 2497 | 4995 | 9496 | 17411 |

**Single-request streaming**

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 90.8 | 152.6 | 1.331 | 155.7 | 11.90 | 0.00489 |
| V2 ProPlus | 94.4 | 158.6 | 1.825 | 162.5 | 18.47 | 0.00759 |
| V5turbo | 110.8 | 191.9 | 2.188 | 196.7 | 19.94 | 0.00819 |
| V5dev | 174.5 | 307.5 | 6.018 | 314.5 | 58.29 | 0.02394 |

**Streaming throughput with new references (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 38.0 | 109.8 | 131.3 | 134.8 | 136.2 | 133.3 |
| V2 ProPlus | 36.7 | 100.4 | 117.4 | 120.1 | 120.9 | 119.2 |
| V5turbo | 31.9 | 69.1 | 75.3 | 78.2 | 82.4 | 81.7 |
| V5dev | 17.3 | 23.2 | 23.9 | 24.5 | 25.0 | 25.0 |

**TTFT with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 144.7 | 384.1 | 651.0 | 1261.3 | 2453.6 | 5164.5 |
| V2 ProPlus | 149.6 | 416.4 | 725.1 | 1417.9 | 2757.6 | 5780.5 |
| V5turbo | 175.1 | 623.6 | 1181.6 | 2360.7 | 3925.4 | 7952.2 |
| V5dev | 322.9 | 1884.9 | 3939.7 | 6857.0 | 12844.8 | 25637.8 |

**End-to-end latency with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 144.8 | 384.2 | 651.0 | 1261.4 | 2453.6 | 5164.6 |
| V2 ProPlus | 149.7 | 416.4 | 725.2 | 1417.9 | 2757.8 | 5780.6 |
| V5turbo | 175.3 | 623.7 | 1181.7 | 2360.9 | 3925.5 | 7952.3 |
| V5dev | 323.1 | 1885.0 | 3939.9 | 6857.1 | 12844.8 | 25638.3 |

**Full WAV latency and resource use**

| Model | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|
| V2 Pro | 3,201 | 14.3 | 6.9 |
| V2 ProPlus | 3,885 | 14.4 | 7.8 |
| V5turbo | 7,118 | 14.4 | 8.2 |
| V5dev | 22,641 | 14.8 | 8.7 |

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

- `--max-rows` sets how many sentences decode at once, 32 by default; the rest wait. The KV cache takes 2.3 GiB for 32 rows and at most 6 GiB for more, less when the GPU is short of memory. `--kv-cache-tokens` sets its size in tokens of 48 KB each.
- If the CUDA kernels fail to compile or load, set `MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS=1` to use Triton instead.
- If Triton fails to compile, set `MINI_GPT_SOVITS_DISABLE_TRITON=1` to use pure PyTorch, which is several times slower.
- Set `MINI_GPT_SOVITS_DISABLE_VARLEN=1` to use masked PyTorch SDPA instead of variable-length attention.
- To run the unit tests, install the `test` extra with `uv pip install -e ".[test]"`, then run `pytest`.
