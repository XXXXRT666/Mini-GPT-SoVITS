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

`ref_audio` is a file path on the server or a base64 `data:` URI, 3–10 seconds long. With `"stream": true`, audio is returned as each sentence completes, by default as WAV without a length in the header. An idle CUDA server returns about the first second of the first sentence early if it expects to deliver the rest in time. `"response_format": "pcm"` returns 16-bit PCM and `"stream_format": "sse"` returns server-sent events. For ten minutes, `GET /v1/audio/speech/{id}` returns the finish reason and token counts of a streamed request, or its error; the ID is in the `x-speech-id` response header.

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
| V2 Pro | 70.3 | 239.5 | 285.1 | 324.8 | 336.9 | 336.6 |
| V2 ProPlus | 66.8 | 205.0 | 237.2 | 262.2 | 270.0 | 270.4 |
| V5turbo | 52.5 | 119.0 | 131.6 | 142.0 | 143.5 | 143.8 |
| V5dev | 30.6 | 46.2 | 48.8 | 48.1 | 49.2 | 48.8 |

**Fixed reference, streaming throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 69.8 | 239.3 | 285.2 | 325.8 | 333.2 | 332.3 |
| V2 ProPlus | 66.6 | 203.9 | 236.8 | 263.7 | 267.3 | 265.4 |
| V5turbo | 52.3 | 119.5 | 130.8 | 142.1 | 144.1 | 144.3 |
| V5dev | 30.4 | 47.1 | 47.3 | 49.1 | 47.4 | 48.6 |

**Fixed reference, streaming TTFT p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 81 | 193 | 323 | 566 | 1105 | 2213 |
| V2 ProPlus | 85 | 224 | 387 | 698 | 1385 | 2767 |
| V5turbo | 108 | 393 | 716 | 1321 | 2575 | 5197 |
| V5dev | 186 | 1021 | 1993 | 3853 | 7709 | 14485 |

**Single-request streaming**

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 58.3 | 95.6 | 0.920 | 98.1 | 8.35 | 0.00344 |
| V2 ProPlus | 61.0 | 100.7 | 1.305 | 103.3 | 13.08 | 0.00539 |
| V5turbo | 77.4 | 133.4 | 1.679 | 135.9 | 15.17 | 0.00625 |
| V5dev | 133.2 | 230.5 | 4.856 | 233.4 | 46.78 | 0.01926 |

**Streaming throughput with new references (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 55.9 | 135.1 | 155.7 | 155.0 | 155.2 | 155.8 |
| V2 ProPlus | 53.4 | 123.2 | 140.3 | 139.4 | 139.9 | 139.9 |
| V5turbo | 44.1 | 87.0 | 92.1 | 95.5 | 99.4 | 99.7 |
| V5dev | 22.4 | 28.6 | 29.5 | 30.1 | 30.6 | 30.6 |

**TTFT with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 98.5 | 314.5 | 551.9 | 1110.4 | 2175.0 | 4452.4 |
| V2 ProPlus | 103.3 | 342.0 | 608.6 | 1232.8 | 2418.7 | 4956.6 |
| V5turbo | 127.3 | 495.5 | 956.0 | 1879.5 | 3140.3 | 6404.4 |
| V5dev | 249.8 | 1534.7 | 3170.8 | 5752.3 | 10270.4 | 20726.0 |

**End-to-end latency with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 98.6 | 314.5 | 552.0 | 1110.4 | 2175.1 | 4452.4 |
| V2 ProPlus | 103.4 | 342.0 | 608.6 | 1232.9 | 2418.7 | 4956.7 |
| V5turbo | 127.4 | 495.6 | 956.1 | 1879.6 | 3140.4 | 6404.5 |
| V5dev | 249.9 | 1534.7 | 3170.9 | 5752.4 | 10270.7 | 20726.4 |

**Full WAV latency and resource use**

| Model | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|
| V2 Pro | 2,357 | 11.0 | 7.1 |
| V2 ProPlus | 2,944 | 11.0 | 8.0 |
| V5turbo | 5,608 | 11.1 | 8.2 |
| V5dev | 17,398 | 9.6 | 8.9 |

</details>

<details>
<summary><b>RTX 4060 Ti 16 GB</b></summary>

**Fixed reference, full WAV throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 44.1 | 172.3 | 214.8 | 249.4 | 250.8 | 251.2 |
| V2 ProPlus | 42.5 | 149.9 | 180.0 | 203.7 | 205.8 | 204.9 |
| V5turbo | 36.2 | 95.8 | 110.1 | 116.5 | 119.3 | 120.1 |
| V5dev | 23.8 | 39.3 | 40.6 | 40.0 | 40.1 | 42.2 |

**Fixed reference, streaming throughput (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 44.1 | 172.6 | 215.2 | 250.1 | 254.1 | 253.5 |
| V2 ProPlus | 42.2 | 150.2 | 180.1 | 204.4 | 206.7 | 207.0 |
| V5turbo | 36.6 | 96.5 | 109.5 | 117.2 | 118.7 | 119.5 |
| V5dev | 23.7 | 39.2 | 40.3 | 40.0 | 41.3 | 41.1 |

**Fixed reference, streaming TTFT p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 128 | 264 | 423 | 734 | 1450 | 2908 |
| V2 ProPlus | 133 | 304 | 504 | 895 | 1775 | 3546 |
| V5turbo | 156 | 486 | 856 | 1592 | 3147 | 6263 |
| V5dev | 240 | 1197 | 2292 | 4600 | 8716 | 16160 |

**Single-request streaming**

| Model | Short TTFT ms | 1k TTFT ms | 1k total s | 10k TTFT ms | 10k total s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 90.5 | 151.1 | 1.317 | 153.8 | 11.51 | 0.00472 |
| V2 ProPlus | 93.7 | 157.0 | 1.803 | 159.9 | 17.63 | 0.00723 |
| V5turbo | 108.8 | 187.0 | 2.085 | 191.0 | 18.92 | 0.00776 |
| V5dev | 166.2 | 293.0 | 5.625 | 297.0 | 54.30 | 0.02226 |

**Streaming throughput with new references (×)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 38.4 | 111.2 | 132.2 | 136.4 | 138.4 | 135.4 |
| V2 ProPlus | 37.0 | 101.5 | 119.4 | 121.5 | 123.5 | 120.9 |
| V5turbo | 32.7 | 72.8 | 79.1 | 83.1 | 87.3 | 86.8 |
| V5dev | 18.3 | 25.0 | 25.6 | 26.4 | 27.0 | 26.9 |

**TTFT with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 143.5 | 377.0 | 648.3 | 1244.9 | 2421.8 | 5065.6 |
| V2 ProPlus | 148.7 | 413.2 | 710.9 | 1400.9 | 2714.3 | 5693.7 |
| V5turbo | 170.7 | 593.2 | 1124.4 | 2142.8 | 3813.0 | 7497.4 |
| V5dev | 306.1 | 1755.5 | 3679.8 | 6917.3 | 12070.0 | 23152.9 |

**End-to-end latency with new references, p50 (ms)**

| Model | C1 | C8 | C16 | C32 | C64 | C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 143.6 | 377.1 | 648.4 | 1245.2 | 2421.8 | 5065.7 |
| V2 ProPlus | 148.8 | 413.3 | 711.0 | 1400.9 | 2714.4 | 5693.8 |
| V5turbo | 170.8 | 593.3 | 1124.5 | 2142.9 | 3813.6 | 7497.6 |
| V5dev | 306.2 | 1755.6 | 3679.9 | 6917.8 | 12070.1 | 23153.2 |

**Full WAV latency and resource use**

| Model | C128 P95 latency ms | Startup s | Peak memory GiB |
|:---|---:|---:|---:|
| V2 Pro | 3,178 | 13.0 | 6.9 |
| V2 ProPlus | 3,874 | 13.1 | 7.8 |
| V5turbo | 6,819 | 13.1 | 8.2 |
| V5dev | 21,238 | 11.6 | 8.7 |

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
- All four models run with the default settings on a 6 GB GPU. An RTX 2060 uses the PyTorch implementation and generates 7–11 seconds of audio per second, or about 2 with V5dev. With less memory, add `--max-rows 2 --vocoder-batch-size 1 --kv-cache-tokens 3100`: V2 Pro then peaks at 3.0 GiB, V2 ProPlus at 3.2 GiB, V5turbo at 4.3 GiB and V5dev at 4.4 GiB.
- If the CUDA kernels fail to compile or load, set `MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS=1` to use Triton instead.
- If Triton fails to compile, set `MINI_GPT_SOVITS_DISABLE_TRITON=1` to use pure PyTorch, which is several times slower.
- Set `MINI_GPT_SOVITS_DISABLE_VARLEN=1` to use masked PyTorch SDPA instead of variable-length attention.
- To run the unit tests, install the `test` extra with `uv pip install -e ".[test]"`, then run `pytest`.
