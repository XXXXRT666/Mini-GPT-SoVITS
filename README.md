# Mini-GPT-SoVITS

English | [简体中文](README_zh.md)

A small, fast inference server for [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) on NVIDIA GPUs, for Linux and Windows, and on Apple Silicon Macs. On NVIDIA it runs the whole model in one process: the text frontend, BERT and the reference encoders, a continuous-batching text-to-semantic decoder with CUDA graphs and Triton kernels, and the SoVITS vocoder, each on its own CUDA stream. On macOS the same server is a C++ program on [MLX](https://github.com/ml-explore/mlx), with no Python at run time.

It is ported from the GPT-SoVITS support in [SGLang-Omni](https://github.com/sgl-project/sglang-omni), without SGLang: the PyTorch model and engine from [#5263](https://github.com/sgl-project/sglang-omni/pull/5263), the NVIDIA overlap and batching from [#5409](https://github.com/sgl-project/sglang-omni/pull/5409), and the MLX runtime from [#5343](https://github.com/sgl-project/sglang-omni/pull/5343).

Supported checkpoints, converted to safetensors:

| Model | Sample rate |
| --- | --- |
| [XXXXRT/GPT-SoVITS-v2Pro](https://huggingface.co/XXXXRT/GPT-SoVITS-v2Pro) | 32 kHz |
| [XXXXRT/GPT-SoVITS-v2ProPlus](https://huggingface.co/XXXXRT/GPT-SoVITS-v2ProPlus) | 32 kHz |
| [XXXXRT/GPT-SoVITS-v5turbo](https://huggingface.co/XXXXRT/GPT-SoVITS-v5turbo) | 48 kHz |
| [XXXXRT/GPT-SoVITS-v5dev](https://huggingface.co/XXXXRT/GPT-SoVITS-v5dev) | 48 kHz |

## Install

Python 3.15 or newer: the package defers optional imports with `lazy import` (PEP 810).

### Linux and Windows

Install the FFmpeg shared libraries, which torchaudio reads audio through [TorchCodec](https://github.com/pytorch/torchcodec#installing-torchcodec): `apt install ffmpeg`, `conda install -c conda-forge ffmpeg`, or the FFmpeg 9 shared build for [Windows](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-win64-gpl-shared-9.1.zip) (add its `bin` folder to `PATH`) or [Linux](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-linux64-gpl-shared-9.1.tar.xz) (add its `lib` folder to `LD_LIBRARY_PATH`). Then, with [uv](https://docs.astral.sh/uv/):

```bash
uv pip install -e .
```

uv installs PyTorch's CUDA 13.2 build, which needs an NVIDIA driver for CUDA 13.0 or newer. With pip, add PyTorch's index:

```bash
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu132
```

`jieba_fast` and `opencc` build from source, so Windows needs the Microsoft C++ Build Tools and CMake.

On Linux with an SM80 or SM90 GPU, the `fa3` extra adds FlashAttention-3 for BERT and the V5 flow model. It installs PyTorch's flash-attn-3 wheel from the same index:

```bash
uv pip install -e .[fa3]
```

### macOS (Apple Silicon)

Install Xcode with its Metal compiler (`xcodebuild -downloadComponent MetalToolchain`), [uv](https://docs.astral.sh/uv/) and git, then build the MLX runtime and install the launcher:

```bash
./native/build.sh
pip install -e .
```

`native/build.sh` builds a pinned MLX with the patches in `native/scripts/mlx-patches`, then `gpt_sovits_server` and the Chinese dictionaries, into `native/out`; the first build takes several minutes. On macOS `pip install` brings only the Hugging Face client, which downloads the models.

## Serve

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000
```

```bash
curl -s http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "今天的天气很好。", "ref_audio": "/path/to/reference.wav", "ref_text": "参考音频的文字。", "response_format": "wav"}' \
  -o out.wav
```

`ref_audio` is a path on the server or a base64 `data:` URI, 3-10 seconds long. Set `"stream": true` to receive the audio as each sentence is ready: a WAV header of unknown length and then 16-bit PCM, raw PCM with `"response_format": "pcm"`, or server-sent events with `"stream_format": "sse"`. The response's `x-speech-id` header names the request; a stream's outcome (finish reason and token counts, or its error) stays at `GET /v1/audio/speech/{id}` for ten minutes.

On macOS the server runs one request at a time and queues two more (`--max-queued-requests`); the rest get 503. `ref_audio` may name a file only inside `--allowed-local-media-path`. `--semantic-bits 16` keeps the text-to-semantic model in float16 instead of 6 bits, and `--native-server` or `MINI_GPT_SOVITS_NATIVE_SERVER` points at a runtime built elsewhere.

## Web page

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000 --webui
```

`--webui` serves a page at `http://127.0.0.1:8000/`, on Linux, Windows and macOS alike. Upload or record a 3-10 second reference, type its transcript and the text to speak, and the audio plays as it streams in; each result keeps its timing and a WAV download. The page talks only to the server that serves it and keeps its settings in the browser.

## Your own weights

```bash
mini-gpt-sovits convert --gpt GPT_weights_v2ProPlus/my-voice-e15.ckpt --sovits SoVITS_weights_v2ProPlus/my-voice_e8_s200.pth --output my-voice
mini-gpt-sovits --model my-voice
```

`convert` reads what the original project's training writes: a text-to-semantic `.ckpt`, a SoVITS `.pth`, or both, and the one you leave out comes from the released model. A fine-tuned `.pth` names its version (v2Pro, v2ProPlus, v5dev or v5turbo); for a released or older file pass `--version`. V5 LoRA fine-tunes are merged into the released V5 weights. Everything else (BERT, HuBERT, G2PW, the frontend tables, speaker verification or the V5 vocoder) is hard-linked or copied from the released model, so the directory is complete and loads on every platform: about 1.7 GB when copied, and little more than the converted weights when it sits on the same disk as the Hugging Face cache. Files are read without running pickled code, and a file of a different architecture than the released model is refused. Conversion runs on the CPU; on macOS install PyTorch for it with `pip install -e .[convert]`.

## Benchmark

One H100 80GB, one server at a time, with the load client on separate CPUs; other users kept the shared host's load average at 30-50. Each cell reads original → sglang-omni → Mini.

- **Original:** [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) `6d51ffc`, `api_v2.py` with FlashAttention, CUDA Graph and parallel inference on and Cache-DiT off (PyTorch 2.7.1, CUDA 12.8, flash-attn 2.8.3). Sentences go in with `cut0` and batch 1; the streamed documents with `cut5`, batch 32 and `streaming_mode` 1, which sends one chunk per batch of sentences. V5turbo runs 4 flow steps, V5dev 32 with CFG 1.3.
- **sglang-omni:** `57581cf65` (the head of sgl-project/sglang-omni#5409 at the time), default settings, 32 AR rows.
- **Mini:** `61f3866`, default settings, 32 AR rows. The later move to Python 3.15 and PyTorch's FA3 wheel, and turning torch.compile off by default, each changed throughput by less than 3% when measured on its own.
- **Requests:** one client drives all three; for the original a thin adapter maps the speech endpoint onto its own `tts_handle`. The texts are 24 fixed Chinese and English sentences over two reference voices, and the 1k and 10k Chinese documents.
- **Load:** C is the number of concurrent requests, each on its own connection. sglang-omni and Mini send 48, 96, 192 and 1,024 WAV requests at C1, C8, C32 and C128, the original 24, 48, 96 and 384.
- **Launches:** every launch starts a fresh server; sglang-omni and Mini twice each, interleaved, the original once.

The original serves one request at a time, so its throughput stays near its C1 value at every C and the queue lengthens its latency instead. It also keeps only the last reference voice and recomputes the reference features whenever a request changes voice.

### Concurrent WAV throughput

Audio seconds per second, original → sglang-omni → Mini; the last column is Mini over the original.

| Model | C1 | C8 | C32 | C128 | C128 P95 | Mini ÷ original, C1 / C128 |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 4.9 → 75.6 → 79.6× | 5.4 → 300.8 → 331.0× | 6.1 → 563.3 → 619.2× | 6.1 → 732.5 → 772.9× | 107.2 s → 983 ms → 905 ms | 16× / **127×** |
| V2 ProPlus | 4.5 → 73.6 → 80.7× | 5.0 → 284.7 → 330.6× | 5.9 → 496.6 → 581.1× | 5.9 → 629.6 → 686.1× | 110.5 s → 1,134 ms → 1,010 ms | 18× / **116×** |
| V5turbo | 4.5 → 66.3 → 65.8× | 5.1 → 217.4 → 208.5× | 5.6 → 340.4 → 334.7× | 5.7 → 378.1 → 357.9× | 113.7 s → 1,847 ms → 1,963 ms | 14× / **62×** |
| V5dev | 2.7 → 46.9 → 50.4× | 2.9 → 98.5 → 106.5× | 3.1 → 130.6 → 138.2× | 2.7 → 132.5 → 139.7× | 252.5 s → 5,016 ms → 4,695 ms | 19× / **51×** |

### Single-request streaming PCM16

Median over the launches, original → sglang-omni → Mini. TTFB is the time to the first audio chunk. The short prompt is one sentence; the 1k and 10k prompts are 1,000- and 10,000-character Chinese documents.

| Model | Short TTFB ms | 1k TTFB ms | 1k complete s | 10k TTFB ms | 10k complete s |
|:---|---:|---:|---:|---:|---:|
| V2 Pro | 1,159 → 43.3 → 38.6 | 1,212 → 61.6 → 58.8 | 3.57 → 0.28 → 0.29 | 1,113 → 74.4 → 66.7 | 45.6 → 1.80 → 1.80 |
| V2 ProPlus | 1,213 → 45.0 → 38.3 | 1,192 → 63.5 → 58.9 | 3.57 → 0.33 → 0.32 | 1,276 → 71.8 → 66.8 | 76.4 → 2.12 → 2.10 |
| V5turbo | 1,154 → 48.2 → 47.1 | 3,830 → 69.0 → 68.0 | 10.5 → 0.51 → 0.52 | 3,845 → 73.4 → 76.1 | 107.3 → 3.84 → 3.89 |
| V5dev | 1,827 → 70.0 → 62.2 | 31,348 → 92.5 → 85.0 | 78.3 → 1.16 → 1.12 | 29,969 → 100.4 → 93.1 | 744.3 → 9.95 → 9.78 |

### Startup and memory

Original → sglang-omni → Mini. Startup runs from launch to a healthy server. Ready memory is the GPU memory in use then; peak is the highest during the run.

| Model | Startup s | Ready MiB | Peak MiB |
|:---|---:|---:|---:|
| V2 Pro | 15.6 → 81.1 → 21.5 | 2,841 → 7,575 → 7,611 | 9,789 → 10,387 → 10,397 |
| V2 ProPlus | 15.0 → 82.0 → 18.5 | 2,885 → 8,129 → 8,139 | 10,405 → 11,653 → 11,611 |
| V5turbo | 14.0 → 77.5 → 22.2 | 3,329 → 7,983 → 8,053 | 9,383 → 10,971 → 10,991 |
| V5dev | 13.2 → 84.8 → 15.6 | 3,329 → 8,173 → 8,221 | 9,387 → 11,181 → 11,205 |

The original's short TTFB dropped to 0.23-0.29 s (V5dev 1.0 s) when the request followed a short one with the same voice, and was about 1.2 s (V5dev 1.8-2.0 s) right after a document or a change of voice; the table gives the median of three. Its 1k and 10k TTFB is the time to finish the first batch of 32 sentences. Its startup does no warm-up, and its first request took 5-6 s.

### Quality

- **sglang-omni and Mini:** V2 Pro and ProPlus returned byte-identical audio on all 17 streamed probes. V5 samples differ because Mini builds the mel filterbank with torchaudio; on 84 clips per model the Whisper-large-v3 error rate was the same (0.0282 for V5turbo, 0.0295 for V5dev) and speaker similarity moved by 0.0002.
- **Original:** not scored in this run.

## Notes

- `--torch-compile` compiles the decoder's last LayerNorm and the top-p sampler with torch.compile. On an H100 it sped up top-p requests by 2-9% and default sampling by under 3%, and adds 4-6 s to startup, so it is off by default.
- If Triton fails to compile on your machine, set `MINI_GPT_SOVITS_DISABLE_TRITON=1` to run the plain PyTorch paths. They are several times slower.
- `pip install -e .[test]` and `pytest` run the CPU unit tests; on macOS only those of the launcher.
