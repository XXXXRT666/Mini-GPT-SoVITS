# Mini-GPT-SoVITS

A small, fast inference server for [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) on NVIDIA GPUs, for Linux and Windows, and on Apple Silicon Macs. On NVIDIA it runs the whole model in one process: the text frontend, BERT and the reference encoders, a continuous-batching text-to-semantic decoder with CUDA graphs and Triton kernels, and the SoVITS vocoder, each on its own CUDA stream. On macOS the same server is a C++ program on [MLX](https://github.com/ml-explore/mlx), with no Python at run time.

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

Install a CUDA build of PyTorch first ([pytorch.org](https://pytorch.org/get-started/locally/)) and the FFmpeg shared libraries, which torchaudio reads audio through ([TorchCodec](https://github.com/pytorch/torchcodec#installing-torchcodec): `apt install ffmpeg`, or `conda install -c conda-forge ffmpeg` on Linux and Windows). Then:

```bash
pip install -e .
```

`jieba_fast` and `opencc` build from source, so Windows needs the Microsoft C++ Build Tools and CMake.

On Linux with an SM80 or SM90 GPU, the `fa3` extra adds FlashAttention-3 for BERT and the V5 flow model. It installs PyTorch's flash-attn-3 wheel, which is only on PyTorch's index; use the index of your PyTorch build's CUDA version: `cu132` for the PyTorch wheels on PyPI, `cu126`, `cu128` or `cu129` for CUDA 12 builds.

```bash
pip install -e .[fa3] --extra-index-url https://download.pytorch.org/whl/cu132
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

## Notes

- `--torch-compile` compiles the decoder's last LayerNorm and the top-p sampler with torch.compile. On an H100 it sped up top-p requests by 2-9% and default sampling by under 3%, and adds 4-6 s to startup, so it is off by default.
- If Triton fails to compile on your machine, set `MINI_GPT_SOVITS_DISABLE_TRITON=1` to run the plain PyTorch paths. They are several times slower.
- `pip install -e .[test]` and `pytest` run the CPU unit tests; on macOS only those of the launcher.
