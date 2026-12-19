# Mini-GPT-SoVITS

A small, fast inference server for [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) on NVIDIA GPUs, for Linux and Windows. It runs the whole model in one process: the text frontend, BERT and the reference encoders, a continuous-batching text-to-semantic decoder with CUDA graphs and Triton kernels, and the SoVITS vocoder, each on its own CUDA stream.

Supported checkpoints, converted to safetensors:

| Model | Sample rate |
| --- | --- |
| [XXXXRT/GPT-SoVITS-v2Pro](https://huggingface.co/XXXXRT/GPT-SoVITS-v2Pro) | 32 kHz |
| [XXXXRT/GPT-SoVITS-v2ProPlus](https://huggingface.co/XXXXRT/GPT-SoVITS-v2ProPlus) | 32 kHz |
| [XXXXRT/GPT-SoVITS-v5turbo](https://huggingface.co/XXXXRT/GPT-SoVITS-v5turbo) | 48 kHz |
| [XXXXRT/GPT-SoVITS-v5dev](https://huggingface.co/XXXXRT/GPT-SoVITS-v5dev) | 48 kHz |

## Install

Install a CUDA build of PyTorch first ([pytorch.org](https://pytorch.org/get-started/locally/)) and the FFmpeg shared libraries, which torchaudio reads audio through ([TorchCodec](https://github.com/pytorch/torchcodec#installing-torchcodec): `apt install ffmpeg`, or `conda install -c conda-forge ffmpeg` on Linux and Windows). Then:

```bash
pip install -e .
```

`jieba_fast` builds from source, so Windows needs the Microsoft C++ Build Tools.

On Linux with an SM80 or SM90 GPU, `pip install -e .[fa3]` adds FlashAttention-3 for BERT and the V5 flow model.

## Serve

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000
```

```bash
curl -s http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "今天的天气很好。", "ref_audio": "/path/to/reference.wav", "ref_text": "参考音频的文字。", "response_format": "wav"}' \
  -o out.wav
```

`ref_audio` is a path on the server or a base64 `data:` URI, 3-10 seconds long. Set `"stream": true` for 16-bit PCM chunks as each sentence is ready, with `"stream_format": "sse"` for server-sent events.

## Notes

- Requests with `top_p` below 1 decode one step at a time outside the captured multi-step graphs, about ten times slower than the default sampling.
- If Triton fails to compile on your machine, set `MINI_GPT_SOVITS_DISABLE_TRITON=1` to run the plain PyTorch paths. They are several times slower.
- `pip install -e .[test]` and `pytest` run the CPU unit tests.
