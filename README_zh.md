# Mini-GPT-SoVITS

[English](README.md) | 简体中文

一个轻量、快速的 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 推理服务，支持 Linux 和 Windows 上的 NVIDIA 显卡，以及 Apple Silicon Mac。NVIDIA 显卡上是纯 Python 实现；macOS 上是基于 [MLX](https://github.com/ml-explore/mlx) 的 C++ 程序，运行时不需要 Python。

在一张 H100 上和原版 GPT-SoVITS 相比，128 并发时的吞吐是原版的 **51–127 倍**。单个请求合成一句话快 **14–19 倍**，合成 1,000 字或 10,000 字的长文快 **11–76 倍**。合成一万字的中文长文（约 29 分钟音频）只要 **1.8–9.8 秒**，RTF 为 **0.001–0.006**。详见[性能测试](#性能测试)。

本仓库移植自 [SGLang-Omni](https://github.com/sgl-project/sglang-omni) 对 GPT-SoVITS 的支持，去掉了对 SGLang 的依赖：PyTorch 模型和推理引擎来自 [#5263](https://github.com/sgl-project/sglang-omni/pull/5263)，NVIDIA 上的 overlap 和批处理来自 [#5409](https://github.com/sgl-project/sglang-omni/pull/5409)，MLX 运行时来自 [#5343](https://github.com/sgl-project/sglang-omni/pull/5343)。

支持以下模型，权重均已转换为 safetensors：

| 模型 | 采样率 |
| --- | --- |
| [XXXXRT/GPT-SoVITS-v2Pro](https://huggingface.co/XXXXRT/GPT-SoVITS-v2Pro) | 32 kHz |
| [XXXXRT/GPT-SoVITS-v2ProPlus](https://huggingface.co/XXXXRT/GPT-SoVITS-v2ProPlus) | 32 kHz |
| [XXXXRT/GPT-SoVITS-v5turbo](https://huggingface.co/XXXXRT/GPT-SoVITS-v5turbo) | 48 kHz |
| [XXXXRT/GPT-SoVITS-v5dev](https://huggingface.co/XXXXRT/GPT-SoVITS-v5dev) | 48 kHz |

## 安装

需要 Python 3.15 或更新版本，因为可选依赖是用 `lazy import`（PEP 810）延迟导入的。

### Linux 和 Windows

先安装 FFmpeg 共享库，torchaudio 通过 [TorchCodec](https://github.com/pytorch/torchcodec#installing-torchcodec) 用它读取音频。可以用 `apt install ffmpeg` 或 `conda install -c conda-forge ffmpeg` 安装，也可以直接下载 FFmpeg 9 的 shared 构建：[Windows](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-win64-gpl-shared-9.1.zip)（把其中的 `bin` 目录加到 `PATH`）、[Linux](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-linux64-gpl-shared-9.1.tar.xz)（把其中的 `lib` 目录加到 `LD_LIBRARY_PATH`）。然后用 [uv](https://docs.astral.sh/uv/) 安装：

```bash
uv pip install -e .
```

uv 会安装 PyTorch 的 CUDA 13.2 构建，需要支持 CUDA 13.0 或更新版本的 NVIDIA 驱动。用 pip 安装时，要加上 PyTorch 的源：

```bash
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu132
```

`jieba_fast` 和 `opencc` 需要从源码编译，所以 Windows 上要先装 Microsoft C++ Build Tools 和 CMake。

在 Linux 上使用 SM80 或 SM90 显卡时，可以安装 `fa3` extra，让 BERT 和 V5 的 flow 模型用上 FlashAttention-3。它会从同一个源安装 PyTorch 的 flash-attn-3 wheel：

```bash
uv pip install -e .[fa3]
```

### macOS（Apple Silicon）

先安装带 Metal 编译器的 Xcode（`xcodebuild -downloadComponent MetalToolchain`）、[uv](https://docs.astral.sh/uv/) 和 git，然后编译 MLX 运行时并安装启动器：

```bash
./native/build.sh
pip install -e .
```

`native/build.sh` 会先编译固定版本的 MLX，并打上 `native/scripts/mlx-patches` 里的补丁，再把 `gpt_sovits_server` 和中文词典编译到 `native/out`。第一次编译需要几分钟。在 macOS 上，`pip install` 只会安装用来下载模型的 Hugging Face 客户端。

## 启动服务

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000
```

```bash
curl -s http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "今天的天气很好。", "ref_audio": "/path/to/reference.wav", "ref_text": "参考音频的文字。", "response_format": "wav"}' \
  -o out.wav
```

`ref_audio` 可以是服务器上的文件路径，也可以是 base64 的 `data:` URI，长度 3 到 10 秒。设置 `"stream": true` 后，每句话合成好就立即返回：默认先返回一个不带长度的 WAV 头，后面是 16 位 PCM；`"response_format": "pcm"` 时直接返回 PCM；`"stream_format": "sse"` 时以 server-sent events 返回。响应头 `x-speech-id` 是这次请求的 ID，流式请求的结果（结束原因和 token 数，或者错误信息）会在 `GET /v1/audio/speech/{id}` 保留十分钟。

在 macOS 上，服务一次只处理一个请求，最多再排队两个（`--max-queued-requests`），其余请求返回 503。`ref_audio` 只能指向 `--allowed-local-media-path` 下的文件。`--semantic-bits 16` 让文本到语义模型使用 float16，而不是 6 bit 量化；`--native-server` 或环境变量 `MINI_GPT_SOVITS_NATIVE_SERVER` 可以指定在别处编译好的运行时。

## 网页

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000 --webui
```

加上 `--webui` 后，`http://127.0.0.1:8000/` 会提供一个网页，Linux、Windows 和 macOS 上都一样。上传或录制一段 3 到 10 秒的参考音频，填上它的文本和要合成的文本，音频会边生成边播放；每条结果都会记录耗时，并可以下载 WAV。网页只和提供它的服务通信，设置保存在浏览器里。

## 使用自己的权重

```bash
mini-gpt-sovits convert --gpt GPT_weights_v2ProPlus/my-voice-e15.ckpt --sovits SoVITS_weights_v2ProPlus/my-voice_e8_s200.pth --output my-voice
mini-gpt-sovits --model my-voice
```

`convert` 读取原版 GPT-SoVITS 训练产出的文件：文本到语义模型的 `.ckpt`、SoVITS 的 `.pth`，或者两者都给，没给的那个用官方发布的模型。微调得到的 `.pth` 里记录了版本（v2Pro、v2ProPlus、v5dev 或 v5turbo）；官方发布的或较早的文件需要用 `--version` 指定。V5 的 LoRA 微调会合并进官方发布的 V5 权重。其余部分（BERT、HuBERT、G2PW、前端用到的数据表、说话人验证模型，以及 V5 的声码器）从官方发布的模型硬链接或复制过来，所以转换出的目录是完整的，在所有平台上都能直接加载。复制时大约占 1.7 GB；和 Hugging Face 缓存在同一块盘上时，只比转换后的权重多一点。读取文件时不会执行其中的 pickle 代码，和官方模型结构不同的文件会被拒绝。转换在 CPU 上进行；在 macOS 上需要先用 `pip install -e .[convert]` 安装 PyTorch。

## 性能测试

测试用的是一张 H100 80GB。C 是并发请求数，每个请求各用一条连接。sglang-omni 和 Mini 在 C1、C8、C32、C128 下分别发 48、96、192、1,024 个 WAV 请求，原版分别发 24、48、96、384 个。

### 并发吞吐（WAV）

数值是每秒生成的音频秒数，依次为原版 → sglang-omni → Mini。最后一列是 Mini 的吞吐是原版的几倍。

| 模型 | C1 | C8 | C32 | C128 | C128 P95 延迟 | Mini 相对原版（C1 / C128） |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 4.9 → 75.6 → 79.6× | 5.4 → 300.8 → 331.0× | 6.1 → 563.3 → 619.2× | 6.1 → 732.5 → 772.9× | 107.2 s → 983 ms → 905 ms | 16× / **127×** |
| V2 ProPlus | 4.5 → 73.6 → 80.7× | 5.0 → 284.7 → 330.6× | 5.9 → 496.6 → 581.1× | 5.9 → 629.6 → 686.1× | 110.5 s → 1,134 ms → 1,010 ms | 18× / **116×** |
| V5turbo | 4.5 → 66.3 → 65.8× | 5.1 → 217.4 → 208.5× | 5.6 → 340.4 → 334.7× | 5.7 → 378.1 → 357.9× | 113.7 s → 1,847 ms → 1,963 ms | 14× / **62×** |
| V5dev | 2.7 → 46.9 → 50.4× | 2.9 → 98.5 → 106.5× | 3.1 → 130.6 → 138.2× | 2.7 → 132.5 → 139.7× | 252.5 s → 5,016 ms → 4,695 ms | 19× / **51×** |

### 单请求流式输出（PCM16）

取多次测试的中位数，依次为原版 → sglang-omni → Mini。首包是从发出请求到收到第一段音频的时间。短句只有一句话，1k 和 10k 分别是 1,000 字和 10,000 字的中文文章。最后一列是 Mini 合成完 1k 和 10k 长文的速度是原版的几倍。

| 模型 | 短句首包 ms | 1k 首包 ms | 1k 总耗时 s | 10k 首包 ms | 10k 总耗时 s | Mini 相对原版（1k / 10k 总耗时） |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 1,159 → 43.3 → 38.6 | 1,212 → 61.6 → 58.8 | 3.57 → 0.28 → 0.29 | 1,113 → 74.4 → 66.7 | 45.6 → 1.80 → 1.80 | 12× / 25× |
| V2 ProPlus | 1,213 → 45.0 → 38.3 | 1,192 → 63.5 → 58.9 | 3.57 → 0.33 → 0.32 | 1,276 → 71.8 → 66.8 | 76.4 → 2.12 → 2.10 | 11× / 36× |
| V5turbo | 1,154 → 48.2 → 47.1 | 3,830 → 69.0 → 68.0 | 10.5 → 0.51 → 0.52 | 3,845 → 73.4 → 76.1 | 107.3 → 3.84 → 3.89 | 20× / 28× |
| V5dev | 1,827 → 70.0 → 62.2 | 31,348 → 92.5 → 85.0 | 78.3 → 1.16 → 1.12 | 29,969 → 100.4 → 93.1 | 744.3 → 9.95 → 9.78 | 70× / 76× |

### 启动时间和显存

依次为原版 → sglang-omni → Mini。启动时间从进程启动算起，到服务可以接收请求为止；峰值显存是整个测试中显存占用的最高值。

| 模型 | 启动时间 s | 峰值显存 MiB |
|:---|---:|---:|
| V2 Pro | 15.6 → 81.1 → 21.5 | 9,789 → 10,387 → 10,397 |
| V2 ProPlus | 15.0 → 82.0 → 18.5 | 10,405 → 11,653 → 11,611 |
| V5turbo | 14.0 → 77.5 → 22.2 | 9,383 → 10,971 → 10,991 |
| V5dev | 13.2 → 84.8 → 15.6 | 9,387 → 11,181 → 11,205 |

### Apple Silicon Mac

数据来自 sgl-project/sglang-omni#5343，本仓库的 C++ 运行时就是从那里搬来的：一台 M4 MacBook Air（10 核 GPU，32 GB），在进程内测量，不经过 HTTP。

文本到语义解码：解码一句话的 100 步（前面有 250 个 token 的提示），对照原版的 MLX 解码器（[`Accel` 分支 `67b89e3`](https://github.com/XXXXRT666/GPT-SoVITS/tree/67b89e31fb8be7392cd930287348888bc9bd8092)）。

| 解码器 | 每步耗时 | 每秒 token 数 |
|:---|---:|---:|
| 原版，float16 | 4.86 ms | 206 |
| 原版，8 bit | 3.93 ms | 254 |
| 原版，MXFP4 | 3.59 ms | 279 |
| Mini，float16 | 2.81 ms | 356 |
| Mini，6 bit（默认） | **1.79 ms** | **559** |

完整请求，参考音频已经提前编码好。

| 模型 | 一句 4 秒的话 | 流式首包 | 1,000 字 | 长文的实时倍数 | 峰值内存 |
|:---|---:|---:|---:|---:|---:|
| V2 Pro | 0.26 s | 0.21 s | 6.1 s | 29× | 2.0 GiB |
| V2 ProPlus | 0.31 s | 0.23 s | 8.7 s | 20× | 2.3 GiB |
| V5turbo | 0.66 s | 0.50 s | 24.3 s | 7.2× | 2.4 GiB |
| V5dev | 1.76 s | 1.47 s | 82.0 s | 2.1× | 2.4 GiB |

## 其他说明

- `--torch-compile` 会用 torch.compile 编译解码器最后的 LayerNorm 和 top-p 采样器。在 H100 上，它让 top-p 请求快 2–9%，默认采样快不到 3%，但启动时间会多 4–6 秒，所以默认关闭。
- 如果 Triton 在你的机器上编译失败，可以设置 `MINI_GPT_SOVITS_DISABLE_TRITON=1`，改用纯 PyTorch 实现，速度会慢好几倍。
- 用 `pip install -e .[test]` 安装后运行 `pytest`，可以跑 CPU 上的单元测试；在 macOS 上只会跑启动器相关的测试。
