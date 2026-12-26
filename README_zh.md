# Mini-GPT-SoVITS

[English](README.md) | 简体中文

Mini-GPT-SoVITS 是一个轻量、高性能的 [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS) 推理服务，支持 Linux 和 Windows 上的 NVIDIA GPU 以及 Apple Silicon Mac。在 NVIDIA GPU 上采用纯 Python 实现；在 macOS 上是基于 [MLX](https://github.com/ml-explore/mlx) 的 C++ 程序，运行时不依赖 Python。

在单张 H100 上，与原版 GPT-SoVITS 相比，128 并发下的吞吐量为原版的 **51–127 倍**；单请求合成单句的速度为原版的 **14–19 倍**，合成 1,000 字或 10,000 字长文的速度为原版的 **11–76 倍**。合成一万字的中文长文（约 29 分钟音频）仅需 **1.8–9.8 秒**，RTF 为 **0.001–0.006**。详见[性能测试](#性能测试)。

本项目移植自 [SGLang-Omni](https://github.com/sgl-project/sglang-omni) 中的 GPT-SoVITS 支持，并移除了对 SGLang 的依赖：PyTorch 模型与推理引擎来自 [#5263](https://github.com/sgl-project/sglang-omni/pull/5263)，NVIDIA 平台上的计算重叠与批处理来自 [#5409](https://github.com/sgl-project/sglang-omni/pull/5409)，MLX 运行时来自 [#5343](https://github.com/sgl-project/sglang-omni/pull/5343)。

支持的模型如下，权重均已转换为 safetensors 格式：

| 模型 | 采样率 | 下载 |
| --- | --- | --- |
| `XXXXRT/GPT-SoVITS-v2Pro` | 32 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v2Pro) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v2Pro) |
| `XXXXRT/GPT-SoVITS-v2ProPlus` | 32 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v2ProPlus) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v2ProPlus) |
| `XXXXRT/GPT-SoVITS-v5turbo` | 48 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v5turbo) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v5turbo) |
| `XXXXRT/GPT-SoVITS-v5dev` | 48 kHz | [Hugging Face](https://huggingface.co/XXXXRT/GPT-SoVITS-v5dev) · [ModelScope](https://modelscope.cn/models/XXXXRT/GPT-SoVITS-v5dev) |

Hugging Face 与 ModelScope 上的文件完全相同；加上 `--hub modelscope` 即从 ModelScope 下载。

## 安装

要求 Python 3.15 及以上版本：本项目使用 PEP 810 的 `lazy import` 语句延迟导入可选依赖。

### Linux 和 Windows

首先安装 FFmpeg 共享库，可通过 `apt install ffmpeg` 或 `conda install -c conda-forge ffmpeg` 安装，也可下载 FFmpeg 9 的共享库构建：[Windows](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-win64-gpl-shared-9.1.zip)（将其中的 `bin` 目录加入 `PATH`）、[Linux](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-linux64-gpl-shared-9.1.tar.xz)（将其中的 `lib` 目录加入 `LD_LIBRARY_PATH`）。然后使用 [uv](https://docs.astral.sh/uv/) 安装本项目：

```bash
uv pip install -e .
```

uv 将安装 PyTorch 的 CUDA 13.2 版本，要求 NVIDIA 驱动支持 CUDA 13.0 及以上版本。使用 pip 安装时，需指定 PyTorch 的软件源：

```bash
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu132
```

安装时还会从本仓库的 Release 下载编译好的 CUDA 核（1.3 MB）。

`jieba_fast` 与 `opencc` 需从源码编译，因此在 Windows 上需预先安装 Microsoft C++ Build Tools 和 CMake。

在 Linux 上使用 SM80 或 SM90 GPU 时，可安装 `fa3` 扩展，为 BERT 和 V5 的 flow 模型启用 FlashAttention-3。该扩展从同一软件源安装 PyTorch 发布的 flash-attn-3 wheel：

```bash
uv pip install -e .[fa3]
```

### macOS（Apple Silicon）

首先安装包含 Metal 编译器的 Xcode（`xcodebuild -downloadComponent MetalToolchain`）、[uv](https://docs.astral.sh/uv/) 和 git，然后编译 MLX 运行时并安装启动器：

```bash
./native/build.sh
pip install -e .
```

`native/build.sh` 首先编译固定版本的 MLX 并应用 `native/scripts/mlx-patches` 中的补丁，然后将 `gpt_sovits_server` 与中文词典编译至 `native/out`。首次编译需要数分钟。在 macOS 上，`pip install` 仅安装用于下载模型的 Hugging Face 与 ModelScope 客户端。

## 启动服务

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000
```

```bash
curl -s http://127.0.0.1:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input": "今天的天气很好。", "ref_audio": "/path/to/reference.wav", "ref_text": "参考音频的文字。", "response_format": "wav"}' \
  -o out.wav
```

默认开启分句，`input` 最多接受 30,000 个字符，标点和换行也计入长度。`max_new_tokens` 控制整篇共享的语义 token 预算，取值范围为 1 到 270,000，默认值为 270,000。按每秒 25 个语义 token 计算，默认预算在正常语速下约对应 3 小时语音。每段仍有独立的长度限制。

`ref_audio` 可以是服务器上的文件路径或 base64 编码的 `data:` URI，时长须为 3–10 秒。设置 `"stream": true` 后，每句合成完成即返回：默认格式为不含长度信息的 WAV 头加 16 位 PCM；设置 `"response_format": "pcm"` 时返回原始 PCM；设置 `"stream_format": "sse"` 时以 server-sent events 返回。响应头 `x-speech-id` 为本次请求的 ID；流式请求的结果（结束原因与 token 数，或错误信息）可通过 `GET /v1/audio/speech/{id}` 查询，保留十分钟。

在 macOS 上，服务每次处理一个请求，排队上限为两个（`--max-queued-requests`），超出的请求返回 503。`ref_audio` 仅能引用 `--allowed-local-media-path` 目录下的文件。`--semantic-bits 16` 使文本到语义模型以 float16 运行，而非 6 bit 量化；`--native-server` 或环境变量 `MINI_GPT_SOVITS_NATIVE_SERVER` 可指定在其他位置编译的运行时。

## 网页

```bash
mini-gpt-sovits --model XXXXRT/GPT-SoVITS-v2ProPlus --port 8000 --webui
```

启用 `--webui` 后，服务会在 `http://127.0.0.1:8000/` 提供网页界面，Linux、Windows 和 macOS 上功能一致。上传或录制一段 3–10 秒的参考音频，并填写其对应文本与待合成文本，音频将在生成过程中同步播放。每条结果均记录耗时，并支持下载 WAV。网页仅与提供它的服务通信，设置保存在浏览器本地。

## 使用自定义权重

```bash
mini-gpt-sovits convert --gpt GPT_weights_v2ProPlus/my-voice-e15.ckpt --sovits SoVITS_weights_v2ProPlus/my-voice_e8_s200.pth --output my-voice
mini-gpt-sovits --model my-voice
```

`convert` 读取原版 GPT-SoVITS 训练生成的文件：文本到语义模型的 `.ckpt`、SoVITS 的 `.pth`，或二者同时提供；未提供的部分使用官方发布的模型。微调得到的 `.pth` 中记录了模型版本（v2Pro、v2ProPlus、v5dev 或 v5turbo）；官方发布的文件或较早版本的文件需通过 `--version` 指定版本。V5 的 LoRA 微调权重会合并到官方发布的 V5 权重中。其余组件（BERT、HuBERT、G2PW、前端数据表、说话人验证模型及 V5 声码器）从官方发布的模型硬链接或复制，因此转换得到的目录是完整的，可在所有平台上直接加载。以复制方式生成的目录约占 1.7 GB；与下载缓存位于同一磁盘时，占用空间仅略大于转换后的权重。读取文件时不会执行其中的 pickle 代码，与官方模型结构不一致的文件将被拒绝。转换在 CPU 上完成；在 macOS 上需先通过 `pip install -e .[convert]` 安装 PyTorch。

## 性能测试

测试平台为单张 H100 80GB。C 表示并发请求数，每个请求使用独立连接。sglang-omni 与 Mini 在 C1、C8、C32、C128 下分别接收 48、96、192、1,024 个 WAV 请求，原版分别接收 24、48、96、384 个。

### 并发吞吐（WAV）

数值为每秒生成的音频时长（秒），依次为原版 → sglang-omni → Mini。最后一列为 Mini 相对原版的吞吐倍数。

| 模型 | C1 | C8 | C32 | C128 | C128 P95 延迟 | Mini 相对原版（C1 / C128） |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 4.9 → 75.6 → 79.6× | 5.4 → 300.8 → 331.0× | 6.1 → 563.3 → 619.2× | 6.1 → 732.5 → 772.9× | 107.2 s → 983 ms → 905 ms | 16× / **127×** |
| V2 ProPlus | 4.5 → 73.6 → 80.7× | 5.0 → 284.7 → 330.6× | 5.9 → 496.6 → 581.1× | 5.9 → 629.6 → 686.1× | 110.5 s → 1,134 ms → 1,010 ms | 18× / **116×** |
| V5turbo | 4.5 → 66.3 → 65.8× | 5.1 → 217.4 → 208.5× | 5.6 → 340.4 → 334.7× | 5.7 → 378.1 → 357.9× | 113.7 s → 1,847 ms → 1,963 ms | 14× / **62×** |
| V5dev | 2.7 → 46.9 → 50.4× | 2.9 → 98.5 → 106.5× | 3.1 → 130.6 → 138.2× | 2.7 → 132.5 → 139.7× | 252.5 s → 5,016 ms → 4,695 ms | 19× / **51×** |

### 单请求流式输出（PCM16）

数值为多次测试的中位数，依次为原版 → sglang-omni → Mini。TTFT 为从发出请求到收到第一段音频的时间。短句为单句文本，1k 与 10k 分别为 1,000 字和 10,000 字的中文文章。最后一列为 Mini 在 1k 与 10k 总耗时上相对原版的加速比。

| 模型 | 短句 TTFT ms | 1k TTFT ms | 1k 总耗时 s | 10k TTFT ms | 10k 总耗时 s | Mini 相对原版（1k / 10k 总耗时） |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 1,159 → 43.3 → 38.6 | 1,212 → 61.6 → 58.8 | 3.57 → 0.28 → 0.29 | 1,113 → 74.4 → 66.7 | 45.6 → 1.80 → 1.80 | 12× / 25× |
| V2 ProPlus | 1,213 → 45.0 → 38.3 | 1,192 → 63.5 → 58.9 | 3.57 → 0.33 → 0.32 | 1,276 → 71.8 → 66.8 | 76.4 → 2.12 → 2.10 | 11× / 36× |
| V5turbo | 1,154 → 48.2 → 47.1 | 3,830 → 69.0 → 68.0 | 10.5 → 0.51 → 0.52 | 3,845 → 73.4 → 76.1 | 107.3 → 3.84 → 3.89 | 20× / 28× |
| V5dev | 1,827 → 70.0 → 62.2 | 31,348 → 92.5 → 85.0 | 78.3 → 1.16 → 1.12 | 29,969 → 100.4 → 93.1 | 744.3 → 9.95 → 9.78 | 70× / 76× |

### 启动时间和显存

依次为原版 → sglang-omni → Mini。启动时间为从进程启动到服务可接收请求的时间；峰值显存为整个测试期间显存占用的最大值。

| 模型 | 启动时间 s | 峰值显存 MiB |
|:---|---:|---:|
| V2 Pro | 15.6 → 81.1 → 21.5 | 9,789 → 10,387 → 10,397 |
| V2 ProPlus | 15.0 → 82.0 → 18.5 | 10,405 → 11,653 → 11,611 |
| V5turbo | 14.0 → 77.5 → 22.2 | 9,383 → 10,971 → 10,991 |
| V5dev | 13.2 → 84.8 → 15.6 | 9,387 → 11,181 → 11,205 |

### Apple Silicon（M4 MacBook Air）

250 token prompt，解码 100 步。

| 解码器 | 每步耗时 | TPS |
|:---|---:|---:|
| 原版（float16） | 4.86 ms | 206 |
| 原版（8 bit） | 3.93 ms | 254 |
| 原版（MXFP4） | 3.59 ms | 279 |
| Mini（float16） | 2.81 ms | 356 |
| Mini（6 bit，默认） | **1.79 ms** | **559** |

端到端：

| 模型 | 单句（4 s 音频） | 流式 TTFT | 1,000 字（176 s 音频） | 1,000 字 RTF | 峰值内存 |
|:---|---:|---:|---:|---:|---:|
| V2 Pro | 0.26 s | 0.21 s | 6.1 s | 0.035 | 2.0 GiB |
| V2 ProPlus | 0.31 s | 0.23 s | 8.7 s | 0.049 | 2.3 GiB |
| V5turbo | 0.66 s | 0.50 s | 24.3 s | 0.138 | 2.4 GiB |
| V5dev | 1.76 s | 1.47 s | 82.0 s | 0.466 | 2.4 GiB |

## 其他说明

- `--torch-compile` 使用 torch.compile 编译解码器末尾的 LayerNorm 和 top-p 采样器。在 H100 上，该选项使 top-p 请求提速 2–9%，默认采样提速不足 3%，但会使启动时间增加 4–6 秒，因此默认关闭。
- `--max-rows` 设置同时解码的句子数，默认 32。这些句子共用一块 KV 缓存，放不下的句子会排队。每个 token 占 48 KB，32 行共 2.3 GiB，行数更多时最多 6 GiB，显存不足时会自动减小。也可以用 `--kv-cache-tokens` 直接指定缓存能放多少个 token。
- 若 Triton 编译失败，可设置 `MINI_GPT_SOVITS_DISABLE_TRITON=1` 改用纯 PyTorch 实现，但速度会下降数倍。
- 在 RTX 30、40、50 系以及 A100、H100、H200 上，T2S 模型的大部分计算以及所有 SoVITS 模型使用 `mini_gpt_sovits/cuda_kernels` 中的 CUDA 核。这些核基于 [CUTLASS](https://github.com/NVIDIA/cutlass) 编写。安装时会下载编译好的核；如果下载失败，或者修改过 `.cu` 文件，服务会在用到时用 PyTorch 自带的编译器编译缺少的核，需先下载 44 MB 的头文件，编译在 8 个 CPU 核上约需 10–20 秒。如果想在安装时编译，请先装好 PyTorch 和 setuptools，再加上 `--no-build-isolation`。若编译或加载失败，可设置 `MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS=1` 改用 Triton 实现，其他显卡默认使用该实现。`python packaging/compile_kernels.py` 可提前编译所有显卡的核。`python packaging/tune_kernels.py` 可在当前显卡上测量两种实现的耗时。
- 通过 `pip install -e .[test]` 安装测试依赖后运行 `pytest`，即可执行 CPU 单元测试；在 macOS 上仅执行启动器相关测试。
