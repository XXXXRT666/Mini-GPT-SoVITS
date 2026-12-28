# Mini-GPT-SoVITS

[English](README.md) | 简体中文

Mini-GPT-SoVITS 是一个轻量、高性能的 [GPT-SoVITS](https://github.com/bilibili/GPT-SoVITS) 推理服务，支持 Linux 和 Windows 上的 NVIDIA GPU 以及 Apple Silicon Mac。在 NVIDIA GPU 上使用 PyTorch 和自行编写的 CUDA 核；在 macOS 上是基于 [MLX](https://github.com/ml-explore/mlx) 的 C++ 程序，运行时不依赖 Python。

在单张 H200 上，128 并发时每秒可生成 **295–1,377 秒**音频（因模型而异），单句的 TTFT 为 **18–33 ms**。合成一万字的中文长文（约 29 分钟音频）仅需 **0.9–5.8 秒**，RTF 为 **0.0005–0.0033**；在 RTX 4060 Ti 上需要 **6–43 秒**。详见[性能测试](#性能测试)。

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

在 Linux 上使用 SM80 或 SM90 GPU 时，可安装 `fa3` 扩展，为 BERT 启用 FlashAttention-3；停用 CUDA 核时，V5 的 flow 模型也会使用它。该扩展从同一软件源安装 PyTorch 发布的 flash-attn-3 wheel：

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

启用 `--webui` 后，服务会在 `http://127.0.0.1:8000/` 提供网页界面，Linux、Windows 和 macOS 上功能一致。上传、录制或拖入一段 3–10 秒的参考音频，并填写其对应文本与待合成文本，音频将在生成过程中同步播放，可随时暂停或拖动进度。每条结果均显示耗时与随机种子，并支持下载 WAV。网页仅与提供它的服务通信，设置保存在浏览器本地。

## 使用自定义权重

```bash
mini-gpt-sovits convert --gpt GPT_weights_v2ProPlus/my-voice-e15.ckpt --sovits SoVITS_weights_v2ProPlus/my-voice_e8_s200.pth --output my-voice
mini-gpt-sovits --model my-voice
```

`convert` 读取原版 GPT-SoVITS 训练生成的文件：文本到语义模型的 `.ckpt`、SoVITS 的 `.pth`，或二者同时提供；未提供的部分使用官方发布的模型。微调得到的 `.pth` 中记录了模型版本（v2Pro、v2ProPlus、v5dev 或 v5turbo）；官方发布的文件或较早版本的文件需通过 `--version` 指定版本。V5 的 LoRA 微调权重会合并到官方发布的 V5 权重中。其余组件（BERT、HuBERT、G2PW、前端数据表、说话人验证模型及 V5 声码器）从官方发布的模型硬链接或复制，因此转换得到的目录是完整的，可在所有平台上直接加载。以复制方式生成的目录约占 1.7 GB；与下载缓存位于同一磁盘时，占用空间仅略大于转换后的权重。读取文件时不会执行其中的 pickle 代码，与官方模型结构不一致的文件将被拒绝。转换在 CPU 上完成；在 macOS 上需先通过 `pip install -e .[convert]` 安装 PyTorch。

## 性能测试

每张显卡运行一个服务。

- **并发请求**：C1 至 C128 表示 1 至 128 个 WAV 请求并发，使用默认参数，数值为每秒生成的音频时长（秒）。启动时间为从进程启动到服务可接收请求的时间；峰值显存为整个测试期间显存占用的最大值。
- **流式输出**：每次一个 PCM 请求，使用 `--max-rows 128` 和 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。TTFT 为从发出请求到收到第一段音频的时间。短句为单句文本，1k 与 10k 分别为 1,000 字和 10,000 字的中文文章。RTF 为总耗时除以音频时长。使用默认的 32 行时，V2 Pro 与 V2 ProPlus 合成 10k 的总耗时增加 5–26%，V5 增加不超过 7%，其余各列最多相差约 8%。

### H200

并发请求：

| 模型 | C1 | C8 | C32 | C128 | C128 P95 延迟 ms | 启动时间 s | 峰值显存 GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| V2 Pro | 176 | 738 | 1,136 | 1,377 | 503 | 11.9 | 9.6 |
| V2 ProPlus | 173 | 688 | 1,056 | 1,223 | 565 | 13.6 | 10.4 |
| V5turbo | 141 | 438 | 665 | 721 | 960 | 13.6 | 11.1 |
| V5dev | 102 | 224 | 285 | 295 | 2,473 | 12.7 | 12.2 |

流式输出：

| 模型 | 短句 TTFT ms | 1k TTFT ms | 1k 总耗时 s | 10k TTFT ms | 10k 总耗时 s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 18.4 | 27.8 | 0.162 | 32.9 | 0.87 | 0.00049 |
| V2 ProPlus | 18.6 | 28.9 | 0.178 | 33.6 | 1.02 | 0.00058 |
| V5turbo | 24.5 | 33.7 | 0.283 | 38.7 | 2.04 | 0.0012 |
| V5dev | 33.2 | 44.5 | 0.666 | 49.8 | 5.79 | 0.0033 |

<details>
<summary><b>RTX 5090</b></summary>

并发请求：

| 模型 | C1 | C8 | C32 | C128 | C128 P95 延迟 ms | 启动时间 s | 峰值显存 GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| V2 Pro | 179 | 576 | 921 | 1,007 | 790 | 7.3 | 9.6 |
| V2 ProPlus | 171 | 536 | 796 | 861 | 896 | 7.4 | 10.5 |
| V5turbo | 120 | 284 | 425 | 441 | 1,569 | 7.4 | 10.8 |
| V5dev | 75 | 132 | 164 | 169 | 4,352 | 7.6 | 11.8 |

流式输出：

| 模型 | 短句 TTFT ms | 1k TTFT ms | 1k 总耗时 s | 10k TTFT ms | 10k 总耗时 s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 19.6 | 27.4 | 0.190 | 29.9 | 1.20 | 0.00068 |
| V2 ProPlus | 20.4 | 28.2 | 0.217 | 31.4 | 1.50 | 0.00085 |
| V5turbo | 30.1 | 38.7 | 0.400 | 41.5 | 3.32 | 0.0019 |
| V5dev | 46.9 | 61.3 | 1.093 | 65.2 | 10.16 | 0.0058 |

</details>

<details>
<summary><b>RTX 4090</b></summary>

并发请求：

| 模型 | C1 | C8 | C32 | C128 | C128 P95 延迟 ms | 启动时间 s | 峰值显存 GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| V2 Pro | 94 | 398 | 637 | 677 | 1,241 | 17.0 | 9.1 |
| V2 ProPlus | 91 | 369 | 527 | 589 | 1,297 | 13.2 | 10.0 |
| V5turbo | 75 | 237 | 335 | 354 | 1,971 | 13.7 | 10.2 |
| V5dev | 53 | 107 | 128 | 131 | 5,593 | 16.0 | 11.4 |

流式输出：

| 模型 | 短句 TTFT ms | 1k TTFT ms | 1k 总耗时 s | 10k TTFT ms | 10k 总耗时 s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 30.8 | 49.0 | 0.312 | 54.8 | 2.01 | 0.0011 |
| V2 ProPlus | 32.5 | 50.5 | 0.362 | 57.0 | 2.39 | 0.0014 |
| V5turbo | 41.0 | 60.0 | 0.578 | 66.0 | 4.56 | 0.0026 |
| V5dev | 60.8 | 86.6 | 1.449 | 93.4 | 12.99 | 0.0074 |

V5dev 的流式输出在默认的 32 行下测得。

</details>

<details>
<summary><b>RTX 5060 Ti 16 GB</b></summary>

并发请求：

| 模型 | C1 | C8 | C32 | C128 | C128 P95 延迟 ms | 启动时间 s | 峰值显存 GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| V2 Pro | 64 | 223 | 296 | 304 | 2,561 | 17.1 | 9.2 |
| V2 ProPlus | 61 | 193 | 245 | 251 | 3,003 | 17.0 | 10.1 |
| V5turbo | 48 | 115 | 135 | 138 | 5,024 | 16.8 | 10.3 |
| V5dev | 29 | 44 | 46 | 47 | 15,538 | 16.7 | 11.4 |

流式输出：

| 模型 | 短句 TTFT ms | 1k TTFT ms | 1k 总耗时 s | 10k TTFT ms | 10k 总耗时 s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 46.0 | 78.0 | 0.597 | 84.0 | 4.39 | 0.0025 |
| V2 ProPlus | 48.6 | 80.3 | 0.720 | 87.2 | 5.57 | 0.0032 |
| V5turbo | 62.6 | 100.7 | 1.327 | 107.3 | 11.57 | 0.0066 |
| V5dev | 109.8 | 172.3 | 3.894 | 189.2 | 36.93 | 0.021 |

</details>

<details>
<summary><b>RTX 4060 Ti 16 GB</b></summary>

并发请求：

| 模型 | C1 | C8 | C32 | C128 | C128 P95 延迟 ms | 启动时间 s | 峰值显存 GiB |
|:---|---:|---:|---:|---:|---:|---:|---:|
| V2 Pro | 44 | 160 | 218 | 226 | 3,222 | 9.2 | 8.8 |
| V2 ProPlus | 42 | 141 | 188 | 188 | 4,039 | 9.2 | 9.9 |
| V5turbo | 36 | 90 | 107 | 109 | 6,344 | 9.4 | 10.0 |
| V5dev | 23 | 37 | 38 | 39 | 18,972 | 9.8 | 11.1 |

流式输出：

| 模型 | 短句 TTFT ms | 1k TTFT ms | 1k 总耗时 s | 10k TTFT ms | 10k 总耗时 s | 10k RTF |
|:---|---:|---:|---:|---:|---:|---:|
| V2 Pro | 66.5 | 110.5 | 0.830 | 114.3 | 5.95 | 0.0034 |
| V2 ProPlus | 69.1 | 115.1 | 0.977 | 119.7 | 7.40 | 0.0042 |
| V5turbo | 83.4 | 132.2 | 1.651 | 137.7 | 14.18 | 0.0081 |
| V5dev | 128.0 | 209.7 | 4.580 | 214.2 | 43.18 | 0.025 |

</details>

<details>
<summary><b>Apple Silicon（M4 MacBook Air）</b></summary>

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

</details>

### SeedTTS 中文流式测试（V2 Pro）

每格按 **吞吐（每秒生成的音频秒数）/ 首包 p50（毫秒）** 显示，两个数来自同一批流式请求。客户端与服务同机，使用 [SeedTTS 中文集](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval/tree/main/zh)。每台机器用一张卡，服务采用默认的 32 行。C1 至 C64 表示并发请求数。

| GPU | CPU | 参考缓存 | C1 | C8 | C16 | C32 | C64 |
|:---|:---|:---|---:|---:|---:|---:|---:|
| H200 | Xeon Platinum 8480C | 命中 | 151.9× / 37 | 649.3× / 69 | 929.2× / 97 | 1,178.2× / 154 | 1,304.3× / 267 |
| H200 | Xeon Platinum 8480C | 未命中 | 90.1× / 55.3 | 211.1× / 179.8 | 353.4× / 238.3 | 331.3× / 515.4 | 345.8× / 951.2 |
| RTX 4090 | Ryzen 9 9900X | 命中 | 100.1× / 57 | 436.3× / 104 | 589.9× / 155 | 712.6× / 256 | 736.0× / 495 |
| RTX 4090 | Ryzen 9 9900X | 未命中 | 84.7× / 64.8 | 281.6× / 150.0 | 354.4× / 237.4 | 390.9× / 427.5 | 398.8× / 830.0 |

- **命中**时，所有请求复用同一段 5.616 秒的 16 kHz 参考音频及转写，循环读取打乱后的 2,020 句文本。每档先预热 5 秒，只统计随后 25 秒内完成的请求。
- **未命中**时，每条请求使用不同的 24 kHz 参考音频和转写。独立启动两次服务，每轮先用 24 条预热，五档依次测 72、128、160、192、288 条。首包取两轮合并后的中位数，吞吐用两轮音频总时长除以总耗时，计入收尾。

H200 两行和 RTX 4090 未命中行使用 [HuBERT 六张图版本](https://github.com/XXXXRT666/Mini-GPT-SoVITS/tree/38cda5194dac1d26564ef0682e96c250892073a8)，RTX 4090 命中行使用[此前的版本](https://github.com/XXXXRT666/Mini-GPT-SoVITS/tree/f2c8d78e73ca08b7555a88ec9bf266a1e2f702e7)。两种负载的输入和计时窗口都不同，不能把两行的差值全部归因于缓存。

## 其他说明

- `--torch-compile` 使用 torch.compile 编译解码器末尾的 LayerNorm 和 top-p 采样器。提速很小，启动时间却会增加 4–6 秒，因此默认关闭。
- `--max-rows` 设置同时解码的句子数，默认 32。这些句子共用一块 KV 缓存，放不下的句子会排队。每个 token 占 48 KB，32 行共 2.3 GiB，行数更多时最多 6 GiB，显存不足时会自动减小。也可以用 `--kv-cache-tokens` 直接指定缓存能放多少个 token。
- 若 Triton 编译失败，可设置 `MINI_GPT_SOVITS_DISABLE_TRITON=1` 改用纯 PyTorch 实现，但速度会下降数倍。
- 在 RTX 30、40、50 系以及 A100、H100、H200 上，T2S 模型的大部分计算以及所有 SoVITS 模型使用 `mini_gpt_sovits/cuda_kernels` 中的 CUDA 核。这些核基于 [CUTLASS](https://github.com/NVIDIA/cutlass) 编写。安装时会下载编译好的核；如果下载失败，或者修改过 `.cu` 文件，服务会在用到时用 PyTorch 自带的编译器编译缺少的核，需先下载 44 MB 的头文件，编译在 8 个 CPU 核上约需 10–20 秒。如果想在安装时编译，请先装好 PyTorch 和 setuptools，再加上 `--no-build-isolation`。若编译或加载失败，可设置 `MINI_GPT_SOVITS_DISABLE_CUDA_KERNELS=1` 改用 Triton 实现，其他显卡默认使用该实现。`python packaging/compile_kernels.py` 可提前编译所有显卡的核。`python packaging/tune_kernels.py` 可在当前显卡上测量两种实现的耗时。
- 通过 `pip install -e .[test]` 安装测试依赖后运行 `pytest`，即可执行 CPU 单元测试；在 macOS 上仅执行启动器相关测试。
