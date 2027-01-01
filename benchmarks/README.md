# Mini-GPT-SoVITS HTTP benchmarks

Run from the repository root on Linux with an idle NVIDIA GPU. The client starts and stops its own loopback server for each run. A model's results always come from one GPU. To run models in parallel, use different GPUs, ports, output directories and CPU cores. Do not add their throughput together.

## Prepare the client and data

Install the [server](../README.md#install), FFmpeg, uv and the Hugging Face CLI. Use a new working directory outside the checkout. Download the [SeedTTS Chinese evaluation set](https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval/tree/main/zh) and prepare a mono 16 kHz copy of the fixed reference.

```bash
work=$(mktemp -d)
echo "$work"
uv venv --python 3.12 "$work/client"
uv pip install --python "$work/client/bin/python" aiohttp==3.14.5
hf download zhaochenyang20/seed-tts-eval --repo-type dataset --local-dir "$work/data" \
  --include 'zh/meta.lst' --include 'zh/prompt-wavs/*.wav'
echo "86b14ae63229615dee73583887a7452a3e68ab3959b1eb5adae132bcddb89d28  $work/data/zh/meta.lst" | sha256sum -c -
ffmpeg -loglevel error -i "$work/data/zh/prompt-wavs/00118280-00000245.wav" \
  -ar 16000 -ac 1 -c:a pcm_s16le "$work/data/ref.wav"
```

## Run and report

The example assumes the server is installed in `.venv`. Use a physical index or UUID from `nvidia-smi`. Preload the weights before timing startup. Leave the CUDA, Triton and variable-length attention disable flags unset. The published runs used a preliminary WAV and PCM request per model to check the installation and populate the compilation caches.

```bash
gpu=0
client="$work/client/bin/python"
while read -r name revision; do
  model="XXXXRT/GPT-SoVITS-$name@$revision"
  .venv/bin/python -c 'import sys; from mini_gpt_sovits.checkpoint import resolve_checkpoint; resolve_checkpoint(sys.argv[1])' "$model"
  HF_HUB_OFFLINE=1 "$client" benchmarks/benchmark.py --server "$PWD/.venv/bin/mini-gpt-sovits" \
    --model "$model" --gpu "$gpu" --port 18293 --data "$work/data" --output "$work/$name" || break
done <<'MODELS'
v2Pro 43c058988365cd88044dce3e4bf90fd5a82403d0
v2ProPlus d399d07a7cbea997676ac11ac237038ddb569bd3
v5turbo 36725ed1711850295bcf3742417be27817d7e7be
v5dev 6616f84dc4f7f679ca8bf9ba49554bf1cd79ce03
MODELS

"$client" benchmarks/report.py "$work"/{v2Pro,v2ProPlus,v5turbo,v5dev} > "$work/tables.md"
"$client" benchmarks/report.py "$work"/{v2Pro,v2ProPlus,v5turbo,v5dev} --lang zh > "$work/tables_zh.md"
```

Run the commands in Bash. To check the client without a GPU, run `"$client" -m unittest discover -s benchmarks`. To measure just one workload, append e.g. `--cases stream`. Each case needs a fresh output subdirectory. A completed run has a `done.json` with its model, GPU, startup time and peak memory. It also has a server log, memory samples and one JSONL file per load level. The first line records wall time, the following lines record request times relative to the start of the level, sample IDs, PCM byte counts and sample rates. The client stops on HTTP errors or invalid audio. The report requires all cases for each selected model.

`decode.py` times the prefill and the decoding of the GPT model for one sentence. It runs the server's engine in its own process, so use the server's environment. All models share the GPT model, and any of them will do.

```bash
CUDA_VISIBLE_DEVICES="$gpu" .venv/bin/python benchmarks/decode.py --data "$work/data" \
  --model XXXXRT/GPT-SoVITS-v2Pro@43c058988365cd88044dce3e4bf90fd5a82403d0
```

## Reading the results

C is the number of concurrent HTTP requests. Each worker waits for the entire response before sending the next request. The client counts 16-bit mono PCM samples at the rate returned by the server (32 kHz for V2, 48 kHz for V5), excluding the WAV header. Throughput is audio seconds divided by wall seconds. TTFT is the time from submitting the request to receiving the first nonempty audio chunk.

- **Fixed reference** (`wav`, `stream`). Shuffle all 2,020 target sentences with seed 7 and cycle through them, starting from the same order at each concurrency. Reuse the 5.616 s clip and its transcript. At C1, C8, C16, C32, C64 and C128, count only requests completed in [5, 30) seconds. Divide by 25 seconds. For fixed-reference p50 and p95, take sorted observations at zero-based indices `floor(0.50 n)` and `floor(0.95 n)`. Streaming throughput and TTFT use the same requests.
- **New references** (`new`, `new128`). Exclude both rows for `00004565-00000105.wav` before shuffling with seed 7. Select 864 original clips between 3.01 and 9.99 seconds, excluding the endpoints, duplicate audio hashes, duplicate transcripts and the fixed transcript. Use the paired target and seed `73491 + index`. Each fresh server warms up on the first 24 pairs at C4. For C1 through C64, use disjoint batches of 72, 128, 160, 192 and 288 pairs. C128 uses a separate fresh server and the first 512 pairs after warmup. Each case runs twice. Pool the request times to take the median and divide total audio by total wall time including drain. No reference repeats within a server. Text, reference material and timing differ from the fixed-reference case.
- **Single-request streaming** (`long`). Use the fixed clip, seed 11 and `--max-rows 128` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Warm up with the short and 1k inputs. Measure the short sentence 8 times and the synthetic 1,000- and 10,000-character Chinese texts 3 and 2 times. Report median TTFT and completion time. The 10k RTF is the sum of completion times divided by the sum of audio durations.
- **GPT speed** (`decode.py`). Use the fixed clip, one 29-character sentence without splitting, seeds 5 to 34 and the default 32 rows, after 5 warmup sentences. Add `--max-rows 8 --vocoder-batch-size 4` on a 6 GB card, where the defaults do not fit. Prefill TPS is the prompt length over the time from handing the encoded prompt to the engine until the host has the first token. Decode TPS covers the complete decoding rounds after that, with sampling and scheduling. Report medians.
- **Resources**. Use the default 32-row WAV run. Startup is measured from process launch to the first successful `/health` poll. Peak GPU memory is the maximum device-wide `nvidia-smi` reading sampled every 100 ms from startup through shutdown.

## Published runs

We ran one model per GPU at a time, with the server and load generator on the same host. All measurements used the default inference kernels, 8 PyTorch threads, Python 3.15.3, PyTorch 2.16.0+cu132, Triton 3.9.0 and Transformers 5.27.1. The client used Python 3.12.3 and aiohttp 3.14.5. The client ran on two logical CPUs separate from the server. We assigned the server 14 logical CPUs on the Ryzen 7 5700X, 12 on the Core Ultra 5 235 and 10 on the other hosts.

| GPU | Host CPU | Power limit | Driver |
|:---|:---|---:|:---|
| H200 | Xeon Platinum 8480C | 700 W | 595.71.05 |
| RTX 5090 | Core Ultra 5 235 | 575 W | 580.178.04 |
| RTX 4090 | Ryzen 9 7900 | 450 W | 595.91.07 |
| RTX 5060 Ti 16 GB | Ryzen 9 7950X | 180 W | 595.112.13 |
| RTX 4060 Ti 16 GB | Ryzen 7 5700X | 165 W | 620.73.04 |

The H200 tests ran on [e049eab](https://github.com/XXXXRT666/Mini-GPT-SoVITS/tree/e049eaba7e64be0f4ad69b00030c8c9ded3ce5d3) with four GPUs on a shared host, one per model. Each server and client used the GPU's NUMA node. For the V2 fixed-reference runs, PyTorch reported that its JIT disk cache directory was unavailable. The startup times include that condition. We created the directories before the new-reference and long-text runs.

The RTX 5090 and 4090 tests ran on [0ea027b](https://github.com/XXXXRT666/Mini-GPT-SoVITS/tree/0ea027bd05121b2e50ade0eab9d9f28319427436), which runs the V5 projections in FP8 on these cards. The RTX 4090 used an earlier revision of that commit with the same kernels for this GPU. The RTX 5060 Ti and 4060 Ti tests ran on [a57b94b](https://github.com/XXXXRT666/Mini-GPT-SoVITS/tree/a57b94bacd408010850eb36527e73db95bbbbbc5), before FP8, so their V5 results do not include it. Each card ran all four models in sequence. CPU and driver differences can affect results, especially for new references. These tests measure performance only. They do not assess voice similarity or speech recognition accuracy.

The GPT speeds were measured separately on [141882a](https://github.com/XXXXRT666/Mini-GPT-SoVITS/tree/141882a), in at least two processes per card. The H200 host is the one above. The others are an RTX 5090 (600 W, Ryzen 9 7950X, driver 595.91.07), an RTX 4090 (450 W, Ryzen 7 9700X, driver 595.99.02), an RTX 5060 Ti 16 GB (180 W, Core i5-13600K, driver 580.196.07), an RTX 4060 Ti 16 GB (165 W, Core i5-11600K, driver 620.73.04), an RTX 3050 6 GB (60 W, Ryzen 5 4500, driver 615.71.09) and an RTX 2060 6 GB (130 W, Xeon E5-2673 v3, driver 615.71.09). The RTX 2060 supports neither the CUDA kernels nor Triton and runs the PyTorch path. Repeated runs agreed within 0.2% for decoding and 8% for prefill, except for the first process on the RTX 5090. It decoded 3,270 TPS instead of 7,430 for a reason we did not find, and the five after it did not repeat this, so the table leaves it out.
