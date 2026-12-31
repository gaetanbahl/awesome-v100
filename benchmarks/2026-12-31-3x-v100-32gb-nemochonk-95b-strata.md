# Mistral 5 Nano (NemoChonk 95B A7B) on 3× Tesla V100 PCIe 32 GB with Strata

**116.7 decode tokens/s** across ten sequential chat requests using Unsloth UD-Q4_K_XL and a Q8_0 MTP draft model. A fresh **74,061-token** prompt took **25.27 seconds** to process (2,931 tokens/s). The response returned all three requested keys in order.

This run used a [custom standalone Strata build](https://github.com/gaetanbahl/Strata/tree/654d4325c6786d938d416adf6836c7169cb0489f). The distinction matters for anyone trying this on three cards. Strata v0.2.47’s [packaging script](https://github.com/Niko1221/Strata/blob/v0.2.47/tools/packaging/nemochonk/build.py#L712) normally ships NCX under the same executable name. That [NCX version rejects more than two GPUs](https://github.com/Niko1221/Strata/blob/v0.2.47/engine/src/nemochonk/ncx/ncx_main.cu#L8221-L8230).

## Status and provenance

- **First-hand test, December 31, 2026.** Automated with Codex on the repository owner’s hardware. The repository owner also hosts the tested Strata fork.
- **Working scope.** All 24 requests completed on the already-loaded server. The suite took 49.0 seconds including warm-up, retrieval and short checks. The model was still listed afterwards.
- **Context.** The server advertised 1,048,576 tokens. The largest fresh input was 74,061 tokens. Capacity, performance and quality at 1M remain unverified.
- **Scope of the numbers.** One text client over loopback. No concurrent load test, tools, vision, reasoning trace or cross-engine comparison.

## Hardware

| GPU | PCIe 3.0 link | NUMA node | Model blocks | Peak sampled VRAM | Peak sampled board power | Peak temperature |
| --- | --- | --- | --- | ---: | ---: | ---: |
| V100 PCIe 32 GB, GPU 0 | ×16 | 0 | 0–13 | 22,942 MiB | 218.69 W | 67 °C |
| V100 PCIe 32 GB, GPU 1 | ×8 | 0 | 14–27 | 26,130 MiB | 213.32 W | 69 °C |
| V100 PCIe 32 GB, GPU 2 | ×16 | 1 | 28–39 | 23,556 MiB | 245.72 W | 73 °C |

- **Host.** Two Xeon E5-2620 v4 CPUs, 16 physical cores, 32 threads, 125.8 GiB visible RAM and a Lexar NM790 2 TB NVMe SSD. CPU memory binding and cooling hardware were not inspected.
- **Interconnect.** GPU 0 and 1 share a PCIe host bridge. GPU 2 is across the CPU sockets. No NVLink. The engine reported `P2P=0`. Peer bandwidth and scaling versus one or two cards were not measured.
- **Telemetry.** 88 samples per GPU from `nvidia-smi` over the full suite, roughly 0.56 seconds apart. Each board had a 250 W limit. SM clocks ranged from 1,230 to 1,380 MHz and memory ran at 877 MHz. No uncorrected volatile ECC errors appeared. The pre-run snapshot showed no active clock event. Short peaks or throttling between samples could be missed. The board power peaks occurred independently. Wall power and energy were not measured.
- **Memory.** Sampled device usage stayed constant. The model was already resident, so free VRAM before launch and startup peaks are unknown. Peak host memory was not recorded.

## Software

| Component | Tested configuration |
| --- | --- |
| OS | Ubuntu 24.04.5 LTS, Linux 6.8.0-163-generic x86_64, glibc 2.39 |
| Driver | NVIDIA UNIX x86_64 kernel module 580.196.11 |
| CUDA | nvcc 12.8.93, libcudart 12.8.90, cuBLAS 12.8.5.5, Release build for sm_70 |
| Runtime | Native CUDA engine and Strata’s Python 3.12.3 server on the host. No PyTorch or container required for inference. |
| Source | [Strata v0.2.47](https://github.com/Niko1221/Strata/tree/03bfd7fa6b43cb5cde8f060b01ffb526eda0d7b3) plus [three-GPU prefill](https://github.com/gaetanbahl/Strata/commit/ecc36f4fef78fa93c1dede07ae9c2e70855b9e25) and [decode changes](https://github.com/gaetanbahl/Strata/commit/654d4325c6786d938d416adf6836c7169cb0489f) |

The server checkout was at v0.2.47. The engine was built separately. All five modified file hashes matched the fork’s second commit. The [hardware and engine snapshot](2026-12-31-nemochonk-95b-strata-evidence/hardware.txt) includes the executable SHA-256, build settings and loaded engine flags.

## Model and workload

| Field | Value |
| --- | --- |
| Model | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18), nominally 95B total and 7B active |
| Checkpoint | [Unsloth GGUF revision 230bd636](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429), UD-Q4_K_XL, two shards totaling 53,382,844,864 bytes. The Q8_0 MTP file adds 3,530,492,736 bytes. |
| Compute and cache | Mixed quantized trunk and MXFP4 routed experts. Grouped Volta prefill uses FP16 Tensor Core inputs and FP32 accumulation. Strata GDP and sparse DSA kernels, BF16 KV cache. |
| Placement | Layer split across GPUs 0, 1 and 2. All 14,848 expert slots resident, 0 GiB of CPU experts. Prompt chunks overlap across stages. MTP vocabulary projection splits Q8 rows across all cards. |
| Batching and drafting | One request at a time. Engine chunk 4,096, pipeline target up to 1,536 tokens per stage, adaptive MTP depth 2. |
| API | Non-streaming chat completions, reasoning effort `none`. Seed 135 for the timing requests. Other sampling controls use server defaults. Prefix reuse was allowed and measured per request. |

## Reproduction

Build the **standalone** target on a CUDA 12.8 host with Git, CMake, Ninja, Python 3.12 with venv support, and the Hugging Face CLI. Set `EVIDENCE` to the absolute path of the [evidence directory](2026-12-31-nemochonk-95b-strata-evidence/) from this repository. Use a fresh checkout and an empty model directory. The commands below assume Bash.

```bash
export PATH=/usr/local/cuda-12.8/bin:$PATH
git clone https://github.com/gaetanbahl/Strata.git
cd Strata
git checkout --detach 654d4325c6786d938d416adf6836c7169cb0489f
cmake -S engine/src/nemochonk -B release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build release --target strata-nemochonk nc_unit_test -j12
release/nc_unit_test
python3.12 -m venv terminal/.venv
source terminal/.venv/bin/activate
python -m pip install -r terminal/requirements.txt
```

Obtain the three GGUF files and Mistral’s Tekken vocabulary with any required model access. The published file hashes at these revisions match the measured inputs. Strata’s bundled template and tokenizer conversion reproduced the five server tokenizer files byte for byte.

```bash
export MODEL_DIR="$PWD/nemo95"
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  --revision 230bd63684ec5070de38c6feecec8ce2767de429 \
  --include 'UD-Q4_K_XL/*.gguf' 'mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf' \
  --local-dir "$MODEL_DIR"
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview tekken.json \
  --revision 001e8a39c5a0559a4da5683056bcc5547f0a2a18 \
  --local-dir "$MODEL_DIR/tokenizer"
PYTHONPATH=terminal/tools python - <<'PY'
import os
from pathlib import Path
from nemochonk_tokenizer import convert_tekken
root = Path(os.environ["MODEL_DIR"])
convert_tekken(root / "tokenizer/tekken.json", root / "tokenizer-serve")
PY
(cd "$MODEL_DIR" && sha256sum -c "$EVIDENCE/model.sha256")
```

Set the same private `STRATA_API_KEY` in both shells. From the Strata root in the activated environment run

```bash
python "$EVIDENCE/serve.py" "$MODEL_DIR"
```

The [reproduction launcher](2026-12-31-nemochonk-95b-strata-evidence/serve.py) writes a temporary config and uses loopback on port 8080. Its model arguments and environment were checked against the running server. The measured service also accepted LAN connections. It was left running throughout the suite. The launcher uses `STRATA_NC_GDP_WY_MIN_T=256`, `NC_V100_PIPE=1536`, `NC_V100_HEAD=1` and `NC_V100_ROUTE=1`. Verify that the engine log reports the pipeline, GPU routing, three-way Q8 projection and full expert residency.

Once the model is ready, run in the second shell on the GPU host with the same `EVIDENCE` path

```bash
python3 -u "$EVIDENCE/benchmark.py" > run.jsonl
python3 "$EVIDENCE/summarize.py" run.jsonl
```

Download, compilation, loading and warm-up are excluded from the rates. The last startup log recorded 27.62 seconds of engine loading. This is one observation, without a controlled disk cache or separate graph capture timing. The full installation recipe was assembled from the working build and was not retested end to end on a clean machine.

## Results

### Single-client chat

After one excluded warm-up, the client ran the five tasks below twice in the same order. All ten requests had zero cached tokens and reached the output cap. Each pooled rate divides the total tokens for that stage by the sum of its server-reported times. The two decode runs are shown separately to expose run-to-run variation. Wall time includes prompt processing, generation and HTTP overhead.

| Task | Input → output per request | Temp. | Decode runs (tok/s) | Pooled decode (tok/s) | Drafts accepted | Median wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bread instructions | 23 → 128 | 0 | 104.4 / 112.6 | 108.3 | 42.7% | 1.357 |
| Weather report | 804 → 128 | 0 | 118.3 / 121.9 | 120.1 | 50.0% | 1.617 |
| Python LRU cache | 33 → 192 | 0 | 143.4 / 152.9 | 148.0 | 71.9% | 1.483 |
| Railway engineering | 37 → 192 | 1 | 100.1 / 100.8 | 100.4 | 42.9% | 2.131 |
| C++ CSV parser | 34 → 192 | 1 | 114.6 / 115.0 | 114.8 | 58.1% | 1.879 |

**1,664 tokens in 14.259 seconds of decode** gives 116.7 tokens/s. MTP accepted 808 of 1,511 drafts (53.5%). Python had both the highest acceptance and the highest rate. The six greedy requests averaged 126.4 tokens/s and the four sampled requests averaged 107.1. The prompts also differ, so this comparison cannot isolate the effect of temperature.

The ten requests took 16.933 seconds end to end, with median latency of 1.617 seconds. Streaming time to first token, p95 and concurrent serving throughput were not measured.

### Prompt processing and prefix reuse

| Task | Fresh tokens | Cached tokens | Prefill tok/s | Wall time (s) | Runs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bread instructions | 23 | 0 | 175.0 | 1.357 | 2 |
| Weather report | 804 | 0 | 1,591.6 | 1.617 | 2 |
| Single-key archive | 13,174 | 0 | 3,595.6 | 3.808 | 1 |
| Three-key records | 74,061 | 0 | 2,931.1 | 25.696 | 1 |
| Immediate follow-up | 40 | 74,059 | 188.2 | 0.487 | 1 |

Wall time is the median for the repeated tasks. The two longer prompts contain generated records. They test retrieval at fixed positions. The follow-up reuses the conversation, so only 40 new tokens count towards its prefill rate. The three short answers (6, 21 and 7 tokens) are excluded from decode throughput.

### Earlier same-day comparison

A separate [LAN timing log](2026-12-31-nemochonk-95b-strata-evidence/prior-lan.csv) covers the same five prompts twice on each build. Exclude `idx=-1` warm-ups. Indices 0–4 follow the chat table order. Both builds already included the prefill work.

| Build | Decode tok/s | 804-token prefill tok/s |
| --- | ---: | ---: |
| Pipeline only, `ecc36f4fe` | 99.5 | 1,552.3 |
| Pipeline, GPU dispatch and split projection, `654d4325c` | 117.9 | 1,593.8 |

The observed decode increase was 18.4%. This was a sequential two-build comparison, without alternating builds or a stock NCX baseline. It cannot isolate either decode change or establish a prefill improvement. The headline uses the fresh loopback run only.

## Correctness and quality

- **Retrieval, 3/3.** The archive answer was `PEAR-2468`. In the longer prompt, records 102, 2,450 and 4,700 of 5,000 held the keys. The reply returned `RUBY-1352`, `JASPER-8972` and `BIRCH-3294` in order on separate lines. The immediate follow-up returned `JASPER-8972`.
- **Short checks, 9/10.** Greedy answers were compared with exact expected strings after trimming whitespace. The model answered `4` for the number of distinct values in `[1,4,5,5,6,4,8]`. The correct count is `5`. All questions, expected strings and returned answers are in the evidence.
- **Engine checks.** The standalone GPU unit suite passed, including 72 grouped-routing cases. This does not establish full numerical parity or general model quality. The capped programs were timing workloads and were not executed.

## Failures and limitations

The fresh run had no HTTP failure, crash or observed out-of-memory event. The counting error above was a wrong answer. The small sample, synthetic retrieval prompts and speculative acceptance make the rates workload-specific. This configuration depends on three 32 GB cards and resident experts. It gives no result for 16 GB cards, CPU offload, full-window attention cost at 1M or a stock release binary.

## Raw evidence

- [Hardware, topology, loaded engine settings and source hashes](2026-12-31-nemochonk-95b-strata-evidence/hardware.txt)
- [SHA-256 checksums for weights and tokenizer files](2026-12-31-nemochonk-95b-strata-evidence/model.sha256)
- [Loopback launcher](2026-12-31-nemochonk-95b-strata-evidence/serve.py) and [benchmark prompts, scoring and telemetry collector](2026-12-31-nemochonk-95b-strata-evidence/benchmark.py)
- [Fresh request timings, correctness answers and GPU samples](2026-12-31-nemochonk-95b-strata-evidence/results.jsonl) and [summary script](2026-12-31-nemochonk-95b-strata-evidence/summarize.py)
- [Previous LAN timings with generated prose and code removed](2026-12-31-nemochonk-95b-strata-evidence/prior-lan.csv)
