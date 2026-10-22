# Qwen3-VL 4B Instruct Q8_0 on one V100 PCIe 32 GB with Ollama

## Status and provenance

- Date: 2026-10-22.
- Author: repository owner's machine, measured through an automated SSH session; no affiliation asserted.
- Evidence: **first-hand test** of an existing Ollama server and locally cached model.
- Result: **works for the tested text and image workloads**. Nine small correctness checks passed. An initial random-word continuation hit the repetition safeguard; that failed attempt is preserved separately.
- Engine: [Ollama](https://github.com/ollama/ollama) 0.40.3, using its llama.cpp runner.
- Model tag: `qwen3-vl:4b-instruct-q8_0`; local metadata identifies parent `dhiltgen/qwen3-vl:4b-instruct-q8_0-llamacpp`. This records the locally installed tag and manifest, rather than assuming any future pull of this name is identical.
- Tested: streamed text generation/chat, verified uncached prefill, prefix reuse, four-client queueing, text correctness/retrieval, and image OCR/shape/color/position checks.
- Untested: installation/build, full advertised model context, large images, video, tool use, numerical equivalence, and exclusive-GPU operation. Ollama and the unrelated resident service were left running.

## Hardware

| Field | Value |
| --- | --- |
| GPU model, count, VRAM | One Tesla V100-PCIE-32GB, physical GPU 2, 32,768 MiB. |
| PCIe / SXM generation and baseboard/adapter | PCIe 3.0 ×16; baseboard/adapter not inspected. |
| Topology and NVLink | GPU on NUMA node 1, no NVLink used. Single-GPU workload; no collective bandwidth test applicable. |
| Usable VRAM before model load | 7,234 MiB free: an unrelated resident process already occupied 25,534 MiB of device allocation. It was retained at the user's request. This is a **shared-GPU-residency benchmark**, not an empty-card test. |
| CPU, host RAM, NUMA placement | 2× Xeon E5-2620 v4, 16 physical cores / 32 threads; 135,048,200,192 bytes RAM (~125.77 GiB). GPU affinity CPUs 8–15,24–31; process memory binding not measured. |
| Storage | Lexar NM790 2 TB NVMe; model already cached locally. |
| Network / fabric | Single node; benchmark HTTP client on server loopback. SSH transfers script/results; LAN latency excluded. |
| Power limit and clocks | 250 W configured. Sampled clock/power maxima reported below. |
| Cooling / health | Cooling not inspected. Peak temperature and post-test ECC/clock-event snapshot below; no continuous throttle-history capture. |

GPU device memory and power include unrelated residency/activity. Per-process Ollama VRAM is recorded separately. Host RAM is host-wide and cannot be attributed solely to this model. See [environment](2026-10-22-qwen3-vl-4b-ollama-evidence/environment.txt) and [final health](2026-10-22-qwen3-vl-4b-ollama-evidence/final-health.txt).

## Software

| Field | Value |
| --- | --- |
| OS / architecture / kernel / glibc | Ubuntu 24.04.5 LTS, x86_64, Linux 6.8.0-147-generic, glibc 2.39. |
| NVIDIA driver / module | 580.178.04, proprietary NVIDIA UNIX module. Driver advertises CUDA capability 13.0. |
| CUDA compiler | Installed `nvcc` 12.8.93; no compilation performed. |
| Loaded runtime CUDA | Runner maps `libcudart.so.12.8.90`, `libcublas.so.12.8.5.5`, and `libggml-cuda.so` from Ollama's `cuda_v12` directory. |
| Torch / cuDNN / NCCL | Not used by this benchmark client or identified in the loaded inference backend. |
| Engine version / commit | Ollama 0.40.3; exact Ollama source commit unavailable. llama.cpp runner reports `0.5.0-dev`, build 1, commit `631109b34` (`build_info=b1-631109b34`). |
| Attention / quantization kernels | GGML CUDA backend; runner launched with `--flash-attn auto`. Actual selected attention kernel not independently profiled. |
| Build flags / architecture targets | Not collected; successful execution establishes this binary's tested V100 path only. |
| Container / dependency lock | No container digest or build lock collected. Binary/library hashes and loaded-library paths retained. |

Server environment: physical GPU 2 selected by UUID, `OLLAMA_HOST=0.0.0.0:11435`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_CONTEXT_LENGTH=4096`. The client uses `keep_alive=30m` to avoid reloads between measurements. No service restart or global cache flush was performed.

Observed runner: `llama-server`, `-c 4096`, `-np 1`, `-b 512`, `-ub 512`, `--chat-template chatml`, `--no-jinja`, `--image-min-tokens 1024`, `--flash-attn auto`, `--context-shift --keep 4`, model and vision-projector blobs. See [runner metadata](2026-10-22-qwen3-vl-4b-ollama-evidence/runner.json), [backend defaults/hashes](2026-10-22-qwen3-vl-4b-ollama-evidence/backend.txt), and [inventory](2026-10-22-qwen3-vl-4b-ollama-evidence/inventory.json). Local patches and exact build procedure were not established.

## Model and workload

| Field | Value |
| --- | --- |
| Model ID / exact manifest identity | `qwen3-vl:4b-instruct-q8_0`; API digest `c6aab124f79dbdaead6260f24da666be77d84d8f8462340b3d4732409ca65a0e`. The local manifest and its independently recorded hash are in inventory. |
| Parameters | Metadata reports 4,022,468,096 language-model parameters and 415,347,712 vision-projector/encoder parameters; not independently recounted. Dense architecture. |
| Quantized checkpoint provenance | Local parent `dhiltgen/qwen3-vl:4b-instruct-q8_0-llamacpp`; upstream Hugging Face source revision not recovered. |
| Weight format / sizes / checksums | GGUF Q8_0 language model: 4,281,012,768 bytes, SHA-256 `aa2d883c82c13a60745df2c8e656db58f698e20ef4cf64f6040b466654d4ca80`. Vision projector: 839,325,760 bytes, SHA-256 `70ac570fd36b65a64fbb99883c34d5196368c1cf8f63d8402802a34a0ed2b363`. Both files independently hashed after testing. |
| Compute dtype / KV dtype | Q8_0 describes stored language-model weights; per-operation compute precision not measured. K/V defaults are F16 according to the installed runner's help, with no cache-type override in its command; not confirmed by a kernel trace. |
| Attention backend | GGML CUDA, flash attention configured `auto`; resolved kernel not measured. |
| Context / actual workload | Model metadata advertises 262,144; **tested request context 4,096**. Exact text inputs 512/2,048/3,072 tokens; 128/256-token synthetic output caps. Natural-chat cap 512. Retrieval 2,677–2,678 input tokens; image workload counts below. |
| Batch / concurrency | One runner slot, token batch/microbatch 512. Ordinary requests sequential; two waves of four simultaneous clients measure queueing. |
| GPU split | One visible GPU, no tensor/pipeline split requested. |
| CPU/disk offload | `/api/ps` reports `size_vram == size == 5,312,023,100 bytes`, consistent with full model GPU placement. This API accounting differs from total process allocation. CPU preprocessing/runtime work not profiled. |
| Speculative decoding | None; runner reports `speculative.types=none`. |
| Prefix cache | Left enabled under runner defaults; no flush. Cached token counts reported per request. Separate zero-cache trials verified before reporting uncached prefill. |
| Sampling / seed | Temperature 0, seed 42, normal EOS; output caps via `num_predict`. Model is instruct-only and reports thinking disabled. Other sampling parameters retain model/runtime defaults in inventory. |
| Images | One deterministic 640×480 RGB PNG per request; three fixtures with a four-digit code, colored square/circle, and left/right arrangement. Runner minimum image token setting 1,024. No video/audio. |

## Reproduction

The [launch record](2026-10-22-qwen3-vl-4b-ollama-evidence/launch.sh) preserves observed server settings for a future deployment. Do not start a duplicate on the occupied port. Preserve the model/projector hashes and manifest; a mutable tag alone is insufficient. Installation was not repeated and the model was not downloaded during measurement.

Use the standard-library [benchmark client](2026-10-22-qwen3-vl-4b-ollama-evidence/benchmark.py) on the serving host. The default endpoint is `http://127.0.0.1:11435`; `BENCH_URL` can override it, but automatic runner discovery currently expects the local server's `OLLAMA_HOST` to end in `:11435`. It reads the runner's local tokenizer endpoint to construct exact token lengths. No third-party client libraries are required.

1. Load the selected model with `num_ctx=4096` and `keep_alive=30m`. The exact initial request and response are saved in [probe.json](2026-10-22-qwen3-vl-4b-ollama-evidence/probe.json); it requested `2 + 2` with a 16-token output cap and returned `4`.
2. Run sequentially while the Ollama endpoint is otherwise idle:

```bash
python3 benchmark.py > results.jsonl
python3 benchmark.py --uncached > uncached.jsonl
python3 summarize.py
```

The client checks the runner's slots before each phase. The successful main suite contains 45 requests: one warm-up, nine text-length trials, six cache-pair requests, eight queued requests, nine natural-chat trials, six text correctness/retrieval checks, and six image requests. The second phase adds nine verified zero-cache requests. Initial load and the 64-token warm-up are excluded from steady-state summaries. Prior server startup/build time is not measured; the first local model-load request is reported separately.

Synthetic prompts contain seeded vocabulary plus an instruction to write a varied essay about public libraries; they are exact-length generation workloads, not quality tests. The `cold_*` labels in the main raw file are historical labels: some reused 4–5 leading tokens and are **not** the zero-cache table below. Cache-pair initial requests reused 0–2 tokens. The final `uncached_*` phase changes the first word and asserts zero cached tokens. Natural chat has short shared-prefix reuse, disclosed in the table.

Timing definitions follow the [Ollama response fields](https://docs.ollama.com/api/generate): durations are nanoseconds. **Engine decode rate** is `eval_count / eval_duration × 1e9`; **uncached engine prefill rate** is `(prompt_eval_count − prompt_eval_cached_count) / prompt_eval_duration × 1e9`. Client **TTFT** is request start to first nonempty streamed text; **end-to-end** includes stream completion. Wave throughput includes prefill and queueing. Client decode estimates are also retained in summary.json, but are distinct from engine timing. TTFT includes overhead outside the engine's prefill timer.

Image TTFT includes the image request path; image encoding time is not separately isolated. Repeated-image descriptions reuse image-prefix tokens and are labeled accordingly. All displayed summaries use sample medians, usually three trials; no population p95 is inferred from this sample size. Generation-cap latencies do not establish complete-answer latency.

## Results

Natural chat, **three trials per task**, 512 generated tokens each:

| Task | Input tokens | Cached input tokens (range) | Median TTFT (s) | Median engine decode (tokens/s) | Median end-to-end (s) |
| --- | --- | --- | --- | --- | --- |
| B-tree explanation | 70 | 0–35 | 0.115 | 109.32 | 4.799 |
| Interval-merging code | 72 | 33–35 | 0.113 | 109.43 | 4.791 |
| Experiment planning | 79 | 33–35 | 0.112 | 109.52 | 4.788 |

**Verified zero-cache text prefill**, three trials per length, 256 generated tokens each:

| Input tokens | Median TTFT (s) | Median uncached engine prefill (tokens/s) | Median engine decode (tokens/s) | Median end-to-end (s) |
| --- | --- | --- | --- | --- |
| 512 | 0.198 | 5500.8 | 108.75 | 2.550 |
| 2,048 | 0.660 | 5322.7 | 104.81 | 3.103 |
| 3,072 | 1.070 | 5080.1 | 101.52 | 3.603 |

Three 2,048-input / 128-output cache pairs: median TTFT **0.690 → 0.063 s**, median end-to-end **1.912 → 1.287 s**. Initial prompts reused 0–2 tokens; warm prompts reused **2,047 tokens each**. One of three paired continuation strings matched exactly; two differed despite the same temperature and seed. These cache timings do not establish output equivalence.

Four-client queueing, two waves of four requests (512 input / 128 output tokens, one runner slot):

| Wave | Wall time (s) | Aggregate output tokens/s |
| --- | --- | --- |
| 1 | 5.659 | 90.47 |
| 2 | 5.458 | 93.81 |

Across eight queued requests: median TTFT **2.329 s**, median end-to-end **3.502 s**, maximum end-to-end **5.656 s**. This measures serialized queueing, not parallel generation.

Vision, three 640×480 images, one request per image/task:

| Task | API input tokens | Cached tokens (range) | Output tokens | Median TTFT (s) | Median end-to-end (s) | Median engine decode (tokens/s) |
| --- | --- | --- | --- | --- | --- | --- |
| First-use image OCR/shape JSON | 1079 | 3–4 | 45 | 0.726 | 1.141 | 108.68 |
| Repeated-image description | 1097 | 1041–1041 | 128 | 0.125 | 1.306 | 108.21 |

Each description immediately followed the JSON request for that same image. Its 1,041 cached tokens include the reused image prefix; its lower TTFT is not a cold image-processing result. First-use means each distinct image had not yet been submitted, while the model was already loaded. The first image request took 0.950 s to first text; the other two took 0.726 and 0.692 s.

| Metric | Value | Method / scope |
| --- | --- | --- |
| Peak Ollama runner VRAM | 6,404 MiB (6.25 GiB) | Per-process nvidia-smi samples, includes runner buffers/context. |
| Peak total GPU 2 memory | 31,938 MiB | Includes 25,534 MiB unrelated residency; not the model footprint. |
| Peak host RAM | 81,748,881,408 bytes (76.13 GiB) | Host-wide MemTotal − MemAvailable, not process-exclusive. |
| Peak GPU 2 temperature / clocks | 73°C; SM 1380 MHz, memory 877 MHz | Sampled maxima, not sustained clock guarantees. |
| GPU 2 power | Sampled peak 248.00 W | Whole-device driver reading; no wall-power or energy measurement. |
| Initial model load | 4.171 s API load duration; 4.266 s client end-to-end | Single local-file probe, includes its short answer; excluded from steady-state results. |
| Server startup / downloads | Not measured | Server existed and files were cached. |
| Video/audio | Not measured | Still-image and text tests only. |

## Correctness and quality

The nine checks passed: exact arithmetic (`17×23=391`), strict JSON parsing/content (`{"planet":"Saturn"}`), categorical reasoning (`No.`), exact retrieval at three positions in 170 filler records, and three image JSON checks. Each image check required all five fields to match: code, left shape/color, and right shape/color. All image responses were valid JSON without stripping Markdown fences.

Retrieval requests contained 2,678, 2,677, and 2,678 input tokens, with the hidden code at 10%, 50%, and 90% of the filler records. All returned the exact code.

The 640×480 fixtures and expected answers are reproducible from the client. One example:

![OCR and shape fixture](2026-10-22-qwen3-vl-4b-ollama-evidence/vision-0.png)

See [all check outputs](2026-10-22-qwen3-vl-4b-ollama-evidence/summary.json) and [raw outputs](2026-10-22-qwen3-vl-4b-ollama-evidence/results.jsonl). These simple synthetic checks do not substitute for a standard text/VLM evaluation, a numerical comparison against a reference, or useful-context validation at 262k tokens. No logit/tensor NaN checks, tolerance comparisons, tool-use scoring, video, or audio testing. Natural chat and image-description performance outputs reached their generation caps and were not scored as complete solutions.

## Failures and limitations

- Initial random-word continuation failed with exact error **`prediction aborted, token repeat limit reached`** on `cold_512_1`. One warm-up and one measured request had completed first. This was a repetition safeguard response, not a reported load/OOM failure. The failed attempt and client are preserved as [repetition-attempt.jsonl](2026-10-22-qwen3-vl-4b-ollama-evidence/repetition-attempt.jsonl) and [benchmark-initial.py](2026-10-22-qwen3-vl-4b-ollama-evidence/benchmark-initial.py). The revised suite requested varied prose, without changing server settings or disabling safeguards.
- The successful 54-request suite completed without request errors. Model and server stayed resident. Final health evidence shows no corrected/uncorrected volatile ECC errors or active clock-event flags on GPU 2 in that snapshot.
- GPU residency was shared. The test deliberately retained the unrelated allocation, so results are not an isolated-card capacity or power measurement. No inference about exclusive-GPU performance or scaling is supported.
- Only 4,096 context was configured. No attempt to measure full model context or large-image memory headroom, given existing residency. Single-slot queueing is not a continuous-batching capacity test.
- Two of three repeated-prefix continuation pairs differed in text at temperature 0 / seed 42. No logit-level comparison was performed to determine the cause.
- Cache state was not globally reset. Use the verified `uncached_*` results for uncached prefill; do not interpret warm image/text TTFT as first-use latency.
- Model-load timing is one observation from local cached files, not a cold-boot/storage benchmark. One-second telemetry can miss transients; host memory and device power are not model-exclusive.
- Exact Ollama source commit, build flags, upstream checkpoint revision, resolved attention kernel, and numerical equivalence remain unverified. Binary and model hashes identify the measured artifacts.

## Raw evidence

- [Benchmark client](2026-10-22-qwen3-vl-4b-ollama-evidence/benchmark.py), [summary/validation script](2026-10-22-qwen3-vl-4b-ollama-evidence/summarize.py), [launch record](2026-10-22-qwen3-vl-4b-ollama-evidence/launch.sh).
- [Main measurements](2026-10-22-qwen3-vl-4b-ollama-evidence/results.jsonl), [zero-cache measurements](2026-10-22-qwen3-vl-4b-ollama-evidence/uncached.jsonl), [computed summary](2026-10-22-qwen3-vl-4b-ollama-evidence/summary.json), [initial load probe](2026-10-22-qwen3-vl-4b-ollama-evidence/probe.json).
- [Inventory/manifest](2026-10-22-qwen3-vl-4b-ollama-evidence/inventory.json), [model checksums](2026-10-22-qwen3-vl-4b-ollama-evidence/model-checksums.json), [runner settings/libraries](2026-10-22-qwen3-vl-4b-ollama-evidence/runner.json), [backend defaults/hashes](2026-10-22-qwen3-vl-4b-ollama-evidence/backend.txt), [hardware environment](2026-10-22-qwen3-vl-4b-ollama-evidence/environment.txt), [final health](2026-10-22-qwen3-vl-4b-ollama-evidence/final-health.txt).
- Image fixtures: [4827](2026-10-22-qwen3-vl-4b-ollama-evidence/vision-0.png), [6193](2026-10-22-qwen3-vl-4b-ollama-evidence/vision-1.png), [7358](2026-10-22-qwen3-vl-4b-ollama-evidence/vision-2.png); embedded PNG bytes and expected fields also recorded in JSONL.
- [SHA-256 evidence manifest](2026-10-22-qwen3-vl-4b-ollama-evidence/SHA256SUMS). Credentials, private SSH address, and username omitted from published evidence. No model weights included.
