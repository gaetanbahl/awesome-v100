# Qwen3.8-27B MTP Q8_0 on 3× V100 PCIe 32 GB with llama.cpp

## Status and provenance

- Date: 2026-10-23 (Europe/Zurich).
- Author: repository owner's machine, measured through an automated SSH session; no affiliation asserted.
- Evidence: **first-hand test** of an already-running, locally built llama.cpp server and local GGUF files.
- Result: **Works for the tested paths:** 57/57 requests completed (including warm-up), 10/10 synthetic checks passed, and the original server remained healthy. Natural-chat task medians were 38.6–47.5 decode tokens/s; capped reasoning output is included.
- Source: [ggml-org/llama.cpp at 609290be6b15db02f9d73443435403cbff6e7802](https://github.com/ggml-org/llama.cpp/tree/609290be6b15db02f9d73443435403cbff6e7802), clean checkout at inventory time; server fingerprint `b11525-609290be6`.
- Scope: streamed text/chat, fresh-prompt prefill, a 64k-token spot check, immediate prefix reuse, three-/six-client waves, simple text/retrieval checks, and still-image OCR/shape/color/position checks.
- Untested: full 262,144-token per-slot quality/capacity, video, tools, numerical equivalence, alternate configurations, and startup/build performance. The running server was not restarted, reconfigured, or cache-flushed by the benchmark.

## Hardware

| Field | Value |
| --- | --- |
| GPUs and VRAM | 3× Tesla V100-PCIE-32GB, 32,768 MiB per card; all three used by the server. |
| PCIe / SXM generation and baseboard/adapter | PCIe 3.0; GPU 0 ×16, GPU 1 ×8, GPU 2 ×16. Baseboard/adapter not inspected. |
| Topology / NVLink | GPUs 0↔1 share a host bridge (PHB) on NUMA node 0; GPU 2 is on NUMA node 1, SYS to the others. No NVLink. |
| Usable VRAM before launch | Not measured: server was already loaded. Before the suite, device allocations were 24,334 / 24,598 / 30,962 MiB on GPUs 0/1/2. |
| CPU / RAM / NUMA | 2× Xeon E5-2620 v4, 16 physical cores / 32 threads; 135,048,200,192 bytes RAM (~125.77 GiB). GPU 0/1 affinity CPUs 0–7,16–23; GPU 2 affinity 8–15,24–31. Actual process memory binding not measured. |
| Storage | Lexar NM790 2 TB NVMe; model files already local. |
| Network / fabric | One node; HTTP benchmark client on server loopback, SSH only transports scripts/results. LAN latency excluded. |
| Power limit / clocks | 250 W/card configured; sampled clocks/power reported below. |
| Cooling / health | Cooling not inspected. Temperature and final ECC/clock-event snapshot below; no continuous throttle-history capture. |

[Environment/topology evidence](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/environment.txt) accompanies the report. Peer/collective bandwidth was not measured to avoid introducing another GPU workload alongside the loaded server. No quantitative communication-efficiency or GPU-scaling claim is made.

## Software

| Field | Value |
| --- | --- |
| OS / architecture / kernel / glibc | Ubuntu 24.04.5 LTS, x86_64, Linux 6.8.0-147-generic, glibc 2.39. |
| NVIDIA driver / module | 580.178.04, proprietary NVIDIA UNIX module; driver advertises CUDA capability 13.0. |
| CUDA compiler | `/usr/local/cuda-12.8/bin/nvcc`, 12.8.93. No compilation performed during measurement. |
| Loaded runtime CUDA | `libcudart.so.12.8.90`, `libcublas.so.12.8.5.5`, `libcublasLt.so.12.8.5.5`, GGML CUDA backend. |
| Torch / cuDNN / NCCL | Torch/cuDNN not used by the identified inference backend. Build has `GGML_CUDA_NCCL=ON`; no NCCL shared library was present in the captured process maps, and no collective microbenchmark was run. |
| Engine repository / commit | llama.cpp `609290be6b15db02f9d73443435403cbff6e7802`, build fingerprint `b11525-609290be6`; clean source checkout. |
| Attention / quantization kernels | GGML CUDA, flash attention explicitly `on`; Q8_0 kernels from the recorded source/build. Per-kernel execution not profiled. |
| Build flags / GPU targets | Release, CUDA ON, architecture `70`; CUDA graphs ON, CUDA flash attention ON; supported FA quant pairs include `q8_0-q8_0`; force-MMQ and force-cuBLAS OFF; peer-copy/VMM disabling flags OFF. |
| Container / dependency lock | Local build, no container digest or full dependency lock. CMake cache, loaded libraries, and binary hashes retained. |

The [inventory](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/inventory.json) includes the full CMake cache, exact argv, performance environment, source status, and hashes of the server, server implementation library, and CUDA backend. `CUDA_VISIBLE_DEVICES=0,1,2` selects the serving cards. CPU generation and batch thread counts are both 8. No local tracked/untracked source changes were reported by `git status --short`.

## Model and workload

| Field | Value |
| --- | --- |
| Model / checkpoint identity | Local `Qwen3.8-27B-MTP-Q8_0.gguf`, served alias `qwen3.8-27b-mtp-q8`. GGUF name `Qwen3.8 27B 0814`, version `0814`, architecture `qwen35`. Upstream publisher/repository revision not recovered. |
| Parameters | Nominal dense 27B. Stored language/MTP tensor elements: 27,320,697,856 across 866 tensors; projector/vision elements: 460,730,096 across 334 tensors. These are file tensor-element totals, not an independent architectural parameter audit. |
| Quantization / files | Language/MTP: 506 Q8_0 and 360 F32 tensors, 29,047,084,384 bytes. Projector: 110 BF16 and 224 F32 tensors, 931,146,016 bytes. File hashes below. |
| Compute / KV-cache dtype | Q8_0 weight storage; actual per-operation compute precision not profiled. Main and draft K/V caches explicitly Q8_0. BF16 projector storage does not establish native BF16 execution on V100. |
| Attention backend | GGML CUDA, `-fa on`. |
| Context / actual workload | `-c 786432 -np 3`: server reports **262,144 tokens per slot**, three slots. Repeated text inputs 512/8,192/32,768; one 65,536-token prefill spot check; retrieval through ~67k input tokens. |
| Batch / concurrency | `-b 8192 -ub 1024`; sequential requests pinned to slot 0. Two waves each of 3 and 6 clients use automatic slot selection. |
| GPU split | `-ngl 99 -sm layer -ts 1,1,1`, layer split across three GPUs; split weights do not imply equal total device memory. Vision projector offloaded to CUDA0. |
| CPU/disk offload | `-cram 65536`: up to 65,536 MiB (64 GiB) RAM prompt-cache budget, not a model-weight offload claim. `--fit off`. Actual prompt-cache occupancy not separately measured. |
| Speculative decoding | `--spec-type draft-mtp --spec-draft-n-max 3`; GGUF records one `nextn_predict` layer. Nonzero per-request draft/accepted counts establish active MTP on measured requests. |
| Prefix cache | `cache_prompt=true`, no flush. Distinct first words for fresh text trials; actual `cache_n` recorded. Repeated prefixes stay on slot 0. |
| Sampling / reasoning | Temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0, repeat penalty 1.0, seed 42. Chat preserves server reasoning ON and `reasoning_effort=medium`. Normal EOS; generation caps stated below. |
| Images / video / audio | One 640×480 RGB PNG per image request, three deterministic fixtures. `--image-max-tokens 4096`; no video/audio tests. |

SHA-256 of the exact local files (computed after performance measurement):

- `Qwen3.8-27B-MTP-Q8_0.gguf`: `2bb22714289826d7b9e0ba376c3ce47d08bce39abe598745857c44d88c09bdbf`.
- `mmproj-Qwen3.8-27B.gguf`: `ac3714bfdddeca31351f2752bf1a63f266f4df87c0b68c895e44945ca704448e`.

`/props` default-generation metadata lists `speculative.types=none`, while `/slots` marks all three slots speculative, the argv requests MTP, and completion timings report draft activity. The report therefore uses measured draft counters rather than interpreting that one default field as the effective runtime setting.

## Reproduction

The complete observed command is in [launch.sh](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/launch.sh). Use it as a record for a future deployment; do not start a duplicate on the occupied port. The source checkout and Release CUDA build were inspected, not rebuilt. A minimal build matching the principal recorded choices is:

```bash
git checkout 609290be6b15db02f9d73443435403cbff6e7802
cmake -S . -B build-v100 -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build-v100 --config Release --target llama-server -j8
```

These are reconstructed build instructions, not commands executed during this measurement. Consult the captured CMake cache for the complete settings and preserve the GGUF hashes; model download/source conversion steps are unavailable.

On the serving host, use the standard-library scripts from the [evidence directory](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/):

```bash
python3 benchmark.py > results.jsonl
python3 summarize.py
```

The default endpoint is `http://127.0.0.1:8080`; override with `BENCH_URL`. Set `BENCH_RUN_ID` to the raw run identifier to reproduce generated prefixes. The client verifies idle slots before starting. Tokenization uses the server's `/tokenize` endpoint; native `/completion` accepts exact token-ID arrays. Payload hashes, request labels, run ID, streamed outputs/reasoning, timing fields, and ~1-second telemetry are saved. Image bytes are embedded in the JSONL and extracted by the summary script. The inventory collector additionally requires NumPy and the checkout's `gguf-py`; it is not needed to run the benchmark.

One 512-input/64-output warm-up is excluded from steady-state summaries. Startup/download/model-load time is excluded because the model was already serving. Shape-specific work triggered by later requests remains inside their latency. Raw completion prompts contain seeded vocabulary and a varied public-library essay instruction; they bypass chat templating and are performance workloads, not quality evidence. Chat tests use the server template and include reasoning tokens.

Definitions follow the [server API documentation at the measured commit](https://github.com/ggml-org/llama.cpp/blob/609290be6b15db02f9d73443435403cbff6e7802/tools/server/README.md):

- TTFT: client start to first nonempty content **or reasoning** chunk. Final-answer first-token latency is separately retained where available.
- Engine prefill/decode: the server's `prompt_per_second` and `predicted_per_second`, not aggregate serving throughput. Actual input is `cache_n + prompt_n`; cached and newly processed tokens are separated.
- Client decode estimate: `(predicted_n − 1) / (last_content_time − first_content_time)`. MTP can emit multiple tokens per chunk; token-level ITL/TPOT is not established by this estimate.
- End-to-end: client start through stream completion. Wave throughput is total generated tokens / complete wave wall time, including prefill and queueing.
- Draft acceptance: accepted draft tokens / proposed draft tokens, summed within the stated workload. This is not a speedup versus an unmeasured no-MTP baseline.
- Results use medians/ranges and sample counts. No population p95 is inferred from small samples. Capped generation latency is not complete-answer latency.

## Results

**Fresh text prefill and decode.** Each repeated row has three requests and 256 generated tokens. All four input lengths had zero cached tokens. Values are medians (min–max); the 65,536-token row is one observation with 128 generated tokens. Every request reached its output cap.

| Input tokens | n | TTFT, s | Prefill, tokens/s | Decode, tokens/s | End-to-end, s | MTP acceptance |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 3 | 1.13 (1.13–1.14) | 582.56 (580.68–583.00) | 45.97 (34.32–46.29) | 6.68 (6.64–8.56) | 55.4% |
| 8,192 | 3 | 7.78 (7.73–7.95) | 1,123.35 (1,095.35–1,136.96) | 30.26 (29.99–44.92) | 16.21 (13.41–16.45) | 42.6% |
| 32,768 | 3 | 31.38 (31.10–31.60) | 1,082.40 (1,076.77–1,090.10) | 30.56 (24.77–34.99) | 39.46 (38.89–41.68) | 43.0% |
| 65,536 | 1 | 73.86 | 903.14 | 23.13 | 79.37 | 37.9% |

**Immediate prefix reuse.** Three paired 16,384-input/128-output requests pinned to slot 0. Initial requests reused zero tokens; repeats reused 16,380 and evaluated four. All three pairs produced identical output text in this run.

| State | Median TTFT, s (range) | Median end-to-end, s | Median decode, tokens/s |
| --- | --- | --- | --- |
| initial | 15.04 (15.02–16.63) | 19.40 | 29.20 |
| repeat | 0.28 (0.26–0.28) | 4.58 | 29.56 |

**Concurrent serving.** Two waves per client count; each request used 512 uncached input tokens and generated 128 tokens. All three slots were used. Six clients exceed the three slots and include queueing. Aggregate throughput is measured across each whole wave.

| Clients | Requests | Wave output throughput, tokens/s | TTFT, s: median (range) | End-to-end, s: median (range) |
| --- | --- | --- | --- | --- |
| 3 | 6 | 39.46, 36.77 | 2.96 (2.88–3.05) | 9.83 (9.15–10.44) |
| 6 | 12 | 36.78, 36.78 | 6.45 (2.86–14.41) | 16.34 (8.74–20.87) |

**Natural chat.** Three prompts per task, 512 generated tokens each, including reasoning; all finished with `length`. Inputs had zero reused tokens. TTFT includes reasoning and does not mean an answer was ready.

| Task | Input tokens | TTFT, s: median (range) | Decode, tokens/s: median (range) | End-to-end, s: median (range) | MTP acceptance |
| --- | --- | --- | --- | --- | --- |
| explanation | 74 | 0.88 (0.83–1.41) | 38.96 (38.52–39.63) | 14.00 (13.73–14.68) | 49.6% |
| coding | 76 | 0.89 (0.88–0.89) | 47.48 (44.34–47.72) | 11.65 (11.60–12.41) | 66.6% |
| planning | 83 | 0.90 (0.89–0.90) | 38.63 (38.54–41.85) | 14.13 (13.11–14.15) | 51.4% |

Only 3/9 natural-chat requests emitted final-answer content before the cap. For those requests, first-answer latency ranged 6.36–12.72 seconds; the remainder emitted reasoning only. These are bounded-generation performance measurements, not completed-task latency.

**Still-image requests.** Three 640×480 fixtures each received a JSON extraction request (2,048-token cap) followed by a description (256-token cap). The extraction includes first use of that image; the following description runs after an image-bearing request. All six requests reported zero cached tokens; image-encoder caching was not separately instrumented. Reported input counts are server timing counts, including its multimodal accounting.

| Workload | n | Input tokens, range | Cached tokens, range | Output tokens, range | TTFT, s: median (range) | End-to-end, s: median (range) | Decode, tokens/s: median (range) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| quality | 3 | 345–345 | 0–0 | 130–200 | 1.34 (1.32–3.93) | 4.81 (4.09–8.06) | 48.24 (46.68–52.12) |
| description | 3 | 364–364 | 0–0 | 256–256 | 1.35 (1.35–1.37) | 6.82 (6.65–6.82) | 46.64 (46.58–48.32) |

**Sampled resource peaks across the entire suite.** Each column is an independent maximum, not necessarily simultaneous. Sampling was approximately once per second.

| GPU | VRAM, MiB | Temperature, °C | Device power, W | SM clock maximum, MHz | Memory clock maximum, MHz |
| --- | --- | --- | --- | --- | --- |
| 0 | 24668 | 66 | 246.24 | 1365 | 877 |
| 1 | 24830 | 61 | 238.76 | 1372 | 877 |
| 2 | 31408 | 63 | 270.88 | 1380 | 877 |

Peak host used memory (`MemTotal − MemAvailable`, whole host) was 43.28 GiB. Startup/model-load time, wall power, and energy were not measured. Device power samples can transiently exceed the configured 250 W limit.

## Correctness and quality

The suite passed 10/10 small deterministic content checks. These are synthetic smoke tests, not a standardized accuracy benchmark.

| Check | Expected | Result | Strict JSON where applicable |
| --- | --- | --- | --- |
| arithmetic | 391 | Pass | — |
| json | {'planet': 'Saturn'} | Pass | True |
| reasoning | no | Pass | — |
| retrieval_0 | CEDAR-7319 | Pass | — |
| retrieval_1 | MAPLE-4826 | Pass | — |
| retrieval_2 | BIRCH-9053 | Pass | — |
| retrieval_3 | OAK-2684 | Pass | — |
| vision_0 | {'code': '4827', 'left_shape': 'square', 'left_color': 'red', 'right_shape': 'circle', 'right_color': 'blue'} | Pass | True |
| vision_1 | {'code': '6193', 'left_shape': 'square', 'left_color': 'blue', 'right_shape': 'circle', 'right_color': 'red'} | Pass | True |
| vision_2 | {'code': '7358', 'left_shape': 'square', 'left_color': 'red', 'right_shape': 'circle', 'right_color': 'blue'} | Pass | True |

Retrieval planted one code among repetitive numbered records at 10%, 50%, and 90% positions in three 1,900-record prompts and at 50% in one 3,800-record prompt. Each request used the reasoning-enabled chat template and a 2,048-token output cap.

| Trial | Actual input tokens | Cached tokens | Generated tokens | TTFT, s | End-to-end, s |
| --- | --- | --- | --- | --- | --- |
| retrieval_0 | 33163 | 0 | 81 | 31.46 | 33.29 |
| retrieval_1 | 33163 | 0 | 104 | 32.73 | 35.34 |
| retrieval_2 | 33164 | 0 | 85 | 32.53 | 34.37 |
| retrieval_3 | 67363 | 0 | 83 | 78.46 | 80.63 |

The three image checks jointly require exact digit transcription and correct left/right shape and color assignments, including one color swap. All five fields must match to pass an image. Raw final answers and reasoning are retained; no numerical tensor/NaN audit was performed.

No reference-engine, full-precision checkpoint, tensor/logit tolerance, or standardized text/VLM evaluation was run. Small synthetic checks do not establish quality at the configured 262k-per-slot limit. No scored code execution, tools, video, or audio. Natural-chat and image-description performance outputs are evaluated for timing, not scored as complete solutions.

## Failures and limitations

The measured suite completed without HTTP/stream errors or an observed OOM/server exit. The same server PID was present afterwards, `/health` returned `ok`, and all three slots were idle. Final GPU diagnostics reported zero volatile/aggregate corrected and uncorrected ECC totals and no active thermal/power slowdown events; this final snapshot does not establish that no throttling occurred during the run. No launch configuration was changed between measured requests. Six of nine capped natural-chat requests emitted no final-answer content, as detailed above.

- This is one configured deployment. No baseline with MTP disabled, different cache dtype, GPU count, layer placement, or sampler supports attributing a speedup to any individual feature.
- PCIe widths are asymmetric and one GPU crosses the CPU/NUMA interconnect. Bandwidth was not measured; no scaling-efficiency claim follows from the throughput results.
- No global cache flush. Use per-request cache counters to distinguish fresh and repeated-prefix results. Fixed seed does not guarantee byte-identical outputs across cache/batch paths, especially with temperature 1.0.
- One-second telemetry can miss peaks. Host memory and device power are not process-exclusive. RAM prompt-cache occupancy, energy, wall power, and continuous throttling history were not measured.
- Context allocation and successful spot checks do not prove full-window quality or simultaneous maximum-context capacity. Vision tests use small synthetic images rather than diverse natural scenes/documents.
- Exact checkpoint publisher/upstream revision and conversion commands remain unknown. File hashes, GGUF metadata, source commit, and binary hashes identify the measured artifacts.

## Raw evidence

The dated October 22 preflight files are retained for provenance only and excluded from every result above. All reported measurements come from the October 23 `results.jsonl` run.

- [Client](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/benchmark.py), [summary/check script](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/summarize.py), [inventory collector](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/inventory.py), [launch record](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/launch.sh).
- [Measurements, outputs, timing counters, telemetry](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/results.jsonl), [computed summary](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/summary.json), [model checksums](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/model-checksums.json).
- [Source/build/model inventory](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/inventory.json), [hardware environment](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/environment.txt), [final health](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/final-health.txt).
- Image fixtures: [4827](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/vision-0.png), [6193](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/vision-1.png), [7358](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/vision-2.png).
- [SHA-256 evidence manifest](2026-10-23-qwen38-27b-mtp-llamacpp-evidence/SHA256SUMS). No model weights, credentials, private SSH address, or personal username included in report evidence.
