# Benchmark or working recipe title

> Template only. No measurements are supplied by this file. Replace the placeholders and remove sections that do not apply; explain important omissions.

## Status and provenance

- Date:
- Author / affiliation, if any:
- Evidence: independently reproduced / first-hand test / third-party report:
- Result: works / partially works / fails:
- Original source and related issue/PR:
- Exact steps tested; remaining untested paths:

## Hardware

| Field | Value |
| --- | --- |
| GPU model, count, and VRAM per card | |
| PCIe / SXM generation and baseboard/adapter | |
| Topology and NVLink connections | |
| Usable VRAM before launch | |
| CPU, host RAM, NUMA placement | |
| Storage | |
| Network / inter-node fabric | |
| Power limit and observed clocks | |
| Cooling, peak temperature, throttling/ECC status | |

Attach relevant `nvidia-smi` and topology output. For multiple GPUs, include a peer/collective bandwidth result if communication is material to the claim.

## Software

| Field | Value |
| --- | --- |
| OS, architecture, kernel, glibc where relevant | |
| NVIDIA driver version and module flavor | |
| CUDA compiler version, if used | |
| Framework/runtime CUDA version | |
| Torch / cuDNN / NCCL versions, if used | |
| Engine repository, exact release and commit | |
| Attention and quantization kernel versions | |
| Build flags and GPU architecture targets | |
| Container image digest / dependency lock | |

Record local patches and environment variables affecting performance. Separate CUDA driver capability, compiler, and bundled runtime versions.

## Model and workload

| Field | Value |
| --- | --- |
| Model ID and exact revision | |
| Total parameters; active parameters if MoE | |
| Quantized checkpoint publisher and revision | |
| Weight format, file size, and checksum | |
| Compute dtype and KV-cache dtype | |
| Attention backend / custom kernels | |
| Context limit, actual input tokens, output tokens | |
| Batch size / concurrent requests | |
| GPU split / tensor or pipeline parallelism | |
| CPU/disk offload | |
| Speculative decoding / draft model | |
| Prefix cache: on/off; cold/warm | |
| Sampling parameters and seed | |
| Image resolution/count, video frames, or audio duration | |

## Reproduction

Provide installation/build steps and the exact launch/benchmark commands. Identify all required files and revisions without uploading model weights. Explain warm-up, compilation, graph capture, and whether download/startup time is excluded.

## Results

Report repeated runs, sample counts, and the chosen summary statistic. Use `not measured` instead of inventing missing values.

| Metric | Value | Method / scope |
| --- | --- | --- |
| Time to first token, seconds | | |
| Prompt processing, tokens/s | | |
| Single-request decode, tokens/s | | |
| Aggregate serving throughput, tokens/s | | |
| End-to-end latency, seconds; p50/p95 if applicable | | |
| Peak VRAM per GPU | | |
| Peak host RAM | | |
| Startup / model-load time | | |
| Image/video/audio wall-clock metric | | |
| GPU power / wall power / energy | | State which was measured. |

## Correctness and quality

- Reference implementation or baseline:
- Evaluation task/dataset, revision, sample count, and metric:
- Numerical checks, NaNs/infinities, or kernel comparison tolerances:
- VLM image/grounding or OCR check, if applicable:
- Long-context quality check, if claiming useful long context:
- Known discrepancies or unsupported operations:

## Failures and limitations

Provide exact errors and affected configurations. Distinguish a load failure, out-of-memory event, unsupported instruction/kernel, numerical failure, and poor performance. Explain what was changed between attempts.

## Raw evidence

Link logs, benchmark output, scripts, plots, and related issues. Include a checksum or immutable revision when practical. Remove credentials and private data before publishing.
