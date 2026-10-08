# Research notes

[Back to the resource list](../README.md)

## Scope and cutoff

This repository was assembled from public web sources with a cutoff of **2026-10-08**. “Late 2026” means evidence available by that date, not a prediction about the rest of the year.

The search covered hardware variants, CUDA/driver lifecycle, framework wheels, inference servers, community Volta forks, attention and quantization kernels, model families, VLM/OCR, retrieval, speech, diffusion/video, training, multi-GPU operation, benchmarks, and failure reports. It cannot establish that every relevant page on the internet has been found.

Primary sources were preferred: vendor documentation, upstream repositories, original authors' deployment repositories, model cards, papers, and first-hand issue reports. General lists are included as discovery aids, not as proof of hardware support.

## Evidence rules

| Evidence | What it establishes | What it does not establish |
| --- | --- | --- |
| Hardware specification | Architecture, memory options, electrical/mechanical limits | A current wheel's compiled architectures |
| Versioned support matrix | The publisher's support claim for that release | Every optional extension or future release |
| Upstream implementation | A source/build path and documented features | That an arbitrary prebuilt image uses the same path |
| Community recipe | What an author reports for a particular configuration | Independent reproduction or universal compatibility |
| Model card | Architecture, intended use, license, publisher's requirements | A working V100 environment or measured performance |
| Issue report | A reported problem under recorded conditions | That every release is broken or that the issue remains unresolved |
| Paper | A method and the authors' experiment | A maintained installable package |

No V100 hardware was available for this research, so this repository does not label any new measurement as independently tested. The setup snippets are documentation-derived patterns. The accompanying benchmark file is a blank template.

## Compatibility decisions that shape the list

- [NVIDIA's architecture-support announcement](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/) separates the driver lifecycle from the CUDA compiler cutoff. Therefore the list treats driver, compiler, application runtime, and compiled GPU targets as different checks.
- [PyTorch's September 2026 announcement](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432) identifies 2.14/cu126 as the final prebuilt CUDA 12.x line. This supersedes older advice to install an unqualified current Torch wheel.
- [The earlier cu128 packaging notice](https://dev-discuss.pytorch.org/t/dropping-volta-support-from-cuda-12-8-binaries-for-release-2-11/3290) explains why a newer cu128 wheel and an older community-pinned cu128 wheel can have different Volta support.
- [Current cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html) and [cuDNN 9.10.2](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.10.2/reference/support-matrix.html) demonstrate another independent version boundary. The latter is a documented compatible example, not a claim that it is the final possible cuDNN release.
- [Current vLLM requirements](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) and [v0.8.5 documentation](https://docs.vllm.ai/en/v0.8.5/getting_started/installation/gpu.html) are listed separately. A community fork is neither an upstream support promise nor proof that no other source build can work.
- [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM), [marlin_v100](https://github.com/zhinianqin/marlin_v100), and related implementations demonstrate why native hardware arithmetic must be distinguished from checkpoint storage/dequantization. Their claims remain specific to their kernels and model paths.
- [Unsloth's published requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements) include V100. The list therefore avoids a blanket “Unsloth unsupported” label while retaining concrete kernel/dtype failure reports.

## Memory and performance estimates

The README's workload table is an editorial planning guide based on raw weight arithmetic and additional runtime requirements. It is not a benchmark, a fit guarantee, or a recommendation to buy a particular system.

Model size alone cannot settle fit: quantization mixtures, attention architecture, MoE total weights, visual encoders, context, batching, CPU offload, and per-device placement all matter. Hardware bandwidth figures likewise cannot be converted directly into application tokens/s.

The repository intentionally does not rank engines by headline throughput. Published reports differ in hardware, draft models, sampling, prompt caching, concurrency, precision, and output length. A reproducible comparison needs the fields in the [benchmark template](../benchmarks/TEMPLATE.md).

## Link and maintenance limitations

External resources were discovered and reviewed through web retrieval; some projects were evaluated at README/model-card level, not by auditing all source code. This is not a security audit, an exhaustive HTTP availability check, or a claim that every dependency resolves today.

Links to `main`, `master`, `latest`, model collections, and issue threads are intentionally useful discovery destinations, but their content moves. Contributors should include immutable commits, model revisions, package versions, and container digests in working recipes. Keep historical version boundaries even if the surrounding documentation changes.

The snapshot date describes the research. It should not be automatically advanced by a formatting change or an unverified link addition. Substantive new compatibility evidence should identify its own date.
