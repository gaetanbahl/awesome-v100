# Awesome V100

> A practical resource collection for AI on NVIDIA Tesla V100 GPUs: 16 GB or 32 GB, PCIe or SXM, from one card to multi-GPU servers.

**Research snapshot: October 8, 2026.** This covers what was documented by that date, not developments later in 2026. V100s can still run quantized language models, vision-language models, embeddings, speech recognition, diffusion, and adapter fine-tuning. Software selection matters as much as VRAM: these are **Volta / compute capability 7.0 / `sm_70`** GPUs.

**Contributions are welcome!** Add useful resources, reproducible results, corrections, and working configurations through an issue or pull request. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [benchmark template](benchmarks/TEMPLATE.md).

This is primarily a source-reviewed collection, **not a hardware-tested compatibility certification**. Explicitly labeled first-hand benchmark reports cover only their recorded configurations. A model card establishes what a model is; it does not establish that its default installation works on a V100. Community performance claims remain attributed to their authors.

## Contents

- [Start here](#start-here)
- [Compatibility in October 2026](#compatibility-in-october-2026)
- [What fits in 16 or 32 GB](#what-fits-in-16-or-32-gb)
- [Hardware, drivers, and CUDA](#hardware-drivers-and-cuda)
- [General inference engines and interfaces](#general-inference-engines-and-interfaces)
- [V100 community engines and deployment recipes](#v100-community-engines-and-deployment-recipes)
- [Attention and quantization kernels](#attention-and-quantization-kernels)
- [Language models and quantized checkpoints](#language-models-and-quantized-checkpoints)
- [Vision-language models, OCR, and document understanding](#vision-language-models-ocr-and-document-understanding)
- [Embeddings, rerankers, and retrieval](#embeddings-rerankers-and-retrieval)
- [Speech and audio](#speech-and-audio)
- [Image and video generation](#image-and-video-generation)
- [Other computer vision workloads](#other-computer-vision-workloads)
- [Fine-tuning and training](#fine-tuning-and-training)
- [Multiple GPUs, offloading, and cluster operation](#multiple-gpus-offloading-and-cluster-operation)
- [Benchmarking, evaluation, and health checks](#benchmarking-evaluation-and-health-checks)
- [Compatibility reports and common traps](#compatibility-reports-and-common-traps)
- [Related collections and research method](#related-collections-and-research-method)
- [Contributing and license](#contributing-and-license)

## Start here

| Goal | First route to investigate | Why |
| --- | --- | --- |
| Run a local quantized LLM | [llama.cpp](https://github.com/ggml-org/llama.cpp), built for `sm_70` with CUDA 12.x | Broad GGUF support, explicit GPU offload, and CPU/GPU splitting. |
| Use a familiar model API | [Transformers](https://huggingface.co/docs/transformers/en/attention_interface) with a compatible PyTorch wheel | FP16 plus eager attention is a useful baseline before enabling optional kernels. |
| Run a small VLM | [llama.cpp multimodal](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md) | Supports image-capable GGUF models and their matching vision projectors. |
| Serve modern models across several V100s | [V100 community deployments](#v100-community-engines-and-deployment-recipes) | Active forks add kernels and model paths absent from current upstream serving engines. |
| Adapt a model to a dataset | [PEFT quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization) | LoRA/QLoRA can reduce the trainable-state memory requirement substantially. |
| Establish a working environment | [Getting started](docs/GETTING_STARTED.md) | Version selection, an FP16 smoke check, source-build examples, and troubleshooting. |

**Evidence labels used below:** **Docs** = first-party documentation or specifications; **Build** = a plausible upstream path that still needs a compatible build and dependencies; **Community** = an author's V100 implementation or report, independently unverified here; **Model** = a checkpoint/architecture candidate, not a V100 runtime guarantee; **Legacy** = a historical route worth preserving; **Research** = a paper or experimental implementation. These labels describe the evidence, not quality rankings.

## Compatibility in October 2026

| Component or feature | V100 status | Practical consequence |
| --- | --- | --- |
| CUDA compiler and driver | CUDA **12.9 is the last toolkit** able to compile for Volta; **R580 is the final supporting driver branch**, with NVIDIA support planned through mid-2028. | Preserve a CUDA 12.x toolchain. The CUDA version displayed by `nvidia-smi` is not proof of the application's runtime or compiled GPU targets. [NVIDIA's policy](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/) explains the boundary. |
| PyTorch binary packages | **2.14 + cu126** is the final published CUDA 12.x wheel line according to the September 2026 announcement; 2.15 removes it. | Pin a compatible wheel. From 2.15, the documented CUDA 12.x route is a source build, with separate dependency checks. See the [release notice](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432). |
| PyTorch cu128 packages | Volta was dropped from these binaries starting with **2.11**. Older combinations can differ. | Do not replace a working cu126 installation with a newer cu128 wheel. A community recipe pinned to 2.10/cu128 is a separate case. [Packaging notice](https://dev-discuss.pytorch.org/t/dropping-volta-support-from-cuda-12-8-binaries-for-release-2-11/3290). |
| cuDNN | Current **9.27** matrices exclude Volta; archived **9.10.2** matrices include it. | A CUDA 12 package label alone is insufficient. Preserve the framework's compatible cuDNN dependency set; compare the [current](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/support-matrix.html) and [archived](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.10.2/reference/support-matrix.html) matrices. |
| Arithmetic | Native FP16 Tensor Cores; no native BF16, TF32, FP8, or FP4 Tensor Core execution. | FP16 is the usual fast compute dtype. Quantized storage can still work through compatible dequantization kernels. [Volta tuning guide](https://docs.nvidia.com/cuda/archive/12.9.1/volta-tuning-guide/index.html). |
| bitsandbytes | NF4/FP4 and 8-bit optimizers have older-GPU paths; **LLM.int8() inference requires Turing or newer**. | Use a release/platform build containing Volta code and FP16 4-bit computation. “8-bit optimizer” and “8-bit inference” are different capabilities. [Hardware requirements](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes). |
| Current upstream vLLM | Published GPU installation requirements start at **compute capability 7.5**. | Use a documented community fork or a deliberately pinned legacy stack, not an unqualified latest image. [Current requirements](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/). |
| Current upstream SGLang | The current installation path uses CUDA 13; its standard FlashInfer path also excludes `sm_70`. | Volta-specific forks are distinct deployments. [Current installation guide](https://docs.sglang.io/docs/get-started/install). |
| Upstream FlashAttention | Stock FA2/FA3/FA4 do not provide a V100 installation route. | Use eager/compatible SDPA fallback or a separately verified Volta implementation. llama.cpp's own flash-attention kernels are a different implementation. [Upstream requirements](https://github.com/Dao-AILab/flash-attention). |
| Current upstream Triton | Official NVIDIA support starts at **compute capability 8.0**. | Do not assume default `torch.compile`, Triton attention, or fused training kernels work. Older/custom ports require their own recipe. [Triton project](https://github.com/triton-lang/triton). |
| Current TensorRT | Current support matrices start at **compute capability 7.5**. | Historical TensorRT deployments require archived releases; current TensorRT/TensorRT-LLM containers are not a V100 baseline. [TensorRT matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html). |
| MIG and MPS | V100 is absent from the supported MIG devices; MPS is a separate process-sharing facility. | No MIG hardware partitions. MPS does not combine GPU memory. See [MIG supported GPUs](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html) and [MPS documentation](https://docs.nvidia.com/deploy/mps/latest/index.html). |

**FP8/NVFP4/MXFP4 checkpoint support is backend-specific.** V100 has no native hardware for those newer formats, but specialized 2026 projects implement storage/dequantization paths with FP16 computation. Conversely, downloading a small checkpoint does not make an Ampere/Hopper-only kernel executable on Volta.

## What fits in 16 or 32 GB

These are **planning estimates for inference**, not measured guarantees. Start with short context, batch/concurrency 1, and a supported model architecture. Image encoders, quantization metadata, unquantized tensors, KV cache, workspaces, and fragmentation all consume additional memory.

| Available GPUs | Sensible starting workloads | Main constraint |
| --- | --- | --- |
| 1 × 16 GB | 7–8B Q4/Q5 LLMs; many 14B Q4 models with conservative settings; small 1–4B VLMs; embeddings, Whisper, SDXL with memory controls | Long context, large images, and concurrent requests can exhaust the remaining VRAM. |
| 1 × 32 GB | 27–32B Q4 LLMs; smaller models at higher precision; larger VLMs; more room for LoRA/QLoRA | A 14B FP16 model is already close to the card's capacity after overhead. Some hybrid/MoE architectures need special kernels. |
| 2 × 16 GB | Roughly the same model-weight class as one 32 GB card when the engine can shard it | More communication and per-device constraints; this is not a transparent 32 GB allocation. |
| 2 × 32 GB or 4 × 16 GB | Many 70B Q4 models using supported sharding; larger image/context budgets for smaller models | Actual quantization size and placement matter. PCIe topology can dominate tensor-parallel latency. |
| 4 × 32 GB | 70B Q8-class workloads; selected modern MoE/VLM community recipes; several independent smaller-model replicas | Total MoE parameters determine storage, not just parameters active per token. |
| 8 × 32 GB and beyond | 70B FP16-class sharding; selected larger quantized MoEs; distributed adapter training | Engine support, interconnects, host RAM, and correctness checks become first-order requirements. |

For a dense model, the raw weight lower bound in decimal GB is approximately `parameters_in_billions × bits_per_weight / 8`. For example, 70B at exactly 4 bits is 35 GB **before** metadata and runtime memory. Advertised Q4 files usually contain a mixture of tensor precisions. GB and GiB also differ.

For conventional full-attention KV caches, a useful starting estimate in bytes is `2 × layers × KV_heads × head_dimension × cached_tokens × concurrent_sequences × bytes_per_element`. GQA, sliding windows, cache sharing, MLA, hybrid attention, and quantized caches change this. Consult the [Transformers cache guide](https://huggingface.co/docs/transformers/en/kv_cache) to understand why context and concurrency can matter as much as weight size.

Fine-tuning has a different budget: activations, gradients, optimizer states, sequence length, LoRA rank, and checkpointing matter. A model fitting for inference does not establish that it fits for training.

## Hardware, drivers, and CUDA

### Specifications and physical integration

- **Docs — [NVIDIA legacy CUDA GPU table](https://developer.nvidia.com/cuda/gpus/legacy)** — Establishes V100's compute capability of 7.0, the value to check against every engine and kernel requirement.
- **Docs — [Tesla V100 product page](https://www.nvidia.com/en-gb/data-center/tesla-v100/)** — Official overview of Volta, HBM2, and the PCIe/SXM product family; useful for identifying what a seller is actually offering.
- **Docs — [V100 data sheet](https://images.nvidia.com/content/pdf/vgpu/data-sheet/nvidia-v100.pdf)** — Compares official form factors, memory capacities, power, and bandwidth specifications instead of mixing figures from different V100 variants.
- **Docs — [V100 PCIe product brief](https://images.nvidia.com/content/tesla/pdf/Tesla-V100-PCIe-Product-Brief.pdf)** — Mechanical dimensions, passive cooling, airflow, 250 W board power, and connector details. The specified CPU-style 8-pin power connection must not be confused with an ordinary PCIe GPU cable.
- **Docs — [Volta tuning guide, CUDA 12.9.1](https://docs.nvidia.com/cuda/archive/12.9.1/volta-tuning-guide/index.html)** — Architecture-level reference for Tensor Cores, occupancy, memory, and kernel design; useful when evaluating claims about newer numeric formats.
- **Community — [SXM2-to-PCIe adapter project](https://github.com/LiuXinyu12378/SXM2_to_PCIE_adapter)** — An open hardware integration reference. SXM modules need appropriate power, cooling, firmware, and a suitable baseboard/adapter; an adapter alone does not create NVLink connectivity.
- **Community / Legacy — [Building a poor man's supercomputer](https://github.com/l4rz/building-a-poor-mans-supercomputer)** — A first-hand multi-V100 SXM2 build. Useful engineering context for host platforms and cooling; its historical prices are not October 2026 buying advice.

The 16 GB and 32 GB variants share the `sm_70` instruction-set boundary. PCIe cards and SXM modules differ in integration, power, clocks, and available interconnects. An SXM2 server's advertised aggregate NVLink bandwidth is not the bandwidth available between every pair of GPUs. Specialty SXM/NVSwitch systems also need their own platform documentation.

### Driver and runtime foundations

- **Docs — [NVIDIA GPU architecture support policy](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/)** — The authoritative explanation of the CUDA 13 compilation cutoff and final Volta driver branch; central to keeping a maintainable environment.
- **Docs — [CUDA Toolkit archive](https://developer.nvidia.com/cuda-toolkit-archive)** — Access to older toolkits for reproducible V100 builds. Choose the version required by the project, rather than automatically taking the newest archive entry.
- **Docs — [CUDA compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/latest/index.html)** — Explains driver/runtime relationships; helps distinguish an insufficient driver from a binary that simply lacks Volta kernels.
- **Docs — [CUDA 12.6.1 Linux installation guide](https://docs.nvidia.com/cuda/archive/12.6.1/cuda-installation-guide-linux/index.html)** — A versioned installation reference, including kernel-module choices. Volta needs NVIDIA's proprietary kernel-module flavor; newer open modules are not its replacement.
- **Docs — [NVIDIA Container Toolkit installation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)** — Passes GPUs into containers. It does not add `sm_70` code to an incompatible CUDA 13 application image.
- **Docs — [PyTorch CUDA 12.6 retirement announcement](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)** — Identifies the final compatible prebuilt release line and the subsequent source-build route.
- **Docs — [PyTorch previous versions](https://pytorch.org/get-started/previous-versions/)** — Install commands for historical wheel combinations; useful when a model engine requires an older Torch/CUDA pair.
- **Docs — [bitsandbytes installation matrix](https://huggingface.co/docs/bitsandbytes/main/en/installation)** — Shows platform, toolkit, and compiled architecture differences. Linux and Windows wheels should not be assumed to contain identical GPU targets.
- **Docs — [JAX installation](https://docs.jax.dev/en/latest/installation.html)** — Documents an older-GPU CUDA 12 route and a stricter CUDA 13 requirement; useful for JAX work, with separate checks for optional Pallas/custom kernels.
- **Docs — [ONNX Runtime CUDA execution provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)** — CUDA/cuDNN compatibility tables for ONNX inference. Check the actual provider build and dependency versions for Volta.
- **Docs — [TensorFlow pip installation](https://www.tensorflow.org/install/pip)** — GPU requirements and build guidance for TensorFlow workloads; verify the chosen wheel's architectures rather than extrapolating from generic CUDA support.

## General inference engines and interfaces

### Local and application inference

- **Build — [llama.cpp](https://github.com/ggml-org/llama.cpp)** — The main GGUF route for local LLMs, partial GPU offload, and multiple GPUs. Explicitly build CUDA code for `sm_70` and record the commit.
- **Docs — [llama.cpp build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)** — Source-build flags and backend choices. Its CUDA options explain why forcing MMQ is a memory/performance tradeoff on V100, not a universal speed fix.
- **Docs — [llama-server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)** — API serving, context, batching, GPU split, and cache settings; useful for turning a working local model into a repeatable service.
- **Build — [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)** — Python bindings and an API server around llama.cpp. A source build can select Volta explicitly when a prebuilt wheel cannot.
- **Build — [Ollama GPU support](https://docs.ollama.com/gpu)** — Official supported-device guidance includes V100. Verify the specific runner/release actually used and check for CPU fallback; a support-table entry does not override release regressions.
- **Build — [KoboldCpp](https://github.com/LostRuins/koboldcpp)** — A GGUF-based local interface with bundled serving features. Select a compatible CUDA build or compile it for Volta.
- **Build — [LocalAI](https://github.com/mudler/LocalAI)** — An API layer over several local model backends. V100 compatibility follows the chosen backend and CUDA image, not the API compatibility label.
- **Build — [Text generation web UI / textgen](https://github.com/oobabooga/textgen)** — A multi-backend interface useful for experimentation. Select a backend and dependency set that actually support Volta.
- **Build — [Open WebUI](https://github.com/open-webui/open-webui)** — A browser interface for an already working Ollama or OpenAI-compatible service. The frontend does not remove GPU restrictions in the inference server.
- **Build — [Transformers attention interface](https://huggingface.co/docs/transformers/en/attention_interface)** — How to select eager, SDPA, or external attention implementations. Use it to avoid accidentally selecting an unsupported fused kernel.
- **Build — [LMDeploy](https://github.com/InternLM/lmdeploy)** — Another serving engine with TurboMind paths and reported V100-compatible quantization support, including newer format handling. Check the exact release, model, and backend instead of applying a blanket MXFP4 rule.
- **Docs — [CTranslate2 hardware support](https://opennmt.net/CTranslate2/hardware_support.html)** — An inference runtime for supported translation, speech, and transformer architectures; its GPU requirements provide an alternative to large general-purpose serving stacks.
- **Docs — [CTranslate2 quantization](https://opennmt.net/CTranslate2/quantization.html)** — Its capability table includes FP16 and INT8/FP16 paths for compute capability 7.0. These are not the same kernels or restrictions as bitsandbytes LLM.int8().

### Deliberately pinned historical routes

- **Legacy — [vLLM 0.8.5 GPU installation guide](https://docs.vllm.ai/en/v0.8.5/getting_started/installation/gpu.html)** — Versioned documentation that includes V100. Useful for a legacy V0-engine deployment; it is not evidence that current upstream wheels or modern model architectures work.
- **Legacy — [vLLM production-stack V100 TP2 example](https://github.com/vllm-project/production-stack/blob/main/tutorials/assets/values-25-v100-multi-gpu-tp2.yaml)** — A concrete two-GPU configuration pinned to the older compatible image; useful for preserving a known deployment pattern.
- **Legacy — [ExLlamaV2](https://github.com/turboderp-org/exllamav2)** — An archived GPTQ/EXL2 engine relevant to existing installations. Attention backend and feature choices need special care because newer generator paths depend on FlashAttention 2.

## V100 community engines and deployment recipes

These are particularly valuable discoveries from the 2026 ecosystem. **Do not combine their installation instructions into one environment.** Many patch vLLM/SGLang, replace quantization kernels, or require an exact Torch version. A successful 4 × 32 GB SXM2 result does not demonstrate the same workload on a 16 GB PCIe card.

### Serving engines and application builds

- **Community — [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM)** — A major SM70-focused serving fork with modern model, quantization, attention, and speculative-decoding work. Published v1.5.1 requires Linux x86-64, Python 3.12, glibc ≥2.38, Torch 2.10/cu128, and CUDA 12.8 tooling; distinguish release wheels from newer source changes.
- **Community — [maikzz32/vllm-v100](https://github.com/maikzz32/vllm-v100)** — An independent continuation derived from an earlier 1Cat release. Useful for alternative fixes, but its lineage and supported combinations should be checked independently.
- **Community — [haohervchb/sglang-V100](https://github.com/haohervchb/sglang-V100)** — A Volta-oriented SGLang port with custom attention and quantization work. Provides implementation context for other SGLang-based V100 deployments.
- **Community — [sglang-sxm2](https://github.com/dg1kjd/sglang-sxm2)** — Model-specific recipes for multi-SXM2 systems, including Qwen3.8-Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1-Flash, and MiniMax-H3. Its documented 32 GB configurations and smoke-test limitations matter; these are not generic 16 GB recipes.
- **Community — [hvico/sglang-V100](https://github.com/hvico/sglang-V100)** — A related fork exploring PCIe operation and an optional custom all-reduce path. Useful when an SXM/NVLink recipe does not match the host topology.
- **Community — [ltarcher/sglang-v100-qwen3.8-flash-next](https://github.com/ltarcher/sglang-v100-qwen3.8-flash-next)** — Focused Qwen/DeepSeek deployment work with source guards and multi-GPU configuration details; a model-specific recipe rather than upstream compatibility evidence.
- **Community — [GooseLLM](https://github.com/haohervchb/GooseLLM)** — Another Volta serving branch with TileLang/attention integration; useful for following the evolution of the community kernel stack.
- **Community — [llama.cpp-v100](https://github.com/1115714829/llama.cpp-v100)** — A specialized llama.cpp fork targeting multi-V100 inference, multimodal models, and speculative decoding. Its very-long-context speed/memory demonstrations must not be mistaken for validated long-context answer quality.
- **Community — [v100-llm-kit](https://github.com/andrewleech/v100-llm-kit)** — Packaging and serving work aimed at a single 16 GB SXM2 V100, including Windows/Linux usage. Valuable because many other 2026 recipes assume 32 GB cards.
- **Community — [ninfer-v100](https://github.com/geoffwatts/ninfer-v100)** — A narrow, checkpoint-specific single-GPU inference project. Useful for studying targeted optimizations, not as a drop-in replacement for a general model server.
- **Community — [exllamav100](https://github.com/Vendetta1871/exllamav100)** — A llama.cpp-derived approach to EXL3-format execution on Volta. This is separate from upstream ExLlamaV3 GPU support.
- **Community — [LM Studio CUDA Volta patch](https://github.com/TownsendBrown/lmstudio-cuda-volta-patch)** — A version-specific replacement backend for older GPUs. Useful to existing LM Studio users who can reproduce the exact application/backend pairing.

### Reproducible deployment reports

- **Community — [v100-vllm-2026](https://github.com/KumphanartDansiri/v100-vllm-2026)** — An eight-V100 32 GB investigation with modern model benchmarks, source builds, and patches; useful for comparing actual recipe requirements instead of relying on model-size arithmetic alone.
- **Community — [V100 and RTX 2080 Ti recipes](https://github.com/redlinedtm-jpg/vllm-v100-2080ti-recipes)** — Deployment and hardware notes across older NVIDIA GPUs. Keep the V100 and Turing instructions distinct, and treat older “impossible” conclusions as version-specific.
- **Community — [GLM-5 on V100](https://github.com/bayley/glm5-on-v100)** — A patch set reporting GLM-5.1 AWQ deployment on 16 × 32 GB V100s across two InfiniBand-connected nodes. Illustrates a much larger cluster use case; it is not a complete standalone engine or a two-card recipe.
- **Community — [Qwen3.8-Flash-Next V100 recipe](https://huggingface.co/peasantsmith/qwen38-flash-next-v100-recipe)** — A checkpoint-adjacent deployment recipe; useful for following the exact model format, launcher, and multi-GPU assumptions together.
- **Community — [V100 benchmarks 2026](https://github.com/pocketcoder-ch/v100-benchmarks-2026)** — A broad first-hand catalogue spanning LLMs, images, video, and speech with benchmark material. Use its recorded configurations/results as leads; independently check hardware explanations and cross-model comparability.

## Attention and quantization kernels

### Volta-specific implementations

- **Community — [ai-bond/flash-attention-v100](https://github.com/ai-bond/flash-attention-v100)** — A Volta-focused attention implementation for V100/Titan V. Check its supported shapes, dtype, backward pass, and framework integration before treating it as a replacement for another attention package.
- **Docs — [flash-attention-v100 installation instructions](https://github.com/ai-bond/flash-attention-v100/blob/main/utils/docs/install.md)** — The project's environment requirements; useful for avoiding ABI mismatches when installing its extension.
- **Community — [zhinianqin/flash-attention-v100](https://github.com/zhinianqin/flash-attention-v100)** — Another SM70 attention implementation with serving integration work. Included separately because projects with similar names are not necessarily API- or binary-compatible.
- **Community — [marlin_v100](https://github.com/zhinianqin/marlin_v100)** — Volta-specific quantized kernels and a patched vLLM integration. A useful counterexample to blanket claims that every Marlin/NVFP4/MXFP4 path requires a newer GPU; upstream Marlin rules still differ.
- **Community — [v100-skinny](https://github.com/dnv2003/v100-skinny)** — Specialized low-batch quantized matrix multiplication for Volta, including NVFP4 storage paths. Relevant to decoding latency, but tightly coupled to supported formats and engine integrations.
- **Community — [haohervchb/flashinfer](https://github.com/haohervchb/flashinfer)** — A Volta-oriented fork of a modern inference-kernel library. Do not substitute an ordinary upstream FlashInfer wheel for this recipe.
- **Research — [flash-attn-volta](https://github.com/AlexWortega/flash-attn-volta)** — A prototype forward/backward implementation using an older Triton stack. Useful for experimentation; it does not imply current stock Triton supports Volta.
- **Research — [VoltaFlash](https://github.com/ArjunSom9/VoltaFlash)** — Low-level fused-attention exploration for Volta; useful to developers learning why V100 kernels differ from Ampere implementations.
- **Research — [ZRayZzz/flash-attention-v100](https://github.com/ZRayZzz/flash-attention-v100)** — An educational CUTLASS-based implementation whose author discusses performance limitations. Included as a kernel-learning resource, not a promised speedup.
- **Research — [SparkAttention paper](https://arxiv.org/abs/2502.12784)** — Research specifically targeting efficient attention on Volta. Provides algorithmic context; a paper's reported results are not an installable, validated package.

### Format and backend references

- **Docs — [Transformers bitsandbytes guide](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)** — Explains 4-bit loading and compute-dtype configuration; use FP16 computation on V100 and distinguish storage precision from arithmetic support.
- **Build — [GPTQModel](https://github.com/ModelCloud/GPTQModel)** — A quantization toolkit with multiple execution backends. Useful for understanding GPTQ checkpoint creation and loading; the selected backend still needs its own Volta compatibility check.
- **Docs — [vLLM quantization matrix](https://docs.vllm.ai/en/latest/features/quantization/)** — Maps methods to hardware/backend constraints. A Volta column in a quantization table does not override the installed vLLM release's minimum GPU requirement.
- **Docs — [Upstream FlashAttention](https://github.com/Dao-AILab/flash-attention)** — The source of the standard package's architecture requirements; helps distinguish unsupported stock wheels from unrelated Volta ports.
- **Docs — [Upstream FlashInfer](https://github.com/flashinfer-ai/flashinfer)** — Reference for the standard inference-kernel library and its requirements; compare carefully with the Volta fork above.
- **Docs — [xFormers](https://github.com/facebookresearch/xformers)** — Attention/operator implementations used by some historical V100 stacks. Availability depends on the particular operator, build, Torch ABI, and release, not merely successful installation.
- **Docs — [ExLlamaV3](https://github.com/turboderp-org/exllamav3)** — The upstream EXL3 project, included to distinguish its requirements from similarly named community Volta implementations.

## Language models and quantized checkpoints

Choose a supported architecture first, then a quantization and context budget. These model cards are useful starting points, **not an assertion that their default commands or BF16 checkpoints run unchanged on V100**. Respect each model's license and access conditions.

### General text, coding, and reasoning candidates

- **Model — [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)** — A manageable general/reasoning model family for a single-card quantized setup; useful for comparing quantization and reasoning-budget tradeoffs.
- **Model — [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct)** — A coding-focused 7B candidate with a practical single-V100 footprint after quantization.
- **Model — [DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B)** — A smaller distilled reasoning model; useful when exploring reasoning workloads without the full parent model's memory requirements.
- **Model — [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)** — A widely supported architecture for comparing engines and quantizations; review its access gate and model license.
- **Model — [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct)** — A compact instruction model that leaves more VRAM for context or concurrent requests than larger dense models.
- **Model — [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B)** — A small language-model candidate for lower-memory experimentation and adapter training.
- **Model — [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b)** — A compact MoE checkpoint distributed with MXFP4 weights. Its advertised memory footprint is not a V100 kernel guarantee; use a backend with an explicit compatible conversion/execution path.

### Larger dense models and MoE candidates

- **Model — [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B)** — A useful intermediate dense-model target for comparing a constrained 16 GB quantized setup with a more generous 32 GB configuration.
- **Model — [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B)** — A larger dense model to investigate at Q4 on one 32 GB card or a supported multi-card split, with context and runtime overhead budgeted separately.
- **Model — [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B)** — A MoE model illustrating the distinction between active compute and stored weights: the roughly 3B active parameters do not give it a 3B model's storage footprint.
- **Model — [Llama 3.3 70B Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct)** — A concrete 70B candidate for quantized multi-V100 deployments. Useful for exploring the larger-model tier once sharding and peer communication are working; its model license applies.

### Checkpoints tied to V100 recipes

- **Community / Model — [Qwen3.8-27B-NVFP4](https://huggingface.co/philbert440/Qwen3.8-27B-NVFP4)** — An author-documented V100 quantization linked to a specific 1Cat stack and two 32 GB GPUs. Useful because the card explains the non-native format's execution assumptions.
- **Community / Model — [V100-validated quantizations collection](https://huggingface.co/collections/leoncca/v100-validated-quantizations)** — A collection whose author labels selected models as tested on V100. Read each underlying card's GPU count, engine, and version; “validated” is the publisher's claim.

## Vision-language models, OCR, and document understanding

Image resolution, image count, video frames, projector placement, and visual tokens all affect memory. A text-only success does not establish that the vision encoder or multimodal attention path works. BF16 defaults often need adjustment, and FP16 conversion can require numerical checks.

- **Docs — [llama.cpp multimodal guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)** — Supported architectures, image/audio/video input, and projector requirements; the main map for using GGUF VLMs on a compatible Volta build.
- **Model — [ggml-org multimodal GGUF collection](https://huggingface.co/collections/ggml-org/multimodal-ggufs)** — Paired model/projector distributions useful for avoiding incompatible GGUF and `mmproj` combinations.
- **Model — [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)** — A compact VLM candidate for image understanding and document tasks; control input resolution and use a supported attention path.
- **Model — [SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)** — A smaller image/video understanding model suited to exploring multimodal workloads with a limited VRAM budget.
- **Model — [moondream2](https://huggingface.co/vikhyatk/moondream2)** — A compact vision-language model for image questions and related tasks. Check the exact revision and runtime implementation, especially when remote model code is involved.
- **Model — [InternVL3-2B](https://huggingface.co/OpenGVLab/InternVL3-2B)** — A small member of a larger VLM family; image tiling/patch counts are important memory controls.
- **Model — [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it)** — A newer compact multimodal candidate with a supported-runtime requirement. “Effective” parameter naming should not be used as the total weight-memory count.
- **Model — [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B)** — A larger 2026 multimodal model appearing in several V100 community deployments. Hybrid attention and quantized execution require the exact backend recipe, not generic 27B sizing alone.
- **Model — [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR)** — A document/OCR-oriented model worth considering when the goal is structured extraction rather than general chat; verify its prompt and image-processing contract.
- **Build — [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)** — OCR pipelines and vision-language OCR models. A Paddle GPU installation and a GGUF export use different runtimes and must be checked separately.
- **Build — [ColPali](https://github.com/illuin-tech/colpali)** — Vision-based document retrieval that can complement OCR. Relevant for searching page images; review its dtype defaults, encoder footprint, and retrieval-index memory.

## Embeddings, rerankers, and retrieval

- **Build — [Sentence Transformers](https://github.com/huggingface/sentence-transformers)** — A practical framework for embedding and cross-encoder workloads on a compatible PyTorch stack; often a productive use for a single V100.
- **Model — [BGE-M3](https://huggingface.co/BAAI/bge-m3)** — A multilingual retrieval model with multiple retrieval representations; useful for evaluating search quality beyond generative chat.
- **Model — [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)** — A small embedding model candidate with room for batching on modest VRAM; check output validity when changing precision/backends.
- **Model — [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)** — A compact reranking stage for improving retrieval results without keeping a large generative model resident.
- **Build — [Faiss](https://github.com/facebookresearch/faiss)** — Vector indexing/search with CPU and GPU options. A CPU index can preserve V100 VRAM for encoders or generation; GPU indexes have their own memory budget.

## Speech and audio

- **Build — [faster-whisper](https://github.com/SYSTRAN/faster-whisper)** — Whisper transcription through CTranslate2, including FP16 and mixed INT8/FP16 modes. Pin CUDA/cuDNN/CTranslate2 together; the project's older-version notes are useful when current dependencies exclude Volta.
- **Build — [whisper.cpp](https://github.com/ggml-org/whisper.cpp)** — A separate C/C++ transcription path with CUDA support; useful when avoiding a large PyTorch dependency stack. Build with CUDA 12.x and Volta code generation.
- **Docs — [CTranslate2 precision table](https://opennmt.net/CTranslate2/quantization.html)** — Explains which inference precisions actually execute on `sm_70`, helping select a working faster-whisper compute type rather than copying a newer-GPU command.
- **Docs — [llama.cpp multimodal audio support](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)** — Tracks model-specific audio input support; useful when audio understanding belongs in the same service as text/image inference.

## Image and video generation

Start with FP16-compatible models and ordinary attention, then add offloading or alternative kernels deliberately. Very low quantization and CPU offload can make a workload fit while still leaving it slow. Report image size, steps, frame count, and wall-clock time.

- **Build — [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp)** — C/C++ image/video generation with quantization and offload options across several model families; an alternative to Python-centric diffusion stacks.
- **Docs — [stable-diffusion.cpp build guide](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/build.md)** — Backend and CUDA compilation details; use an explicit Volta target rather than assuming a downloaded binary contains it.
- **Docs — [Diffusers memory optimization](https://huggingface.co/docs/diffusers/en/optimization/memory)** — CPU offload, VAE slicing/tiling, and other controls useful for 16 GB cards; acceleration examples may require a different attention backend on V100.
- **Build — [ComfyUI](https://github.com/Comfy-Org/ComfyUI)** — A workflow interface for image/video models. Install a compatible Torch stack and inspect custom nodes for BF16, Triton, SageAttention, or newer-CUDA requirements.
- **Model — [SDXL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)** — An established image-generation baseline for measuring FP16 workflows before attempting newer, much larger models.
- **Community — [Wan2GP](https://github.com/deepbeepmeep/Wan2GP)** — Memory-conscious image/video workflows with extensive offloading options. Treat V100 support as a particular model/version configuration, not a guarantee for every advertised model.
- **Community — [Wan2GP V100 report](https://github.com/deepbeepmeep/Wan2GP/issues/1611)** — A first-hand V100 report useful for discovering a workable environment; an issue report does not establish performance across other video models.
- **Community — [MiniMax-H3 V100 deployment](https://github.com/noahark/minimax-h3-v100-deploy)** — A model-specific 2026 deployment guide comparing compatible runtime paths; useful for newer image/video experimentation with explicit hardware constraints.

## Other computer vision workloads

- **Build — [timm / PyTorch Image Models](https://github.com/huggingface/pytorch-image-models)** — Image classification and backbone models for FP16/FP32 training or inference; useful work that does not require a frontier LLM serving stack.
- **Build — [OpenCLIP](https://github.com/mlfoundations/open_clip)** — Image/text embeddings and contrastive-model tooling for search, filtering, and representation learning on a compatible PyTorch environment.
- **Build — [Segment Anything](https://github.com/facebookresearch/segment-anything)** — The original SAM segmentation project; an established vision workload with different requirements from newer video-oriented successors.
- **Build — [Ultralytics](https://github.com/ultralytics/ultralytics)** — Detection and related vision workflows. Assess the PyTorch execution path separately from TensorRT export, since current TensorRT support excludes Volta.

## Fine-tuning and training

Adapter training is usually the most accessible LLM training task on one or a few V100s. Use FP16 mixed precision with loss scaling where appropriate; **do not copy `bf16=True` or a mandatory FA2/Triton configuration blindly**. Some BF16-trained models need FP32 components to avoid FP16 overflow. Full training of small models remains possible; full fine-tuning of large models requires much more memory and often sharding/offload.

### Practical frameworks

- **Docs — [PEFT quantization guide](https://huggingface.co/docs/peft/en/developer_guides/quantization)** — Preparing quantized base models for adapter training; a good foundation for a conservative V100 QLoRA configuration.
- **Docs — [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer)** — Supervised fine-tuning for text and supported VLMs. Review dtype, attention, image processing, and memory settings instead of using a newer-GPU example unchanged.
- **Build — [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory)** — A configurable training interface covering many model families. Its memory estimates are starting points; disable unsupported acceleration and measure your actual sequence/image workload.
- **Build — [Axolotl installation](https://docs.axolotl.ai/docs/installation.html)** — Training-stack setup with dependency constraints. A V100 configuration needs compatible Torch, FP16, and attention choices; optional speed packages can raise the minimum architecture.
- **Docs — [Axolotl mixed precision](https://docs.axolotl.ai/docs/mixed_precision.html)** — Precision controls relevant to replacing Ampere-oriented BF16 defaults with a numerically checked V100 configuration.
- **Docs — [Unsloth requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements)** — The published requirements include V100/compute capability 7.0. Check the exact model and kernel path; this does not mean every Unsloth feature or Triton combination works.
- **Community — [Unsloth V100 BF16 issue](https://github.com/unslothai/unsloth/issues/4082)** — A concrete report showing why broad hardware support and a particular training configuration can disagree.
- **Docs — [PyTorch AMP recipe](https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html)** — Mixed precision and gradient scaling for FP16 training; useful for writing a numerically sound baseline before adding fused optimizers.
- **Docs — [DeepSpeed ZeRO tutorial](https://www.deepspeed.ai/tutorials/zero/)** — Explains optimizer/gradient/parameter partitioning and offload, helping distinguish actual memory savings from ordinary data parallelism.
- **Docs — [PyTorch FSDP tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html)** — Parameter sharding across GPUs for training. Its software examples still need adaptation to the chosen Volta-compatible release.
- **Build — [nanochat](https://github.com/karpathy/nanochat/blob/master/README.md)** — A compact end-to-end language-model training project. Its documented older-GPU dtype handling makes it useful for small-model learning experiments, rather than assuming an A100 training budget.

### Research foundations

- **Research — [LoRA](https://arxiv.org/abs/2106.09685)** — The low-rank adaptation method underlying many affordable fine-tuning workflows; explains what is trained and why optimizer-state memory shrinks.
- **Research — [QLoRA](https://arxiv.org/abs/2305.14314)** — Quantized-base adapter training and NF4; useful for understanding the method separately from any particular trainer's GPU requirements.
- **Research — [QDyLoRA](https://arxiv.org/abs/2402.10462)** — Reports Falcon-40B adaptation on a single 32 GB V100 under its specific experiment. A valuable V100 training reference, not a general promise that arbitrary 40B fine-tuning fits.

## Multiple GPUs, offloading, and cluster operation

**VRAM does not automatically pool.** DDP replicates a model; tensor/pipeline/layer parallelism and FSDP/ZeRO partition different parts of a workload. NVLink improves supported transfers but does not turn two GPUs into one allocator. PCIe deployments can be useful for capacity even when communication limits speed.

If a model fits on one GPU, independent replicas may provide better aggregate throughput than splitting every request. For mixed 16/32 GB cards, use an engine with uneven layer placement and measure free memory on each device. A nominal 1:2 split is only an initial guess. Multi-node operation additionally needs a working network/collective stack.

- **Docs — [llama-server GPU split options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)** — Layer, tensor, and device-placement controls; useful for matching a model to uneven VRAM and the actual interconnect.
- **Docs — [Accelerate big-model inference](https://huggingface.co/docs/accelerate/en/usage_guides/big_modeling)** — CPU/disk/GPU dispatch for models that exceed one device. `device_map="auto"` is primarily a capacity tool, not a promise of tensor-parallel speedup.
- **Docs — [Transformers multi-GPU inference](https://huggingface.co/docs/transformers/en/perf_infer_gpu_multi)** — Tensor-parallel concepts and supported model paths; useful after verifying that the underlying kernels run on V100.
- **Docs — [PyTorch DDP theory](https://docs.pytorch.org/tutorials/beginner/ddp_series_theory.html)** — Explains replicated data parallelism; essential for avoiding the assumption that adding a second GPU doubles model capacity in ordinary DDP.
- **Docs — [NCCL troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html)** — Diagnosis of peer access, topology, shared memory, and network issues that can masquerade as model-engine failures.
- **Build — [nccl-tests](https://github.com/NVIDIA/nccl-tests)** — Tests collective correctness and bandwidth before involving a large model. Build against a compatible CUDA/NCCL stack with Volta targets.
- **Build — [NVIDIA nvbandwidth](https://github.com/NVIDIA/nvbandwidth)** — Measures host/device and peer transfer patterns; useful for checking the real PCIe/NVLink topology rather than relying on advertised link rates.
- **Docs — [CUDA Samples releases](https://github.com/NVIDIA/cuda-samples/releases)** — Historical CUDA 12.x samples include device and peer-access diagnostics. Select an appropriate release instead of compiling a CUDA 13-era default branch blindly.
- **Docs — [Slurm generic GPU resources](https://slurm.schedmd.com/gres.html)** — GPU scheduling and allocation for shared V100 clusters; useful when several users or jobs need predictable access.
- **Docs — [Apptainer GPU support](https://apptainer.org/docs/user/latest/gpu.html)** — GPU containers in HPC environments; explains how host drivers and container libraries interact.
- **Docs — [NVIDIA MPS](https://docs.nvidia.com/deploy/mps/latest/index.html)** — Concurrent-process GPU sharing for suitable workloads. Included to distinguish process sharing from hardware partitioning or memory aggregation.
- **Community — [1Cat PCIe/NVLink discussion](https://github.com/1CatAI/1Cat-vLLM/discussions/650)** — First-hand discussion of topology and performance tradeoffs; useful context when adapting an SXM-tested recipe to PCIe cards.

## Benchmarking, evaluation, and health checks

Measure **correctness and performance separately**. Report prompt processing, token generation, time to first token, concurrency, cache state, and peak memory. Aggregate tokens/s across many users is not single-user decode speed. Image/video benchmarks need resolution, steps, frames, and time per output.

- **Docs — [llama-bench](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)** — Repeatable prompt-processing and generation microbenchmarks; useful for testing quantizations, split modes, and build flags without changing the whole application.
- **Build — [Language Model Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)** — Standardized task evaluation to catch quality regressions from quantization, dtype changes, or custom kernels.
- **Build — [LMMS-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval)** — Multimodal evaluation across vision/language tasks; useful when a VLM generates fluent text but mishandles the actual image input.
- **Docs — [nvidia-smi reference](https://docs.nvidia.com/deploy/nvidia-smi/index.html)** — GPU identity, memory, temperature, ECC, power, clocks, and topology reporting; the starting point for both deployment inventories and troubleshooting.
- **Build — [nvtop](https://github.com/Syllo/nvtop)** — Interactive utilization and process monitoring; useful for detecting CPU fallback, idle peer GPUs, or unexpected VRAM use.
- **Build — [gpu-burn](https://github.com/wilicc/gpu-burn)** — A deliberate thermal/stability stress tool, not a model benchmark. Use CUDA 12.x and explicitly select `COMPUTE=70`; current defaults should not be assumed to target V100.
- **Community — [V100 benchmarks 2026](https://github.com/pocketcoder-ch/v100-benchmarks-2026)** — Broad workload coverage and configurations to reproduce; compare only matching model revisions, quantizations, context lengths, and measurement methods.
- **First-hand test — [Mistral 5 Nano (NemoChonk 95B A7B) with Strata on 3× V100 PCIe 32 GB](benchmarks/2026-12-31-3x-v100-32gb-nemochonk-95b-strata.md)** — December 31, 2026. Custom standalone CUDA build with UD-Q4_K_XL and Q8_0 MTP. Measured 116.7 decode tokens/s across ten sequential chat requests and 2,931 prefill tokens/s on a fresh 74,061-token retrieval prompt. Includes prefix reuse, a counting failure, GPU telemetry, pinned weights and scripts.
- **First-hand test — [Qwen3.8-27B MTP Q8_0 with llama.cpp on 3× V100 PCIe 32 GB](benchmarks/2026-10-23-3x-v100-32gb-qwen38-27b-mtp-llamacpp.md)** — October 23, 2026 measurements with layer splitting, Q8_0 KV, and MTP: 38.6–47.5 tokens/s natural-chat task medians (including capped reasoning), fresh prefill through 65,536 tokens, prefix reuse, three-/six-client waves, and ten text/retrieval/image checks. Includes source/build details, model hashes, reproducible scripts, and raw evidence.
- **First-hand test — [Qwen3-VL 4B Instruct Q8_0 with Ollama on one V100 PCIe 32 GB](benchmarks/2026-10-22-1x-v100-32gb-qwen3-vl-4b-ollama.md)** — October 22, 2026 text/vision measurements on Ollama 0.40.3 with shared GPU residency and a 4k context: ~109 tokens/s natural-chat decode, verified uncached prefill, prefix reuse, queueing, and nine correctness checks including image OCR/shapes. Includes exact model hashes, fixtures, scripts, raw evidence, and a documented repetition-safeguard failure.
- **First-hand test — [1× V100 PCIe 32 GB: Qwen3.8-27B QUASAR NVFP4 sidecar](benchmarks/2026-10-22-1x-v100-32gb-qwen38-27b-sidecar.md)** — October 22, 2026 measurements on 1Cat-vLLM 1.5.1 without speculative decoding: ~26.5 tokens/s natural-chat decode, ~43 aggregate output tokens/s in four-client waves, cold prefill through 32k tokens, prefix reuse, and six small correctness checks. TP=1, FP16 compute, FP8 KV, low reasoning effort; includes raw data and scripts.
- **First-hand test — [2× V100 PCIe 32 GB: Qwen3.8-27B QUASAR NVFP4 with 1Cat-vLLM and DFlash2](benchmarks/2026-10-22-2x-v100-32gb-qwen38-27b-1cat.md)** — October 22, 2026 measurements on 1Cat-vLLM 1.5.1: natural-chat decode estimates of 81–143 tokens/s across three tasks, cold prefill through 32k tokens, CPU prefix-cache reuse, queueing, and six small correctness checks. Includes raw data and reproducible scripts; TP=2, FP16 compute, FP8 KV, PCIe ×16/×8, P2P disabled.
- **Local — [Benchmark submission template](benchmarks/TEMPLATE.md)** — A structured record of hardware, software, workload, output validity, and measurements so community results remain comparable.

## Compatibility reports and common traps

Issue links below document **specific reported failures**, not permanent diagnoses for all releases. Check their current status and affected commit before changing a working installation.

- **Community — [llama.cpp: CUDA 12.9 versus 12.8 on V100](https://github.com/ggml-org/llama.cpp/issues/28416)** — A 2026 report of allocation trouble under one toolchain combination; useful evidence that “last supported toolkit” is not necessarily the best toolkit for every project.
- **Community — [llama.cpp: Volta flash-attention head dimensions](https://github.com/ggml-org/llama.cpp/issues/28661)** — A shape-specific crash report; a reason to validate the actual model before enabling flash attention globally.
- **Community — [llama.cpp: V100 tensor-split hang](https://github.com/ggml-org/llama.cpp/issues/27366)** — A multi-GPU report relevant when comparing tensor splitting with a more conservative layer split.
- **Community — [llama.cpp: Qwen3 embedding NaNs on SM70](https://github.com/ggml-org/llama.cpp/issues/26044)** — Shows why valid-looking startup logs are not enough; check embedding values and retrieval quality.
- **Community — [llama.cpp: multi-Volta prefill report](https://github.com/ggml-org/llama.cpp/issues/29255)** — A larger multi-card failure report useful for investigating prefix/prefill-specific issues rather than assuming decode success covers every path.
- **Community — [Ollama V100 kernel-image regression](https://github.com/ollama/ollama/issues/16449)** — A release-specific failure despite general V100 support; useful when selecting or rolling back a runner version.
- **Community — [LocalAI CUDA 13 versus CUDA 12 report](https://github.com/mudler/LocalAI/issues/9948)** — Illustrates why an API-compatible container can still contain incompatible GPU binaries.
- **Community — [vLLM 0.9-era V100 kernel report](https://github.com/vllm-project/vllm/issues/19185)** — Historical evidence behind preserving older V100 deployments; do not generalize it to every later source fork.
- **Community — [Unsloth V100 Triton report](https://github.com/unslothai/unsloth/issues/1336)** — A concrete example of an optional kernel stack failing independently of basic Torch CUDA support.
- **Docs — [Current TensorRT support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html)** — Check before exporting an otherwise working vision model to an unsupported current runtime.
- **Docs — [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)** — A modern serving stack whose supported hardware/software must be checked separately; it is not the default route for this collection's V100 target.

| Symptom or assumption | What to check first |
| --- | --- |
| `no kernel image is available` / `invalid device function` | Does the failing wheel or extension actually contain `sm_70` code? Reinstall/rebuild that component, not just the driver. |
| “CUDA works” because Torch imports | Run a real FP16 GPU matrix multiplication and a cuDNN operation; optional extensions may still fail independently. |
| BF16 or FP8 checkpoint refuses to load | Separate checkpoint storage, compute dtype, and kernel support. Use an explicit supported conversion/backend; never assume universal CPU emulation. |
| NaNs, nonsensical text, blank images | Check dtype overflow, attention/quantization kernels, model revision, and projector/preprocessing compatibility. Compare with a conservative baseline. |
| Two cards have enough total VRAM, but allocation fails | Check per-card placement, replicated tensors, KV/cache allocation, temporary buffers, and usable memory. |
| Multi-GPU is slower | Measure peer bandwidth and collective performance; compare layer sharding, tensor parallelism, and independent replicas. |
| A community server starts successfully | Test real text/image requests, expected output, and error paths; startup is not proof that all custom kernels are implemented correctly. |
| A long-context benchmark fits | Test answer quality at that length. Allocation success and tokens/s do not establish useful context retention. |

## Related collections and research method

- **Reference — [Awesome LLM Quantization](https://github.com/pprp/awesome-llm-quantization)** — A broader index of methods and papers; useful for discovering compression approaches, followed by a separate Volta implementation check.
- **Reference — [What makes an awesome list](https://github.com/sindresorhus/awesome/blob/main/awesome.md)** — Curation guidance for useful descriptions, scope, and maintenance; the reason this repository explains each resource's relevance instead of listing names alone.
- **Local — [Research notes](docs/RESEARCH_NOTES.md)** — Scope, evidence standards, important version boundaries, and limitations of this snapshot.

This collection prioritizes vendor documentation, upstream repositories, model authors, papers, and first-hand implementation reports. It is deliberately broad, but cannot be an exhaustive index of the web. Moving branches and `latest` documentation can change after the snapshot. Save exact commits, model revisions, package locks, container digests, and benchmark logs when reproducing a result.

## Contributing and license

**This repository is open to contributions.** New resources, working 16 GB recipes, PCIe/SXM comparisons, Windows builds, negative results, numerical checks, and updated compatibility evidence are especially welcome. Submit an issue or pull request using the included templates and follow [CONTRIBUTING.md](CONTRIBUTING.md).

The collection's original text is dedicated to the public domain under [CC0-1.0](LICENSE). Linked software, papers, datasets, model weights, and hardware designs retain their own licenses and terms. Inclusion does not imply affiliation, endorsement, independent benchmark verification, or ongoing upstream support.
