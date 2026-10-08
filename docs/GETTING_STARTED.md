# Getting started with a V100

[Back to the resource list](../README.md)

These are conservative setup patterns for Linux x86-64, reviewed against public documentation on **2026-10-08**. They were not executed on a V100 for this repository. Windows, ARM hosts, and specialized community forks need their own package/build combinations.

## 1. Identify the actual machine

Record the GPU count, product name, usable memory, driver, and topology before selecting a model:

```bash
nvidia-smi
nvidia-smi -L
nvidia-smi topo -m
nvidia-smi --query-gpu=name,memory.total,driver_version,pci.bus_id --format=csv
```

All V100 variants are compute capability 7.0. Physical integration still differs: a PCIe card is not an SXM module, and SXM does not establish that every pair has direct NVLink connectivity. Check cooling and the platform's power/connector specifications before sustained load.

If compiling CUDA code, also inspect the selected compiler:

```bash
nvcc --version
nvcc --list-gpu-arch
```

The compiler must support `compute_70`. CUDA 13 cannot generate Volta code; use an appropriate CUDA 12.x toolkit. NVIDIA identifies R580 as the final supporting driver branch. The CUDA number at the top of `nvidia-smi` describes driver capability, not the installed compiler or the libraries bundled in a Python wheel. See [NVIDIA's architecture guidance](https://developer.nvidia.com/blog/navigating-gpu-architecture-support-a-guide-for-nvidia-cuda-developers/).

## 2. Establish a PyTorch baseline

For a general-purpose environment, the [September 2026 PyTorch announcement](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432) gives this final cu126 wheel pairing:

```bash
python3.12 -m venv .venv-v100
source .venv-v100/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.14.0 torchvision==0.29.0 \
  --index-url https://download.pytorch.org/whl/cu126
```

Use a separate environment if an engine requires another version. For example, the published 1Cat-vLLM v1.5.1 environment is pinned to Torch 2.10/cu128 and has additional OS/toolchain requirements. Do not “upgrade” that recipe to this baseline.

Avoid independently replacing cuDNN with its newest release. Current cuDNN support differs from archived Volta-compatible versions. Also check the result of installing a trainer or UI: dependency resolution can replace a previously working Torch wheel.

Run a small operation check, not just an import:

```bash
python - <<'PY'
import torch
import torch.nn.functional as F

print("torch:", torch.__version__)
print("wheel CUDA:", torch.version.cuda)
print("cuDNN:", torch.backends.cudnn.version())
print("compiled architectures:", torch.cuda.get_arch_list())
if not torch.cuda.is_available():
    raise SystemExit("No CUDA device available to this PyTorch installation.")

for index in range(torch.cuda.device_count()):
    device = torch.device(f"cuda:{index}")
    capability = torch.cuda.get_device_capability(index)
    print(index, torch.cuda.get_device_name(index), capability)
    if capability != (7, 0):
        print("  Note: this device is not the SM70 target of this guide.")
    with torch.inference_mode():
        a = torch.randn((256, 256), device=device, dtype=torch.float16)
        y = a @ a.T
        x = torch.randn((1, 3, 32, 32), device=device, dtype=torch.float16)
        w = torch.randn((8, 3, 3, 3), device=device, dtype=torch.float16)
        z = F.conv2d(x, w, padding=1)
        torch.cuda.synchronize(device)
        if not (torch.isfinite(y).all().item() and torch.isfinite(z).all().item()):
            raise SystemExit(f"Non-finite result on GPU {index}")
    print("  FP16 matrix multiplication and convolution completed.")
PY
```

This checks only a small Torch operation path on each visible device. It does not certify model accuracy, attention extensions, multi-GPU collectives, or training stability. `TORCH_CUDA_ARCH_LIST=7.0` is a source-build setting; setting it cannot repair an already-built incompatible wheel.

## 3. Build a conservative llama.cpp server

Prerequisites: Git, CMake, a compatible C++ compiler, and an installed CUDA 12.x toolkit. Follow the [upstream build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) for OS-specific dependencies.

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git rev-parse HEAD
```

Select a reviewed release/commit before building, and retain that identifier. The following illustrates a CUDA **12.8** installation at a conventional path; change the compiler path to match the compatible toolkit actually installed. A source recipe is not a claim that every future branch tip works.

```bash
cmake -S . -B build-v100 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build-v100 --config Release -j 4 \
  --target llama-server llama-bench
```

Start with a supported 7–8B Q4 GGUF. Replace the example model path with your downloaded file, including its exact quantization and revision in your notes:

```bash
CUDA_VISIBLE_DEVICES=0 ./build-v100/bin/llama-server \
  --model /absolute/path/model.gguf \
  --gpu-layers all \
  --ctx-size 4096 \
  --flash-attn off \
  --host 127.0.0.1 \
  --port 8080
```

Check the log for CUDA detection and actual layer placement. Start a real request and verify meaningful output. The server binds to the local host in this example; exposing it to a network requires your normal authentication and service configuration.

Flash attention is disabled here to reduce the initial set of kernel dependencies. It can be enabled and benchmarked later if the exact llama.cpp/model combination supports Volta correctly. Do not install the unrelated upstream `flash-attn` Python package to enable llama.cpp's implementation.

Do not force `GGML_CUDA_FORCE_MMQ` by habit. On V100 its lower workspace demand can trade off against performance, especially at larger batches. Compare both settings with the same model and workload.

### Two GPUs

If the model needs both cards, an initial layer-sharding example is:

```bash
CUDA_VISIBLE_DEVICES=0,1 ./build-v100/bin/llama-server \
  --model /absolute/path/model.gguf \
  --gpu-layers all \
  --split-mode layer \
  --tensor-split 1,1 \
  --ctx-size 4096 \
  --flash-attn off \
  --host 127.0.0.1 \
  --port 8080
```

`--tensor-split` controls distribution in this layer-split example despite its name. Equal ratios assume comparable usable memory; mixed 16/32 GB cards may need an uneven ratio and further adjustment. Read the selected release's [server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md), since placement and available split modes evolve.

This combines capacity through explicit model placement. It does not make one contiguous allocation spanning both cards. Measure performance before assuming tensor parallelism will be faster.

### A vision-language model

Select a model supported by the [multimodal guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md), download its matching language GGUF and projector, and add:

```text
--mmproj /absolute/path/matching-mmproj.gguf
```

Begin with one image and conservative resolution. If the selected implementation supports it, `--no-mmproj-offload` can move the projector's work to the CPU to conserve VRAM, at a performance cost. Test actual image questions: text-only generation does not exercise the vision path.

## 4. Set conservative Transformers and training options

For a supported model, start with FP16 and explicit eager attention. A common loading pattern is:

```python
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    revision=model_revision,
    dtype=torch.float16,
    attn_implementation="eager",
    device_map="auto",
)
```

This is a configuration sketch: define the model ID/revision and imports for your application, and choose the correct model class for VLMs or other architectures. Pin the Transformers release too; older releases may call the dtype argument `torch_dtype`. `device_map="auto"` may offload layers to CPU and does not imply fast tensor parallelism.

For bitsandbytes 4-bit loading, the important distinction is:

```python
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
```

Use a bitsandbytes wheel containing the correct architecture for your OS. Add the configuration to a supported model's loader; it is not a universal converter for every model format. Consult the [quantization guide](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes).

For adapter training, use the selected trainer's equivalents of FP16 enabled, BF16 disabled, gradient checkpointing, microbatch 1, and a short initial sequence length. Use loss scaling when appropriate. These are starting settings, not a guarantee that the model fits or remains numerically stable. Validate the loss and a held-out task before increasing sequence length or enabling custom kernels.

## 5. Preserve the working environment

Record the driver, toolkit, package versions, engine commit, model revision, quantization, configuration, and launch command. Save a dependency lock or package inventory; for Python, this provides a useful starting record:

```bash
python -m pip freeze > environment.txt
```

Keep custom serving forks in separate environments. Test a candidate upgrade before replacing the working installation. Use the [benchmark template](../benchmarks/TEMPLATE.md) to capture results and the [README's compatibility reports](../README.md#compatibility-reports-and-common-traps) to investigate known failure patterns.
