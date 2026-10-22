#!/usr/bin/env bash
# Recorded server settings. Do not run against the already occupied port.
# Resolve physical GPU 2 to its UUID, as used by the observed server.
set -euo pipefail
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" \
OLLAMA_HOST=0.0.0.0:11435 \
OLLAMA_NUM_PARALLEL=1 \
OLLAMA_MAX_LOADED_MODELS=1 \
OLLAMA_CONTEXT_LENGTH=4096 \
ollama serve
