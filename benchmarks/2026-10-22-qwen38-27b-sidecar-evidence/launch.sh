#!/usr/bin/env bash
# Observed configuration; do not run while the existing server owns port 8101.
set -euo pipefail
OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
vllm serve QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 --served-model-name qwen3.8-27b-sidecar --dtype half --tensor-parallel-size 1 --attention-backend FLASH_ATTN_V100 --kv-cache-dtype fp8_e4m3 --max-model-len 65536 --max-num-seqs 2 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.81 --enable-prefix-caching --mamba-cache-mode align --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --default-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"low"}' --host 0.0.0.0 --port 8101 --no-async-scheduling --prefix-cache-retention-interval 0 --kv-transfer-config '{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "spec_name": "CPUOffloadingSpec",
    "cpu_bytes_to_use": 17179869184,
    "eviction_policy": "lru"
  }
}'
