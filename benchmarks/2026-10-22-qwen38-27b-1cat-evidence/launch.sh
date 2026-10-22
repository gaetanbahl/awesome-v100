#!/usr/bin/env bash
# Recorded configuration only. Do not run while the existing server owns port 8100.
set -euo pipefail
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 NCCL_P2P_DISABLE=1 \
vllm serve QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 --served-model-name qwen3.8-27b-1cat --dtype half --tensor-parallel-size 2 --attention-backend FLASH_ATTN_V100 --kv-cache-dtype fp8_e4m3 --max-model-len 262144 --max-num-seqs 1 --max-num-batched-tokens 8192 --block-size 2048 --mamba-block-size 8192 --gpu-memory-utilization 0.90 --enable-prefix-caching --mamba-cache-mode align --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder --default-chat-template-kwargs '{"enable_thinking":true,"reasoning_effort":"medium"}' --host 0.0.0.0 --port 8100 --disable-custom-all-reduce --prefix-cache-retention-interval 0 --no-async-scheduling --speculative-config '{"method":"dflash","model":"incoai/Qwen3.8-27B-DFlash2","kv_cache_dtype":"auto"}' --kv-transfer-config '{
  "kv_connector": "OffloadingConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "spec_name": "CPUOffloadingSpec",
    "cpu_bytes_to_use": 34359738368,
    "eviction_policy": "lru"
  }
}'
