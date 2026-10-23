#!/usr/bin/env bash
# Recorded settings; do not run while the existing server owns port 8080.
set -euo pipefail
CUDA_VISIBLE_DEVICES=0,1,2 \
"${HOME}/tmp/llama.cpp/build-v100/bin/llama-server" -m "${HOME}/tmp/models/Qwen3.8-27B-MTP-Q8_0/Qwen3.8-27B-MTP-Q8_0.gguf" --mmproj "${HOME}/tmp/models/Qwen3.8-27B-MTP-Q8_0/mmproj-Qwen3.8-27B.gguf" --mmproj-offload --mmproj-device CUDA0 --image-max-tokens 4096 --alias qwen3.8-27b-mtp-q8 -ngl 99 -sm layer -ts 1,1,1 -fa on -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 3 -t 8 -tb 8 -b 8192 -ub 1024 -np 3 -c 786432 --fit off --jinja --reasoning on --chat-template-kwargs '{"reasoning_effort":"medium"}' --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 --host 0.0.0.0 --port 8080 -cram 65536
