#!/usr/bin/env bash
# Fireworks-parity Multi-Tenant Customer LoRA launcher on 8x H200 SM90 for GLM-5.3-Flash
# using SGLang + ChunkedSGMV (`csgmv`) + async H2D overlap loading + host/device LRU pool.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/tmp/models/GLM-5.3-Flash}"
SGL_PYTHON="${SGL_PYTHON:-/tmp/sglang-venv/bin/python}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
MAX_LORA_RANK="${MAX_LORA_RANK:-64}"
# max-device-loras includes 1 slot reserved for base-model requests (17 = 16 LoRAs + base)
MAX_HOST_LORAS="${MAX_HOST_LORAS:-34}"
MAX_DEVICE_LORAS="${MAX_DEVICE_LORAS:-17}"
LORA_BACKEND="${LORA_BACKEND:-csgmv}"
KV_DTYPE="${KV_DTYPE:-fp8_e4m3}"

ulimit -n 65536 || true
export FLASHINFER_DISABLE_VERSION_CHECK=1
export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1
export SGLANG_LORA_SKIP_ROUTED_MOE=1

exec "$SGL_PYTHON" -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name glm-5.3-flash \
  --host "$HOST" --port "$PORT" \
  --tp-size 8 \
  --dsa-prefill-backend tilelang \
  --dsa-decode-backend tilelang \
  --kv-cache-dtype "$KV_DTYPE" \
  --moe-runner-backend deep_gemm \
  --mem-fraction-static 0.82 \
  --enable-lora \
  --admin-api-key "${ADMIN_API_KEY:-change-me-lora-admin}" \
  --lora-backend "$LORA_BACKEND" \
  --max-lora-chunk-size 64 \
  --max-lora-rank "$MAX_LORA_RANK" \
  --max-host-loras "$MAX_HOST_LORAS" \
  --max-device-loras "$MAX_DEVICE_LORAS" \
  --device-lora-eviction-policy lru \
  --enable-lora-overlap-loading \
  --lora-target-modules q_proj k_proj v_proj o_proj q_a_proj kv_a_proj_with_mqa q_b_proj kv_b_proj gate_proj up_proj down_proj \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --trust-remote-code
