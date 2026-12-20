#!/usr/bin/env bash
# Winning high-throughput Hopper (8x H200 SM90) launcher for GLM-5.3-Flash (320B).
# Verified 8/8 correctness (incl. 88K uncached needle in 5.72s) and 50,011 tok/s (6,251 tok/s/GPU).
#
# Prerequisites:
#   python3 patches/apply_glm53_flash_sm90_fused_kda.py
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/tmp/models/GLM-5.3-Flash}"
VLLM_BIN="${VLLM_BIN:-vllm}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MTP_TOKENS="${MTP_TOKENS:-1}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-384}"
MAX_CG="${MAX_CG:-1024}"
API_SERVERS="${API_SERVERS:-8}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.94}"
MAMBA_DTYPE="${MAMBA_DTYPE:-bfloat16}"

ulimit -n 65536 || true
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
export FLASHINFER_DISABLE_VERSION_CHECK=1

EXTRA_ARGS=()
if [ "$MTP_TOKENS" -gt 0 ]; then
  EXTRA_ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${MTP_TOKENS}}")
fi

exec "$VLLM_BIN" serve "$MODEL_PATH" \
  --served-model-name glm-5.3-flash \
  --host "$HOST" --port "$PORT" \
  --data-parallel-size 8 \
  --enable-expert-parallel \
  --moe-backend deep_gemm_mega_moe \
  --language-model-only \
  --api-server-count "$API_SERVERS" \
  --kv-cache-dtype fp8 \
  --mamba-ssm-cache-dtype "$MAMBA_DTYPE" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len 202752 \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --enable-prefix-caching \
  --enable-prompt-tokens-details \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --compilation-config "{\"max_cudagraph_capture_size\": ${MAX_CG}}" \
  --additional-config '{"kda_decode_backend": "flashinfer", "kda_prefill_conv": "planar"}' \
  --trust-remote-code \
  "${EXTRA_ARGS[@]}"
