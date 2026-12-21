#!/usr/bin/env bash
# Ultra-low-latency Hopper (8x H200 SM90) launcher for GLM-5.3-Flash (320B)
# using SGLang TP=8 + EAGLE k=5 + TileLang DSA + DeepGEMM MoE + Hopper SM90 KDA FP8 PTPC.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/tmp/models/GLM-5.3-Flash}"
SGL_PYTHON="${SGL_PYTHON:-/tmp/sglang-venv/bin/python}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
SPEC_STEPS="${SPEC_STEPS:-5}"
DRAFT_TOKENS="${DRAFT_TOKENS:-6}"
KV_DTYPE="${KV_DTYPE:-fp8_e4m3}"
KDA_PTPC="${KDA_PTPC:-o_proj,qkv_proj,f_a_proj,g_a_proj}"

ulimit -n 65536 || true
export FLASHINFER_DISABLE_VERSION_CHECK=1
export SGLANG_OPT_FUSED_KDA_VERIFY=1
export SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1
if [ -n "$KDA_PTPC" ]; then
  export SGLANG_OPT_GLM53_KDA_PTPC_MODULES="$KDA_PTPC"
fi

exec "$SGL_PYTHON" -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name glm-5.3-flash \
  --host "$HOST" --port "$PORT" \
  --tp-size 8 \
  --dsa-prefill-backend tilelang \
  --dsa-decode-backend tilelang \
  --kv-cache-dtype "$KV_DTYPE" \
  --moe-runner-backend deep_gemm \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 8192 \
  --max-running-requests 128 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps "$SPEC_STEPS" \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens "$DRAFT_TOKENS" \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --trust-remote-code
