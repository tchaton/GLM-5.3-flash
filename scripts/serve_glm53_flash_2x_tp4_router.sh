#!/usr/bin/env bash
# Fault-isolated 2x vLLM TP=4 + sglang-router (cache_aware) launcher on 8x H200 SM90
# for GLM-5.3-Flash with custom Hopper SM90 CuTeDSL packed_fused_kda_decode + TMA planar conv1d.
# Verified 8/8 correctness (3.30s on 88K uncached needle), 401 tok/s @ C=1, 18,463 tok/s @ C=512.
#
# Prerequisites:
#   python3 patches/apply_glm53_flash_sm90_fused_kda.py
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/tmp/models/GLM-5.3-Flash}"
VLLM_BIN="${VLLM_BIN:-vllm}"
ROUTER_BIN="${ROUTER_BIN:-sglang-router}"
PORT0="${PORT0:-8100}"
PORT1="${PORT1:-8101}"
ROUTER_PORT="${ROUTER_PORT:-8000}"
MTP_TOKENS="${MTP_TOKENS:-3}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
MAX_CG="${MAX_CG:-1024}"
LOG_DIR="${LOG_DIR:-/var/tmp/glm53-flash-logs}"

mkdir -p "$LOG_DIR"
ulimit -n 65536 || true
export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1800}"
export FLASHINFER_DISABLE_VERSION_CHECK=1

EXTRA_ARGS=()
if [ "$MTP_TOKENS" -gt 0 ]; then
  EXTRA_ARGS+=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${MTP_TOKENS}}")
fi

launch_replica() {
  local gpus="$1"
  local port="$2"
  local log="$3"
  CUDA_VISIBLE_DEVICES="$gpus" \
  "$VLLM_BIN" serve "$MODEL_PATH" \
    --served-model-name glm-5.3-flash \
    --host 127.0.0.1 --port "$port" \
    --tensor-parallel-size 4 \
    --language-model-only \
    --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.92 \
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
    "${EXTRA_ARGS[@]}" \
    > "$log" 2>&1 < /dev/null &
  echo $!
}

PID0=$(launch_replica "0,1,2,3" "$PORT0" "$LOG_DIR/vllm_rep0.log")
PID1=$(launch_replica "4,5,6,7" "$PORT1" "$LOG_DIR/vllm_rep1.log")
echo "Launched rep0 PID=$PID0 (:$PORT0) and rep1 PID=$PID1 (:$PORT1)"

for p in "$PORT0" "$PORT1"; do
  for i in $(seq 1 360); do
    if curl -sf "http://127.0.0.1:${p}/v1/models" >/dev/null 2>&1; then
      echo "Replica :$p READY!"
      break
    fi
    sleep 2
  done
done

exec "$ROUTER_BIN" launch \
  --worker-urls "http://127.0.0.1:${PORT0}" "http://127.0.0.1:${PORT1}" \
  --policy cache_aware \
  --balance-abs-threshold 6 \
  --balance-rel-threshold 1.01 \
  --host 127.0.0.1 --port "$ROUTER_PORT"
