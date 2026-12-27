#!/usr/bin/env bash
# Launch a multi-host vLLM-TorchTPU engine (TP=16 across 4 TPU v5p hosts = 16 chips)
# on a Ray cluster running across the 4 pods of LeaderWorkerSet qwen4-vllm-v5p16.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/models/Qwen/Qwen4-35B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen4-35B-A3B}"
PORT="${PORT:-8000}"
TP="${TP:-16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
PREFIX_CACHING="${PREFIX_CACHING:-0}"
ENABLE_EP="${ENABLE_EP:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
LOG_FILE="${LOG_FILE:-/dev/shm/logs/vllm_tp16.log}"
CACHE_SUBDIR="${CACHE_SUBDIR:-tp16_default}"

mkdir -p "$(dirname "$LOG_FILE")" "/dev/shm/vllm_cache/${CACHE_SUBDIR}" "/dev/shm/vllm_tmp" "/dev/shm/xprof"

export TPU_MULTIHOST_BACKEND=ray
export VLLM_HOST_IP="${VLLM_HOST_IP:-$(hostname -i | awk '{print $1}')}"
export TPU_SKIP_MDS_QUERY=1
export VLLM_CACHE_ROOT="/dev/shm/vllm_cache/${CACHE_SUBDIR}"
export XDG_CACHE_HOME="/dev/shm/vllm_cache/${CACHE_SUBDIR}"
export TMPDIR="/dev/shm/vllm_tmp"
export VLLM_ENGINE_READY_TIMEOUT_S=1800
export PYTHONUNBUFFERED=1
ulimit -c 0 || true

ARGS=(
  "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0
  --port "$PORT"
  --distributed-executor-backend ray
  --tensor-parallel-size "$TP"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --trust-remote-code
)

if [[ "$PREFIX_CACHING" == "1" ]]; then
  ARGS+=(--enable-prefix-caching)
else
  ARGS+=(--no-enable-prefix-caching)
fi

if [[ "$ENABLE_EP" == "1" ]]; then
  ARGS+=(--enable-expert-parallel)
fi

if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($EXTRA_ARGS)
  ARGS+=("${EXTRA_ARR[@]}")
fi

echo "[launch_vllm_multihost_ray] Starting TP=${TP} vllm serve on $(hostname) (${VLLM_HOST_IP}) prefix_caching=${PREFIX_CACHING} ep=${ENABLE_EP} kv=${KV_CACHE_DTYPE}" | tee "$LOG_FILE"
echo "[launch_vllm_multihost_ray] ARGS: ${ARGS[*]}" | tee -a "$LOG_FILE"
exec vllm serve "${ARGS[@]}" >> "$LOG_FILE" 2>&1
