#!/usr/bin/env bash
# Launch a single-host SGLang-TorchTPU engine (TP=4 on 4 TPU v5p chips) cleanly
# inside a multi-host GKE TPU slice pod by isolating single-host TPU topology env.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/models/Qwen/Qwen4-35B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen4-35B-A3B}"
PORT="${PORT:-8000}"
TP="${TP:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_RUNNING_REQS="${MAX_RUNNING_REQS:-64}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.88}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
PREFIX_CACHING="${PREFIX_CACHING:-0}"
EP_SIZE="${EP_SIZE:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
LOG_FILE="${LOG_FILE:-/dev/shm/logs/sglang_host.log}"
CACHE_SUBDIR="${CACHE_SUBDIR:-default}"

mkdir -p "$(dirname "$LOG_FILE")" "/dev/shm/sglang_cache/${CACHE_SUBDIR}" "/dev/shm/tmp" "/dev/shm/xprof"

# Isolate single-host TPU topology (4 chips, 2x2x1) from GKE slice-wide env
export MEGASCALE_COORDINATOR_ADDRESS=''
export MEGASCALE_NUM_SLICES=''
export MEGASCALE_PORT=''
export MEGASCALE_SLICE_ID=''
export TPU_PROCESS_ADDRESSES=''
export TPU_PROCESS_PORT=''
export TPU_WORKER_HOSTNAMES=''
export TPU_HOST_BOUNDS=1,1,1
export HOST_BOUNDS=1,1,1
export TPU_CHIPS_PER_HOST_BOUNDS=2,2,1
export CHIPS_PER_HOST_BOUNDS=2,2,1
export TPU_TOPOLOGY=2x2x1
unset TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES || true
export TPU_WORKER_ID=0
export TPU_SKIP_MDS_QUERY=1
export XDG_CACHE_HOME="/dev/shm/sglang_cache/${CACHE_SUBDIR}"
export TMPDIR="/dev/shm/tmp"
export SGLANG_TPU_VIT_PRECOMPILE_SIZES=""
export PYTHONUNBUFFERED=1
ulimit -c 0 || true

ARGS=(
  --model-path "$MODEL_PATH"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0
  --port "$PORT"
  --device tpu
  --tp-size "$TP"
  --context-length "$MAX_MODEL_LEN"
  --max-running-requests "$MAX_RUNNING_REQS"
  --mem-fraction-static "$MEM_FRACTION_STATIC"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --trust-remote-code
  --enable-metrics
)

if [[ "$PREFIX_CACHING" == "0" ]]; then
  ARGS+=(--disable-radix-cache)
fi

if [[ "$EP_SIZE" -gt 1 ]]; then
  ARGS+=(--ep-size "$EP_SIZE")
fi

if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=($EXTRA_ARGS)
  ARGS+=("${EXTRA_ARR[@]}")
fi

echo "[launch_sglang_single_host] Starting sglang on $(hostname) port=${PORT} tp=${TP} ep=${EP_SIZE} radix=${PREFIX_CACHING} kv=${KV_CACHE_DTYPE}" | tee "$LOG_FILE"
echo "[launch_sglang_single_host] ARGS: ${ARGS[*]}" | tee -a "$LOG_FILE"
exec python3 -m sglang.launch_server "${ARGS[@]}" >> "$LOG_FILE" 2>&1
