#!/usr/bin/env bash
# Launch a single-host vLLM-TorchTPU engine (TP=4 on 4 TPU v5p chips) cleanly
# inside a multi-host GKE TPU slice pod by isolating single-host TPU topology env.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/models/Qwen/Qwen4-35B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen/Qwen4-35B-A3B}"
PORT="${PORT:-8000}"
TP="${TP:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
PREFIX_CACHING="${PREFIX_CACHING:-0}"
ENABLE_EP="${ENABLE_EP:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
ENABLE_XPROF="${ENABLE_XPROF:-0}"
XPROF_DIR="${XPROF_DIR:-/dev/shm/xprof/run}"
LOG_FILE="${LOG_FILE:-/dev/shm/logs/vllm_host.log}"
CACHE_SUBDIR="${CACHE_SUBDIR:-default}"

mkdir -p "$(dirname "$LOG_FILE")" "/dev/shm/vllm_cache/${CACHE_SUBDIR}" "/dev/shm/vllm_tmp" "$XPROF_DIR"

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
  --tensor-parallel-size "$TP"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --safetensors-load-strategy prefetch
  --trust-remote-code
)

if [[ "$ENABLE_XPROF" == "1" ]]; then
  export PYTHON_TRACER_LEVEL=0
  export USE_PHASED_PROFILER=true
  export VLLM_TORCH_PROFILER_DIR="$XPROF_DIR"
  export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:+$LIBTPU_INIT_ARGS }--xla_xprof_register_llo_debug_info=true"
  ARGS+=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"${XPROF_DIR}\", \"max_iterations\": 5, \"ignore_frontend\": true}")
fi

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

echo "[launch_vllm_single_host] Starting vllm serve on $(hostname) port=${PORT} tp=${TP} prefix_caching=${PREFIX_CACHING} ep=${ENABLE_EP} kv=${KV_CACHE_DTYPE}" | tee "$LOG_FILE"
echo "[launch_vllm_single_host] ARGS: ${ARGS[*]}" | tee -a "$LOG_FILE"
exec vllm serve "${ARGS[@]}" >> "$LOG_FILE" 2>&1
