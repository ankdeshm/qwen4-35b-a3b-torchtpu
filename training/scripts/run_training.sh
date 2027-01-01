#!/usr/bin/env bash
# Launch Qwen4-35B-A3B TorchTitan training on multi-host Cloud TPU (e.g., TPU v7x-8: 2 hosts x 8 TCs).
set -euo pipefail

CONFIG_NAME="${1:?usage: run_training.sh <config_name> [steps] [xprof_dir]}"
STEPS="${2:-20}"
XPROF_DIR="${3:-}"

TORCHTITAN_DIR="${TORCHTITAN_DIR:?Set TORCHTITAN_DIR to your patched TorchTitan checkout}"
MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR to worker 0 hostname or IP}"
MASTER_PORT="${MASTER_PORT:-29510}"
NNODES="${NNODES:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
NODE_RANK="${TPU_WORKER_ID:-0}"

export PYTHONPATH="${TORCHTITAN_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "${TORCHTITAN_DIR}"

EXTRA_ARGS=()
if [ -n "${XPROF_DIR}" ]; then
  rm -rf "${XPROF_DIR}"
  mkdir -p "${XPROF_DIR}"
  EXTRA_ARGS+=(--profiler.enable_profiling --profiler.profile_freq=8 --dump_folder="${XPROF_DIR}")
fi

exec torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --rdzv_backend=static \
  --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
  --node_rank="${NODE_RANK}" \
  -m torchtitan.experiments.tpu.train \
  --module=torchtitan.experiments.tpu.qwen4 \
  --config="${CONFIG_NAME}" \
  --training.steps="${STEPS}" \
  "${EXTRA_ARGS[@]}"
