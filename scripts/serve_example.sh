#!/usr/bin/env bash
# Example launch template for 4x Tesla V100-SXM2 (2+2 NV6 topology) with 1Cat-vLLM + V1002x2
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VLLM_BIN="${VLLM_BIN:-vllm}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to your Qwen4-35B-A3B NVFP4 model directory}"
DRAFT_DIR="${DRAFT_DIR:?Set DRAFT_DIR to your Qwen4-35B-A3B DFlash2 draft directory}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export V1002X2_BUILD_DIR="${V1002X2_BUILD_DIR:-$ROOT_DIR/build}"
export PYTHONPATH="$ROOT_DIR/python:$V1002X2_BUILD_DIR:${PYTHONPATH:-}"
export AR2X2_ENABLE=1
export AR2X2_HC_FUSE="${AR2X2_HC_FUSE:-0}"

# IMPORTANT: If the first startup triggers cold torch.compile ("saved AOT compiled function"),
# restart once so all 4 ranks hit "Directly load AOT compilation" before benchmarking.
exec "$VLLM_BIN" serve "$MODEL_DIR" \
  --tensor-parallel-size 4 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype int8_per_token_head \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 8 \
  --ple-offload ram \
  --host "$HOST" \
  --port "$PORT" \
  --trust-remote-code \
  --speculative-config "{\"method\":\"dflash\",\"model\":\"$DRAFT_DIR\",\"num_speculative_tokens\":7}" \
  "$@"
