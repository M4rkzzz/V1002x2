#!/usr/bin/env bash
# Example launch template for 4x Tesla V100-SXM2 (2+2 NV6 topology) with 1Cat-vLLM + V1002x2 (v0.6.0 / Tree7 Top-20 v1.3 + Waves 1-12B)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VLLM_BIN="${VLLM_BIN:-vllm}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to your Qwen4-35B-A3B NVFP4 model directory}"
DRAFT_DIR="${DRAFT_DIR:?Set DRAFT_DIR to your Qwen4-35B-A3B DFlash2 draft directory}"
HOST="${HOST:-localhost}"
PORT="${PORT:-8000}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export V1002X2_BUILD_DIR="${V1002X2_BUILD_DIR:-$ROOT_DIR/build}"
OVERLAY_DIR="${V1002X2_OVERLAY_DIR:-$ROOT_DIR/overlay}"
test -f "$OVERLAY_DIR/sitecustomize.py" && test -f "$OVERLAY_DIR/manifest.json" || {
  echo "Generate the overlay with scripts/make_overlay.py first." >&2
  exit 1
}
export V1002X2_OVERLAY_DIR="$OVERLAY_DIR"
export V1002X2_PYTHON_DIR="${V1002X2_PYTHON_DIR:-$ROOT_DIR/python/v1002x2}"
export PYTHONPATH="$OVERLAY_DIR:$V1002X2_PYTHON_DIR:$V1002X2_BUILD_DIR:$ROOT_DIR/python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Core runtime & Waves 1-12B lossless production defaults
export VLLM_V2_CUDAGRAPH_MEM_MIB="${VLLM_V2_CUDAGRAPH_MEM_MIB:-324}"
export V1002X2_HC_LINK="${V1002X2_HC_LINK:-9:4}"
export V1002X2_PIPELINE="${V1002X2_PIPELINE:-32768:8}"
export AR2X2_SMALL_PUSH_BLOCKS="${AR2X2_SMALL_PUSH_BLOCKS:-8}"
export AR2X2_NUMA_STAGING="${AR2X2_NUMA_STAGING:-local}"
export AR2X2_FIXED_PREFILL="${AR2X2_FIXED_PREFILL:-fp16}"
export AR2X2_QSA_FUSE_QG="${AR2X2_QSA_FUSE_QG:-0}"
export RADIANT_COLLECTIVES="${RADIANT_COLLECTIVES:-2}"
export TAGWIRE_PATH="${TAGWIRE_PATH:-5}"
export BROOK_MODE="${BROOK_MODE:-2}"
export W9A="${W9A:-split}"
export W9A_MIRROR="${W9A_MIRROR:-split}"
export W9B="${W9B:-off}"
export W9B_BROOK="${W9B_BROOK:-off}"
export W10_STRIDE="${W10_STRIDE:-1}"
export W10D="${W10D:-on}"
export W12_GATES="${W12_GATES:-1,0,1,0}"
export W12_BANDS="${W12_BANDS:-32,32,48,48}"
export DSH_QSA_ADDRESS="${DSH_QSA_ADDRESS:-1}"
export DSH_QSA_PREFILL_MODE="${DSH_QSA_PREFILL_MODE:-4}"
export AR2X2_ENABLE=1
export AR2X2_HC_FUSE="${AR2X2_HC_FUSE:-0}"
export TREE7_STOCHASTIC_TOPK="${TREE7_STOCHASTIC_TOPK:-1}"
export TREE7_QUALIFY="${TREE7_QUALIFY:-0}"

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
