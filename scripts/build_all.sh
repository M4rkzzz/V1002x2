#!/usr/bin/env bash
# Unified Volta (sm_70) CUDA build script for V1002x2 (Tree7 v2 + Wave 2)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${V1002X2_BUILD_DIR:-$ROOT_DIR/build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BUILD_TORCH_EXT="${BUILD_TORCH_EXT:-1}"

mkdir -p "$BUILD_DIR"

COMMON_FLAGS=(-std=c++17 -O3 -arch=sm_70 -Xptxas=-v --cudart shared -Xcompiler -fPIC)

build_so() {
  local name="$1"
  shift
  echo "[V1002x2] Building $name ..."
  "$NVCC" "${COMMON_FLAGS[@]}" -shared "$@" -o "$BUILD_DIR/$name" 2>&1 | tee "$BUILD_DIR/${name}.build.log"
}

# 1. 2x2 NVLink2 + PCIe/QPI Communication Engine
build_so "loom.so" "$ROOT_DIR/csrc/comm_2x2/spark_arc/loom.cu"
build_so "brook.so" "$ROOT_DIR/csrc/comm_2x2/brook/brook.cu" -L"$CUDA_HOME/lib64/stubs" -lcuda

# 2. Tree7 v2 + Wave 2 Lossless Speculative Verifier
build_so "branch.so" "$ROOT_DIR/csrc/tree7/branch.cu"
build_so "twine.so" "$ROOT_DIR/csrc/tree7/twine.cu"

echo "[V1002x2] Building libtree_qsa.so ..."
"$NVCC" "${COMMON_FLAGS[@]}" --use_fast_math -c "$ROOT_DIR/csrc/tree7/tree_qsa/tree_prism.cu" -o "$BUILD_DIR/tree_prism.o"
"$NVCC" "${COMMON_FLAGS[@]}" -c "$ROOT_DIR/csrc/tree7/tree_qsa/tree_index.cu" -o "$BUILD_DIR/tree_index.o"
"$NVCC" "${COMMON_FLAGS[@]}" -shared "$BUILD_DIR/tree_prism.o" "$BUILD_DIR/tree_index.o" -o "$BUILD_DIR/libtree_qsa.so"

# 3. Volta sm_70 MoE & Dense FP16 MMA
build_so "front.so" "$ROOT_DIR/csrc/moe_sm70/front.cu"
build_so "rill.so" "$ROOT_DIR/csrc/moe_sm70/rill.cu"
build_so "shoal.so" "$ROOT_DIR/csrc/moe_sm70/shoal.cu"
build_so "libprefill_moe_fast.so" "$ROOT_DIR/csrc/moe_sm70/prefill_moe_fast.cu"

# 4. DFlash2 Draft, Layer-1 PLE & Wave 2 Kernels
build_so "flow.so" "$ROOT_DIR/csrc/dflash2_ple/flow.cu"
build_so "ferry.so" "$ROOT_DIR/csrc/dflash2_ple/ferry.cu"
build_so "current.so" "$ROOT_DIR/csrc/dflash2_ple/current.cu"
build_so "head.so" "$ROOT_DIR/csrc/dflash2_ple/head.cu"
build_so "libstep.so" "$ROOT_DIR/csrc/dflash2_ple/step.cu"

# 5. Optional PyTorch C++ extension: sm70_2x2_ar (2+2 NUMA-pinned Prefill AllReduce)
if [[ "$BUILD_TORCH_EXT" == "1" ]]; then
  echo "[V1002x2] Building sm70_2x2_ar PyTorch extension ..."
  mapfile -t cfg < <("$PYTHON_BIN" - <<'PY'
import sysconfig
from pathlib import Path
import torch
from torch.utils.cpp_extension import include_paths

print(Path(torch.__file__).parent / "lib")
print(sysconfig.get_path("include"))
print(sysconfig.get_config_var("EXT_SUFFIX"))
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
for path in include_paths():
    print(path)
PY
)
  torch_lib="${cfg[0]}"
  python_inc="${cfg[1]}"
  suffix="${cfg[2]}"
  abi="${cfg[3]}"
  incs=("-I$python_inc")
  for dir in "${cfg[@]:4}"; do incs+=("-I$dir"); done

  "$NVCC" -O3 -std=c++17 -arch=sm_70 -Xptxas=-v --use_fast_math \
    -DTORCH_EXTENSION_NAME=sm70_2x2_ar -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    "${incs[@]}" -Xcompiler -fPIC -shared \
    "$ROOT_DIR/csrc/comm_2x2/wire_prefill/sm70_2x2_ar.cu" \
    -L"$torch_lib" -Xlinker -rpath,"$torch_lib" \
    -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_cuda -ltorch_python -lcuda \
    -L"$torch_lib/../../nvidia/cublas/lib" -l:libcublasLt.so.12 \
    -o "$BUILD_DIR/sm70_2x2_ar${suffix}"
fi

echo "[V1002x2] Build complete. Artifacts in: $BUILD_DIR"
