#!/usr/bin/env bash
# Unified Volta (sm_70) CUDA build script for V1002x2 (Tree7 v2 + Waves 2-5)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${V1002X2_BUILD_DIR:-$ROOT_DIR/build}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
BUILD_TORCH_EXT="${BUILD_TORCH_EXT:-1}"

mkdir -p "$BUILD_DIR"
BUILD_DIR="$(cd "$BUILD_DIR" && pwd)"
"$PYTHON_BIN" "$ROOT_DIR/scripts/gen_tree7_table.py" --output "$BUILD_DIR/table.u8"

COMMON_FLAGS=(-std=c++17 -O3 -arch=sm_70 -Xptxas=-v --cudart shared -Xcompiler -fPIC)

build_so() {
  local name="$1"
  shift
  echo "[V1002x2] Building $name ..."
  "$NVCC" "${COMMON_FLAGS[@]}" -shared "$@" -o "$BUILD_DIR/$name" 2>&1 | tee "$BUILD_DIR/${name}.build.log"
}

build_so hc_down.so "$ROOT_DIR/csrc/comm_2x2/spark_arc/hc_fixed.cu"
build_so hc_up.so "$ROOT_DIR/csrc/comm_2x2/spark_arc/hc_up.cu"
build_so prism.so "$ROOT_DIR/csrc/tree7/prism.cu"
build_so libisland.so "$ROOT_DIR/csrc/dflash2_ple/island.cu" -L"$CUDA_HOME/lib64/stubs" -lcuda
build_so libdraft_head_post.so "$ROOT_DIR/csrc/dflash2_ple/draft_head_post.cu"
build_so libpredraft_fuse.so "$ROOT_DIR/csrc/dflash2_ple/predraft_fuse.cu"

# 1. 2x2 NVLink2 + PCIe/QPI Communication Engine
build_so "loom.so" "$ROOT_DIR/csrc/comm_2x2/spark_arc/loom.cu"
build_so "brook.so" "$ROOT_DIR/csrc/comm_2x2/brook/brook.cu" -L"$CUDA_HOME/lib64/stubs" -lcuda

# 2. Tree7 v2 + Wave 2 Lossless Speculative Verifier
build_so "branch.so" "$ROOT_DIR/csrc/tree7/branch.cu"
build_so "twine.so" "$ROOT_DIR/csrc/tree7/twine.cu"

echo "[V1002x2] Building libtree_qsa.so ..."
"$NVCC" "${COMMON_FLAGS[@]}" -c "$ROOT_DIR/csrc/tree7/tree_qsa/tree_prism.cu" -o "$BUILD_DIR/tree_prism.o"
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

# Invalidate the optional output before reconfiguring an existing build.
rm -f -- "$BUILD_DIR/dispatch.so"
# Optional stock prefill kernels, from this installation only.
if [[ "${BUILD_W3_DISPATCH:-1}" == 1 ]]; then
  core=$("$PYTHON_BIN" - <<'PY'
from importlib.util import find_spec
from pathlib import Path
spec = find_spec('vllm')
if spec:
    core = Path(spec.origin).with_name('_C.abi3.so')
    if core.is_file():
        print(core)
PY
)
  if [[ -n "$core" ]]; then
    (
      cd "$BUILD_DIR"
      cubin=_C.abi3.40.sm_70.cubin
      rm -f -- "$cubin"
      "$CUDA_HOME/bin/cuobjdump" --extract-elf .40.sm_70.cubin "$core"
      "$CUDA_HOME/bin/cuobjdump" --dump-elf-symbols "$cubin" > symbols.txt
      "$PYTHON_BIN" - <<'PY'
from pathlib import Path
names = [line.split()[-1] for line in Path('symbols.txt').read_text().splitlines() if 'STO_ENTRY' in line]
keys = {'HIST_I32':'hist_kernelIiE', 'HIST_I64':'hist_kernelIlE',
        'SCATTER_I32':'scatter_kernelIiE', 'SCATTER_I64':'scatter_kernelIlE',
        'SCHEDULE':'scan_schedule_kernelE', 'REDUCE':'reduce_topk_f16_kernelE'}
with Path('symbols.h').open('w') as out:
    for macro, suffix in keys.items():
        symbol, = [n for n in names if 'qpn_pf_' + suffix in n]
        print(f'#define PF_SYM_{macro} "{symbol}"', file=out)
PY
      build_so dispatch.so "$ROOT_DIR/csrc/moe_sm70/dispatch.cpp" -I. -L. -lprefill_moe_fast -L"$CUDA_HOME/lib64/stubs" -lcuda -Xlinker -rpath -Xlinker '$ORIGIN'
    )
  else
    echo 'No vllm/_C.abi3.so; using stock prefill.'
  fi
fi

# 5. Optional PyTorch C++ extension: sm70_2x2_ar (2+2 NUMA-pinned Prefill AllReduce)
if [[ "$BUILD_TORCH_EXT" == "1" ]]; then
  echo "[V1002x2] Building sm70_2x2_ar PyTorch extension ..."
  mapfile -t cfg < <("$PYTHON_BIN" - <<'PY'
import os
import sysconfig
from pathlib import Path
from importlib.util import find_spec
torch_dir = Path(find_spec('torch').origin).parent
print(torch_dir / 'lib')
print(sysconfig.get_path('include'))
print(sysconfig.get_config_var('EXT_SUFFIX'))
# The supported PyTorch cu128 wheel uses the C++11 ABI.
print(int(os.environ.get("TORCH_CXX11_ABI", "1")))
print(torch_dir / 'include')
print(torch_dir / 'include/torch/csrc/api/include')
PY
)
  torch_lib="${cfg[0]}"
  python_inc="${cfg[1]}"
  suffix="${cfg[2]}"
  abi="${cfg[3]}"
  incs=("-I$python_inc")
  for dir in "${cfg[@]:4}"; do incs+=("-I$dir"); done

  "$NVCC" "${COMMON_FLAGS[@]}" \
    -DTORCH_EXTENSION_NAME=sm70_2x2_ar -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    "${incs[@]}" -shared \
    "$ROOT_DIR/csrc/comm_2x2/wire_prefill/sm70_2x2_ar.cu" \
    -L"$torch_lib" -Xlinker -rpath -Xlinker "$torch_lib" -L"$CUDA_HOME/lib64/stubs" \
    -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_cuda -ltorch_python -lcuda \
    -L"$torch_lib/../../nvidia/cublas/lib" -lcublasLt \
    -o "$BUILD_DIR/sm70_2x2_ar${suffix}"
fi

echo "[V1002x2] Build complete. Artifacts in: $BUILD_DIR"
