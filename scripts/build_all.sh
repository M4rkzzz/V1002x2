#!/usr/bin/env bash
# Unified Volta (sm_70) CUDA/C++ build script for V1002x2 (Tree7 v2/v1.3 + Waves 2-12B)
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

# 1. 2x2 NVLink2 + PCIe/QPI Communication Engine & Hyperconnection Kernels
build_so hc_down.so "$ROOT_DIR/csrc/comm_2x2/spark_arc/hc_fixed.cu"
build_so hc_up.so "$ROOT_DIR/csrc/comm_2x2/spark_arc/hc_up.cu"
build_so loom.so "$ROOT_DIR/csrc/comm_2x2/spark_arc/loom.cu"
build_so brook.so "$ROOT_DIR/csrc/comm_2x2/brook/brook.cu" -L"$CUDA_HOME/lib64/stubs" -lcuda

# 2. Tree7 v2 + Stochastic Top-K v1.3 Lossless Speculative Verifier
build_so prism.so "$ROOT_DIR/csrc/tree7/prism.cu"
build_so branch.so "$ROOT_DIR/csrc/tree7/branch.cu"
build_so twine.so "$ROOT_DIR/csrc/tree7/twine.cu"
build_so libbranch_v13.so "$ROOT_DIR/csrc/tree7/branch_v13.cu" -Xlinker -z -Xlinker defs
build_so libtree_topk_tp4.so "$ROOT_DIR/csrc/tree7/tree_verify_topk_tp4.cu" -Xlinker -z -Xlinker defs

echo "[V1002x2] Building libtree_qsa.so ..."
"$NVCC" "${COMMON_FLAGS[@]}" -c "$ROOT_DIR/csrc/tree7/tree_qsa/tree_prism.cu" -o "$BUILD_DIR/tree_prism.o"
"$NVCC" "${COMMON_FLAGS[@]}" -c "$ROOT_DIR/csrc/tree7/tree_qsa/tree_index.cu" -o "$BUILD_DIR/tree_index.o"
"$NVCC" "${COMMON_FLAGS[@]}" -shared "$BUILD_DIR/tree_prism.o" "$BUILD_DIR/tree_index.o" -o "$BUILD_DIR/libtree_qsa.so"

# 3. Volta sm_70 MoE & Dense FP16 MMA
build_so front.so "$ROOT_DIR/csrc/moe_sm70/front.cu"
build_so rill.so "$ROOT_DIR/csrc/moe_sm70/rill.cu"
build_so shoal.so "$ROOT_DIR/csrc/moe_sm70/shoal.cu"
build_so libprefill_moe_fast.so "$ROOT_DIR/csrc/moe_sm70/prefill_moe_fast.cu"

# 4. DFlash2 Draft, Layer-1 PLE, Target Head & Embedding Kernels (Waves 2-6)
build_so flow.so "$ROOT_DIR/csrc/dflash2_ple/flow.cu"
build_so ferry.so "$ROOT_DIR/csrc/dflash2_ple/ferry.cu"
build_so current.so "$ROOT_DIR/csrc/dflash2_ple/current.cu"
build_so head.so "$ROOT_DIR/csrc/dflash2_ple/head.cu"
build_so libstep.so "$ROOT_DIR/csrc/dflash2_ple/step.cu"
build_so libisland.so "$ROOT_DIR/csrc/dflash2_ple/island.cu" -L"$CUDA_HOME/lib64/stubs" -lcuda
build_so libdraft_head_post.so "$ROOT_DIR/csrc/dflash2_ple/draft_head_post.cu"
build_so libpredraft_fuse.so "$ROOT_DIR/csrc/dflash2_ple/predraft_fuse.cu"
build_so libtarget_head_post.so "$ROOT_DIR/csrc/dflash2_ple/target_head_post.cu"
build_so libembed_gather_2x2.so "$ROOT_DIR/csrc/dflash2_ple/embed_gather_2x2.cu" -I"$ROOT_DIR/csrc/dflash2_ple"

# 5. Volta sm_70 Prefill QSA & GDN Fused Kernels (Waves 7-12B)
build_so libqsa_u16_pack.so "$ROOT_DIR/csrc/qsa_sm70/qsa_u16_pack.cu"
build_so q17.so "$ROOT_DIR/csrc/qsa_sm70/q17.cu"
build_so libexpand.so "$ROOT_DIR/csrc/qsa_sm70/expand.cu"
build_so expand_tail.so "$ROOT_DIR/csrc/qsa_sm70/expand_tail.cu"
build_so libqsa_topk512_fast.so "$ROOT_DIR/csrc/qsa_sm70/qsa_topk512_fast.cu"
build_so libqsa_fused_score.so "$ROOT_DIR/csrc/qsa_sm70/qsa_fused_score.cu"
build_so libqsa_front_fuse.so "$ROOT_DIR/csrc/qsa_sm70/qsa_front_fuse.cu"

echo "[V1002x2] Building libgdn_conv_post12.so (80 REG / 0 spill) ..."
"$NVCC" "${COMMON_FLAGS[@]}" -DPRODUCT_HALF=1 -DSILU_RECIP=1 -DREVERSE_LOCAL=0 \
  -c "$ROOT_DIR/csrc/gdn_sm70/gdn_conv_post12.cu" -o "$BUILD_DIR/gdn_conv_post12.o" \
  2>&1 | tee "$BUILD_DIR/libgdn_conv_post12.so.build.log"
g++ -shared -fPIC "$BUILD_DIR/gdn_conv_post12.o" \
  -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64" -Wl,-z,defs \
  -o "$BUILD_DIR/libgdn_conv_post12.so"

# 6. Host CPython Extension: ids12 (Wave 12A single-pass int32 token packing)
mapfile -t py_cfg < <("$PYTHON_BIN" - <<'PY'
import sysconfig
print(sysconfig.get_path("include"))
print(sysconfig.get_config_var("EXT_SUFFIX") or ".so")
PY
)
python_inc="${py_cfg[0]}"
suffix="${py_cfg[1]}"
echo "[V1002x2] Building ids12${suffix} ..."
gcc -O3 -shared -fPIC -I"$python_inc" "$ROOT_DIR/csrc/host/ids12.c" -o "$BUILD_DIR/ids12${suffix}"

# 7. Wave 11A Locked-Algorithm cuBLASLt Brook Projections (pair_lt.so)
cublas_dir="$("$PYTHON_BIN" - <<'PY'
from importlib.util import find_spec
from pathlib import Path
spec = find_spec("torch")
if spec:
    cand = Path(spec.origin).parent.parent / "nvidia" / "cublas" / "lib"
    if cand.is_dir():
        print(cand)
PY
)"
cublas_link=(-L"$CUDA_HOME/lib64" -lcublasLt)
if [[ -n "$cublas_dir" ]]; then
  cublas_link=(-L"$cublas_dir" -Xlinker -rpath -Xlinker "$cublas_dir" -l:libcublasLt.so.12)
fi
build_so pair_lt.so "$ROOT_DIR/csrc/comm_2x2/wire_prefill/pair_lt.cu" "${cublas_link[@]}"

# 8. Optional Wave 3 (dispatch.so) + Wave 12B (tiles12.so) Prefill MoE Dispatchers
rm -f -- "$BUILD_DIR/dispatch.so" "$BUILD_DIR/tiles12.so"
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

      echo "[V1002x2] Building tiles12.so (Wave 12B: W13 trim/band 124 REG + W2 band32/48, 0 spill) ..."
      "$NVCC" "${COMMON_FLAGS[@]}" -DGATE12 --maxrregcount=124 -I"$ROOT_DIR/csrc/moe_sm70" \
        -c "$ROOT_DIR/csrc/moe_sm70/tiles12.cu" -o gate12.o 2>&1 | tee tiles12_gate.build.log
      "$NVCC" "${COMMON_FLAGS[@]}" -I"$ROOT_DIR/csrc/moe_sm70" \
        -c "$ROOT_DIR/csrc/moe_sm70/tiles12.cu" -o down12.o 2>&1 | tee tiles12_down.build.log
      g++ -std=c++17 -O3 -shared -fPIC -I. -I"$CUDA_HOME/include" \
        "$ROOT_DIR/csrc/moe_sm70/dispatch12.cpp" gate12.o down12.o \
        -L. -lprefill_moe_fast -Wl,-rpath,'$ORIGIN' \
        -L"$CUDA_HOME/lib64" -lcudart -Wl,-rpath,"$CUDA_HOME/lib64" \
        -L"$CUDA_HOME/lib64/stubs" -lcuda -Wl,-z,defs \
        -o tiles12.so
    )
  else
    echo 'No vllm/_C.abi3.so; using stock prefill.'
  fi
fi

# 9. Optional PyTorch C++ Extensions: sm70_2x2_ar, w9_link, dsh_qsa_next
if [[ "$BUILD_TORCH_EXT" == "1" ]]; then
  mapfile -t cfg < <("$PYTHON_BIN" - <<'PY'
import os
import sysconfig
from pathlib import Path
from importlib.util import find_spec
torch_dir = Path(find_spec('torch').origin).parent
print(torch_dir / 'lib')
print(sysconfig.get_path('include'))
print(sysconfig.get_config_var('EXT_SUFFIX'))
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

  echo "[V1002x2] Building sm70_2x2_ar${suffix} (Wave 7D 9:4 tile link) ..."
  "$NVCC" "${COMMON_FLAGS[@]}" --use_fast_math \
    -DTORCH_EXTENSION_NAME=sm70_2x2_ar -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    "${incs[@]}" -shared \
    "$ROOT_DIR/csrc/comm_2x2/wire_prefill/sm70_2x2_ar.cu" \
    -L"$torch_lib" -Xlinker -rpath -Xlinker "$torch_lib" -L"$CUDA_HOME/lib64/stubs" \
    -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_cuda -ltorch_python -lcuda \
    "${cublas_link[@]}" \
    -o "$BUILD_DIR/sm70_2x2_ar${suffix}" 2>&1 | tee "$BUILD_DIR/sm70_2x2_ar.build.log"

  echo "[V1002x2] Building w9_link${suffix} (Wave 9A variable-M HC link) ..."
  "$PYTHON_BIN" "$ROOT_DIR/csrc/comm_2x2/w9_link/gen_w9_link.py" \
    --wire-dir "$ROOT_DIR/csrc/comm_2x2/wire_prefill" \
    --output "$BUILD_DIR/w9_link.cu"
  "$NVCC" "${COMMON_FLAGS[@]}" \
    -I"$ROOT_DIR/csrc/comm_2x2/w9_link" -I"$ROOT_DIR/csrc/comm_2x2/wire_prefill" \
    -DTORCH_EXTENSION_NAME=w9_link -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    "${incs[@]}" -shared "$BUILD_DIR/w9_link.cu" \
    -L"$torch_lib" -Xlinker -rpath -Xlinker "$torch_lib" -L"$CUDA_HOME/lib64/stubs" \
    -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_cuda -ltorch_python -lcuda \
    "${cublas_link[@]}" \
    -o "$BUILD_DIR/w9_link${suffix}" 2>&1 | tee "$BUILD_DIR/w9_link.build.log"

  echo "[V1002x2] Building dsh_qsa_next${suffix} (Wave 10A strided INT8 QSA prefill) ..."
  "$NVCC" "${COMMON_FLAGS[@]}" \
    -DTORCH_EXTENSION_NAME=dsh_qsa_next -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    "${incs[@]}" -shared \
    "$ROOT_DIR/csrc/qsa_sm70/dsh_qsa_next.cu" \
    -L"$torch_lib" -Xlinker -rpath -Xlinker "$torch_lib" \
    -lc10 -lc10_cuda -ltorch -ltorch_cpu -ltorch_cuda -ltorch_python \
    -o "$BUILD_DIR/dsh_qsa_next${suffix}" 2>&1 | tee "$BUILD_DIR/dsh_qsa_next.build.log"
fi

echo "[V1002x2] Build complete. Artifacts in: $BUILD_DIR"
