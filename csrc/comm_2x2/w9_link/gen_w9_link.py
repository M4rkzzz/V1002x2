"""Generate the standalone Wave 9 variable-M HC link translation unit (w9_link.cu)."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wire-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    src = args.wire_dir.resolve()
    def read(name: str) -> str:
        return (src / name).read_text(encoding="utf-8")

    s = read("sm70_2x2_ar.cu")
    u = read("small_push.cuh")
    w = read("wave.cuh")
    t = read("tile_link.cuh")

    # Reuse exact Handle2x2 layout and Wave 7 device helpers without linking a second AR stack.
    cu = (
        s[: s.index("static inline size_t int8_g128_wire_bytes")]
        + s[s.index("__global__ void add_fp16_inplace_kernel") : s.index('#include "small_push.cuh"')]
        + u[u.index("__device__ __forceinline__ uint4 small_push_load") : u.index('#include "symmetric_push.cuh"')]
        + s[s.index("static inline void stream_wait_ge") : s.index("static void register_host(")]
        + w[: w.index("// Exact same physical rank ownership")]
        + t[: t.index("// Optional mapped transfers")]
        + """
}
#include "hc_tiles.cpp"
#include "tile_link_var.cuh"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hc_begin_var", &w9::begin);
  m.def("hc_midpoint_var", &w9::next);
  m.def("hc_prefix_var", &w9::prefix);
  m.def("hc_finish_var", &w9::finish);
  m.def("hc_mm512", &w9::mm512);
}
"""
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(cu, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
