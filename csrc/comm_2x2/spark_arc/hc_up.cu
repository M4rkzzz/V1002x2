// Exact HC up-projection candidate for the SM70 M=8 verifier.
// One V100 warp owns eight hidden columns across the four HC streams. The
// independent Volta quad pairs all share A and consume distinct B panels.
#include "volta_pipe.cuh"

__device__ __forceinline__ float sigmoid_h(float g) {
  float v, p = -__half2float(__float2half_rn(g)) * 1.4426950408889634f;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(v) : "f"(p));
  return __fdividef(1.0f, 1.0f + v);
}

template <bool Packed, bool Mix, int Window=0>
__global__ void hc_up_m8(const uint4* __restrict__ a, const uint4* __restrict__ b,
                          const half* __restrict__ x, half* __restrict__ out) {
  const int lane = threadIdx.x & 31;
  const int warp = (blockDim.x * blockIdx.x + threadIdx.x) >> 5;
  const int group = (lane >> 2) & 3;
  const int r8 = (lane & 3) | ((lane & 16) >> 2);
  const int base_col = 8 * warp + group * 2048;
  float d[8] = {};
  if constexpr (Window) {
    pipe_mma<32,Window>(d, a+r8*32, b+(base_col+r8)*32);
  } else {
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    uint4 va = a[r8 * 32 + k];
    uint4 vb = b[Packed ? (warp * 32 + k) * 32 + group * 8 + r8
                        : (base_col + r8) * 32 + k];
    mma8(d, va.x, va.y, vb.x, vb.y);
    mma8(d, va.z, va.w, vb.z, vb.w);
  }
  }
#pragma unroll
  for (int e = 0; e < 8; e += 2) {
    const int row = (e & 2) | ((lane & 16) >> 2) | (lane & 1);
    const int col = base_col + (lane & 2) + (e & 4);
    if constexpr (!Mix) {
      *reinterpret_cast<half2*>(out + row * 8192 + col) = __floats2half2_rn(d[e],d[e+1]);
    } else {
      // Preserve the FP16 gate boundary and the four ordered FP32 FMAs.
      const float2 xv = __half22float2(*reinterpret_cast<const half2*>(x + row * 8192 + col));
      float a0 = sigmoid_h(d[e]), a1 = sigmoid_h(d[e+1]);
      float t0 = 0.0f, t1 = 0.0f;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        if (g != 0) {
          t0 = __shfl_up_sync(0xffffffff, t0, 4);
          t1 = __shfl_up_sync(0xffffffff, t1, 4);
        }
        t0 = __fmaf_rn(a0, xv.x, t0);
        t1 = __fmaf_rn(a1, xv.y, t1);
      }
      if (group == 3) {
        *reinterpret_cast<half2*>(out + row * 2048 + col - 3 * 2048) =
            __floats2half2_rn(t0 * 0.25f, t1 * 0.25f);
      }
    }
  }
}

extern "C" void hc_launch(const uint4* a, const uint4* b, const half* x, half* out,
                           cudaStream_t stream, int threads, int variant) {
  const int blocks = 8192 / threads;
  switch (variant) {
    case 0: hc_up_m8<false, false><<<blocks,threads,0,stream>>>(a,b,x,out); break;
    case 1: hc_up_m8<true, false><<<blocks,threads,0,stream>>>(a,b,x,out); break;
    case 2: hc_up_m8<false, true><<<blocks,threads,0,stream>>>(a,b,x,out); break;
    case 3: hc_up_m8<true, true><<<blocks,threads,0,stream>>>(a,b,x,out); break;
    case 4: hc_up_m8<false,true,4><<<blocks,threads,0,stream>>>(a,b,x,out); break;
    case 5: hc_up_m8<false,true,6><<<blocks,threads,0,stream>>>(a,b,x,out); break;
    case 6: hc_up_m8<false,true,8><<<blocks,threads,0,stream>>>(a,b,x,out); break;
    case 7: hc_up_m8<false,true,10><<<blocks,threads,0,stream>>>(a,b,x,out); break;
    case 8: hc_up_m8<false,true,12><<<blocks,threads,0,stream>>>(a,b,x,out); break;
  }
}
