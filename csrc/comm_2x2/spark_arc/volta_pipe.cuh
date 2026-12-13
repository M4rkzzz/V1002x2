#pragma once
#include "volta_mma.cuh"

// One SM70 warp has four independent sets of HMMA accumulators, but the
// 8-row checkpoint has only 152-256 warps per projection. Keep a rolling
// window of global loads outstanding instead of waiting for every other K step.
__device__ __forceinline__ uint4 read4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
  return v;
}

template<int Steps, int Window>
__device__ __forceinline__ void pipe_mma(float (&d)[8], const uint4* a, const uint4* b) {
  static_assert(Window <= Steps);
  uint4 ax[Window], bw[Window];
#pragma unroll
  for (int k=0; k<Window; ++k) {
    bw[k]=read4(b+k);
    ax[k]=read4(a+k);
  }
  // A real loop-carried dependency keeps PTXAS from collapsing a fully
  // unrolled preload back into a two-register ping-pong (verified in SASS).
  constexpr int Refill = (Steps-Window)/Window;
#pragma unroll 1
  for (int tile=0; tile<Refill; ++tile) {
#pragma unroll
    for (int j=0; j<Window; ++j) {
      const uint4 va=ax[j], vb=bw[j];
      bw[j]=read4(b+(tile+1)*Window+j);
      ax[j]=read4(a+(tile+1)*Window+j);
      mma8(d,va.x,va.y,vb.x,vb.y);
      mma8(d,va.z,va.w,vb.z,vb.w);
    }
  }
#pragma unroll
  for (int j=0; j<Window; ++j) {
    const uint4 va=ax[j], vb=bw[j];
    mma8(d,va.x,va.y,vb.x,vb.y);
    mma8(d,va.z,va.w,vb.z,vb.w);
  }
#pragma unroll
  for (int k=(Refill+1)*Window; k<Steps; ++k) {
    const uint4 va=read4(a+k), vb=read4(b+k);
    mma8(d,va.x,va.y,vb.x,vb.y);
    mma8(d,va.z,va.w,vb.z,vb.w);
  }
}
