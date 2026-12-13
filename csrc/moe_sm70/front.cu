// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Checkpoint-FP16 Qwen3.8 TP4 GDN/QSA/MoE batch projections for SM70.
// Modified for exact TP2x2 router arithmetic, fixed M=8, separate transport.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define GDN_MMA(C, A0, A1, B0, B1)                                  \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ unsigned rsp_key(half h, int id) {
  unsigned b = __half_as_ushort(h);
  if ((b & 0x7fff) == 0) b = 0;
  unsigned ordered = (b & 0x8000) ? (~b & 0xffff) : (b ^ 0x8000);
  return (ordered << 9) | (511 - id);
}
__device__ __forceinline__ unsigned rsp_warp_max(unsigned value) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    value = max(value, __shfl_xor_sync(0xffffffffu, value, d));
  return value;
}
__device__ __forceinline__ float rsp_warp_sum(float value) {
#pragma unroll
  for (int d = 16; d; d >>= 1) value += __shfl_xor_sync(0xffffffffu, value, d);
  return value;
}
__device__ __forceinline__ float rsp_unpack(unsigned packed) {
  const unsigned ordered = packed >> 9;
  return __half2float(__ushort_as_half(
      (ordered & 0x8000) ? (ordered ^ 0x8000) : (~ordered & 0xffff)));
}
__device__ __forceinline__ void rsp_cswap_desc(unsigned& a, unsigned& b) {
  const unsigned hi = max(a, b);
  const unsigned lo = min(a, b);
  a = hi;
  b = lo;
}
__device__ __forceinline__ uint4 rsp_ldcg_u4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ float4 rsp_ldcg_f4(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p));
  return v;
}
__device__ __forceinline__ void rsp_stcg_f32(float* p, float v) {
  asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ int rsp_atom_add_acq_rel(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "r"(v)
               : "memory");
  return r;
}
__device__ __forceinline__ unsigned rsp_bitonic_step(unsigned val, int lane,
                                                     int j, bool asc) {
  const unsigned other = __shfl_xor_sync(0xffffffffu, val, j);
  const bool take_lo = ((lane & j) == 0) == asc;
  return take_lo ? min(val, other) : max(val, other);
}
__device__ __forceinline__ unsigned rsp_warp_sort32_desc(unsigned val,
                                                         int lane) {
  val = rsp_bitonic_step(val, lane, 1, (lane & 2) != 0);
  val = rsp_bitonic_step(val, lane, 2, (lane & 4) != 0);
  val = rsp_bitonic_step(val, lane, 1, (lane & 4) != 0);
  val = rsp_bitonic_step(val, lane, 4, (lane & 8) != 0);
  val = rsp_bitonic_step(val, lane, 2, (lane & 8) != 0);
  val = rsp_bitonic_step(val, lane, 1, (lane & 8) != 0);
  val = rsp_bitonic_step(val, lane, 8, (lane & 16) != 0);
  val = rsp_bitonic_step(val, lane, 4, (lane & 16) != 0);
  val = rsp_bitonic_step(val, lane, 2, (lane & 16) != 0);
  val = rsp_bitonic_step(val, lane, 1, (lane & 16) != 0);
  val = rsp_bitonic_step(val, lane, 16, false);
  val = rsp_bitonic_step(val, lane, 8, false);
  val = rsp_bitonic_step(val, lane, 4, false);
  val = rsp_bitonic_step(val, lane, 2, false);
  val = rsp_bitonic_step(val, lane, 1, false);
  return val;
}
__device__ __forceinline__ unsigned rsp_top8_bitonic_exact(unsigned k[8],
                                                           int lane,
                                                           float& largest) {
  unsigned m0 = max(max(max(k[0], k[1]), max(k[2], k[3])),
                    max(max(k[4], k[5]), max(k[6], k[7])));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (k[i] == m0) k[i] = 0u;
  }
  unsigned my_top = rsp_warp_sort32_desc(m0, lane);
  unsigned thresh = __shfl_sync(0xffffffffu, my_top, 7);
  unsigned rem_max = max(max(max(k[0], k[1]), max(k[2], k[3])),
                         max(max(k[4], k[5]), max(k[6], k[7])));
  while (__any_sync(0xffffffffu, rem_max > thresh)) {
    const unsigned cand = (rem_max > thresh) ? rem_max : 0u;
    const unsigned winner = rsp_warp_max(cand);
    const unsigned prev = __shfl_up_sync(0xffffffffu, my_top, 1);
    if (lane < 8 && winner > my_top) {
      my_top = (lane == 0 || winner <= prev) ? winner : prev;
    }
    thresh = __shfl_sync(0xffffffffu, my_top, 7);
    if (rem_max == winner) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (k[i] == winner) k[i] = 0u;
      }
      rem_max = max(max(max(k[0], k[1]), max(k[2], k[3])),
                    max(max(k[4], k[5]), max(k[6], k[7])));
    }
  }
  largest = rsp_unpack(__shfl_sync(0xffffffffu, my_top, 0));
  return my_top;
}

__global__ __launch_bounds__(256, 4) void island_moe_front(
    const half* __restrict__ x, const half* __restrict__ rw,
    const half* __restrict__ sw, half* __restrict__ router_out,
    half* __restrict__ shared_out, float* __restrict__ weights,
    int* __restrict__ perm, int* __restrict__ gids, int* __restrict__ goff,
    int* __restrict__ done_counter, const half* __restrict__ gate_w, half* __restrict__ gate_out) {
  constexpr int m=8;
  constexpr int K = 2048;
  constexpr int HALF_TILES = 4;
  constexpr int kInter = 128;
  constexpr int ROUTER_N = 256;
  constexpr int kGroups = 128;
  constexpr int kSplitGroups = 16;
  constexpr int kQuadGroups = 4;
  constexpr int kQuadK = 512;
  constexpr int kRQuadGroups = 32;

  __shared__ __align__(16) union {
    struct {
      float g[8][8][8];  // 2048 B
      float u[8][8][8];  // 2048 B (unused by Router CTAs 0..31)
    } gemm;
    struct {
      int offsets[256];  // 0..1023 B
      int ids[64];       // 1024..1279 B
      int warp_cnt[8];   // 1280..1311 B
      int warp_grp[8];   // 1312..1343 B
      int pad[176];      // 1344..2047 B
      int counts[256];   // 2048..3071 B (disjoint from g[8][8][8])
    } plan;
  } sm;
  __shared__ int s_is_last;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int q_split = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_r = (r < m) ? r : 0;

// 32 router CTAs: exact reference 8 warps x 4 quads x 64 K, not the
// 2-CTA/column variant's 16 x 4 x 32. Four-way and eight-way ordered sums
// must both agree with router_split_quad_8w_m8_kernel on the paired islands.
  // One warp per row. The unfused gate rounds to half *before* sigmoid,
  // uses __expf but not __fdividef. Do this once, not in all 16 W2 CTAs.
  if (blockIdx.x == 48) {
    float gate=0.f;
#pragma unroll
    for (int s=0; s<8; ++s) {
      int off=(s*32+lane)*8;
      uint4 gw=__ldg(reinterpret_cast<const uint4*>(gate_w+off));
      uint4 xv=__ldg(reinterpret_cast<const uint4*>(x+warp*2048+off));
      const half* wh=reinterpret_cast<const half*>(&gw);
      const half* xh=reinterpret_cast<const half*>(&xv);
#pragma unroll
      for (int j=0; j<8; ++j)
        gate=__fmaf_rn(__half2float(xh[j]),__half2float(wh[j]),gate);
    }
#pragma unroll
    for(int off=16;off;off>>=1)
      gate=__fadd_rn(gate,__shfl_down_sync(0xffffffffu,gate,off));
    if (!lane) {
      float v=__half2float(__float2half_rn(gate));
      gate_out[warp]=__float2half_rn(1.f/(1.f+__expf(-v)));
    }
    return;
  }
  if (blockIdx.x < 32) {
    int tile=blockIdx.x;
    float acc[8]={};
#pragma unroll
    for(int j=0;j<4;j++) {
      int k=warp*4+j;
      const half* w=rw+((tile*32+k)*64+q_split*8+r)*8;
      const half* input=x+2048*r+q_split*512+k*16;
      uint4 lo=__ldcs(reinterpret_cast<const uint4*>(w));
      uint4 hi=__ldcs(reinterpret_cast<const uint4*>(w+256));
      uint4 a=__ldg(reinterpret_cast<const uint4*>(input));
      uint4 b=__ldg(reinterpret_cast<const uint4*>(input+8));
      GDN_MMA(acc,a.x,a.y,lo.x,lo.y);
      GDN_MMA(acc,a.z,a.w,lo.z,lo.w);
      GDN_MMA(acc,b.x,b.y,hi.x,hi.y);
      GDN_MMA(acc,b.z,b.w,hi.z,hi.w);
    }
#pragma unroll
    for(int i=0;i<8;i++) {
      int rr=(i&2)|((lane&16)>>2)|(lane&1);
      int cc=(i&5)|(lane&2);
      int l=lane&~12;
      float v=__shfl_sync(0xffffffffu,acc[i],l);
#pragma unroll
      for(int s=1;s<4;s++)v=__fadd_rn(v,__shfl_sync(0xffffffffu,acc[i],l+4*s));
      if(q_split==0)sm.gemm.g[warp][rr][cc]=v;
    }
    sm.plan.counts[tid]=0;
    __syncthreads();
    if(tid<64){
      int row=tid>>3, col=tid&7;
      float v=sm.gemm.g[0][row][col];
#pragma unroll
      for(int k=1;k<8;k++)v=__fadd_rn(v,sm.gemm.g[k][row][col]);
      router_out[row*256+tile*8+col]=__float2half_rn(v);
    }
    __syncthreads();
    if(!tid) {
      int done=rsp_atom_add_acq_rel(done_counter,1);
      s_is_last=done==31;
      if(done==31)*done_counter=0;
    }
    __syncthreads();
    if(!s_is_last)return;
    {
      int row=warp, base_id=lane*8;
      uint4 vals=rsp_ldcg_u4(router_out+row*256+base_id);
      const half* h8=reinterpret_cast<const half*>(&vals);
      unsigned k[8];
      unsigned bad = 0u;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const unsigned bb = __half_as_ushort(h8[i]);
        if (((bb & 0x7fff) > 0x7c00) || (bb == 0x7c00)) bad = 0x80000000u;
        k[i] = rsp_key(h8[i], base_id + i);
      }

      const unsigned a0 = max(k[0], k[1]), b0 = min(k[0], k[1]);
      const unsigned a1 = max(k[2], k[3]), b1 = min(k[2], k[3]);
      const unsigned a2 = max(k[4], k[5]), b2 = min(k[4], k[5]);
      const unsigned a3 = max(k[6], k[7]), b3 = min(k[6], k[7]);
      const unsigned w0 = max(a0, a1);
      const unsigned r0_k = (a0 > a1) ? max(b0, a1) : max(b1, a0);
      const unsigned w1 = max(a2, a3);
      const unsigned r1_k = (a2 > a3) ? max(b2, a3) : max(b3, a2);
      const unsigned m0 = max(w0, w1) | bad;
      unsigned rem_max = (w0 > w1) ? max(r0_k, w1) : max(r1_k, w0);

      unsigned my_top = rsp_warp_sort32_desc(m0, lane);
      const unsigned top0 = __shfl_sync(0xffffffffu, my_top, 0);
      const bool row_invalid =
          ((top0 & 0x80000000u) != 0u) || ((top0 >> 9) == 0x03ffu);

      if (__builtin_expect(row_invalid, 0)) {
        if (lane < 8) {
          weights[row * 8 + lane] = 0.0f;
          const int ir = atomicAdd(&sm.plan.counts[lane], 1);
          sm.plan.ids[row * 8 + lane] = (ir << 8) | lane;
        }
      } else {
        unsigned thresh = __shfl_sync(0xffffffffu, my_top, 7);
        while (__any_sync(0xffffffffu, rem_max > thresh)) {
          unsigned winner = (rem_max > thresh) ? rem_max : 0u;
#pragma unroll
          for (int d = 16; d; d >>= 1) {
            winner = max(winner, __shfl_xor_sync(0xffffffffu, winner, d));
          }
          const unsigned prev = __shfl_up_sync(0xffffffffu, my_top, 1);
          if (lane < 8 && winner > my_top) {
            my_top = (lane == 0 || winner <= prev) ? winner : prev;
          }
          thresh = __shfl_sync(0xffffffffu, my_top, 7);
          if (rem_max == winner) {
            unsigned best = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              if (k[i] < winner && k[i] > best) best = k[i];
            }
            rem_max = best;
          }
        }
        const float largest = rsp_unpack(top0);
        float exponential = 0.0f;
        if (lane < 8) {
          const float scaled =
              (rsp_unpack(my_top) - largest) * 1.4426950408889634f;
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exponential) : "f"(scaled));
        }
        // Identical to select_e256_k8_m8_kernel<false> in sm70_router.cuh.
        float even=__shfl_sync(0xffffffffu,exponential,(lane*2)&31);
        float odd=__shfl_sync(0xffffffffu,exponential,(lane*2+1)&31);
        float den=rsp_warp_sum(lane<4 ? __fadd_rn(even,odd):0.f);
        den=__shfl_sync(0xffffffffu,den,0);
        if (lane < 8) {
          float norm_w;
          asm("div.full.f32 %0, %1, %2;"
              : "=f"(norm_w)
              : "f"(exponential), "f"(den));
          const int expert_id = 511 - static_cast<int>(my_top & 511u);
          weights[row * 8 + lane] = norm_w;
          int ir = 0;
          if (expert_id >= 0 && expert_id < 256) {
            ir = atomicAdd(&sm.plan.counts[expert_id], 1);
          }
          sm.plan.ids[row * 8 + lane] = (ir << 8) | expert_id;
        }
      }
    }
    __syncthreads();

    const int num_slots = m * 8;
    const int cnt = sm.plan.counts[tid];
    const int act = cnt > 0 ? 1 : 0;
    int w_cnt = cnt, w_grp = act;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, w_cnt, off);
      const int ng = __shfl_up_sync(0xffffffffu, w_grp, off);
      if (lane >= off) {
        w_cnt += nc;
        w_grp += ng;
      }
    }
    if (lane == 31) {
      sm.plan.warp_cnt[warp] = w_cnt;
      sm.plan.warp_grp[warp] = w_grp;
    }
    if (tid < num_slots) {
      gids[tid] = 0;
      goff[tid] = num_slots;
    }
    if (tid == 0) goff[num_slots] = num_slots;
    __syncthreads();

    int p_cnt = 0, p_grp = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (w < warp) {
        p_cnt += sm.plan.warp_cnt[w];
        p_grp += sm.plan.warp_grp[w];
      }
    }
    const int base_cnt = p_cnt + w_cnt - cnt;
    const int base_grp = p_grp + w_grp - act;
    sm.plan.offsets[tid] = base_cnt;
    if (cnt > 0) {
      gids[base_grp] = tid;
      goff[base_grp] = base_cnt;
    }
    __syncthreads();

    if (tid < num_slots) {
      const int packed_id = sm.plan.ids[tid];
      const int e = packed_id & 255;
      const int ir = packed_id >> 8;
      perm[sm.plan.offsets[e] + ir] = tid;
    }
  } else {
    const int su_idx = blockIdx.x - 32;
    const int tile = su_idx >> 2;
    const int target_quad = su_idx & 3;
    const int col = target_quad * 8 + r;
    const half* x_row = x + static_cast<size_t>(safe_r) * K;
    float acc_g[8] = {}, acc_u[8] = {};
    const int g_begin = warp * kSplitGroups + q_split * kQuadGroups;
    const half* sw_g0 = sw + (tile * kGroups + g_begin) * 512 + col * 8;
    const half* sw_u0 =
        sw + ((tile + HALF_TILES) * kGroups + g_begin) * 512 + col * 8;

    uint4 lo_g0 = __ldcs(reinterpret_cast<const uint4*>(sw_g0));
    uint4 hi_g0 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + 256));
    uint4 lo_u0 = __ldcs(reinterpret_cast<const uint4*>(sw_u0));
    uint4 hi_u0 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + 256));
    uint4 lo_g1 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + 512));
    uint4 hi_g1 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + 512 + 256));
    uint4 lo_u1 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + 512));
    uint4 hi_u1 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + 512 + 256));

#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
      uint4 lo_g2, hi_g2, lo_u2, hi_u2;
      if (kg + 2 < 4) {
        lo_g2 = __ldcs(reinterpret_cast<const uint4*>(sw_g0 + (kg + 2) * 512));
        hi_g2 = __ldcs(
            reinterpret_cast<const uint4*>(sw_g0 + (kg + 2) * 512 + 256));
        lo_u2 = __ldcs(reinterpret_cast<const uint4*>(sw_u0 + (kg + 2) * 512));
        hi_u2 = __ldcs(
            reinterpret_cast<const uint4*>(sw_u0 + (kg + 2) * 512 + 256));
      }
      const uint4 a =
          __ldg(reinterpret_cast<const uint4*>(x_row + (g_begin + kg) * 16));
      const uint4 b = __ldg(
          reinterpret_cast<const uint4*>(x_row + (g_begin + kg) * 16 + 8));
      GDN_MMA(acc_g, a.x, a.y, lo_g0.x, lo_g0.y);
      GDN_MMA(acc_g, a.z, a.w, lo_g0.z, lo_g0.w);
      GDN_MMA(acc_g, b.x, b.y, hi_g0.x, hi_g0.y);
      GDN_MMA(acc_g, b.z, b.w, hi_g0.z, hi_g0.w);
      GDN_MMA(acc_u, a.x, a.y, lo_u0.x, lo_u0.y);
      GDN_MMA(acc_u, a.z, a.w, lo_u0.z, lo_u0.w);
      GDN_MMA(acc_u, b.x, b.y, hi_u0.x, hi_u0.y);
      GDN_MMA(acc_u, b.z, b.w, hi_u0.z, hi_u0.w);
      if (kg + 1 < 4) {
        lo_g0 = lo_g1;
        hi_g0 = hi_g1;
        lo_u0 = lo_u1;
        hi_u0 = hi_u1;
        if (kg + 2 < 4) {
          lo_g1 = lo_g2;
          hi_g1 = hi_g2;
          lo_u1 = lo_u2;
          hi_u1 = hi_u2;
        }
      }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
      const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
      float vg = __fadd_rn(acc_g[i], __shfl_xor_sync(0xffffffffu, acc_g[i], 4));
      vg = __fadd_rn(vg, __shfl_xor_sync(0xffffffffu, vg, 8));
      float vu = __fadd_rn(acc_u[i], __shfl_xor_sync(0xffffffffu, acc_u[i], 4));
      vu = __fadd_rn(vu, __shfl_xor_sync(0xffffffffu, vu, 8));
      if (q_split == 0) {
        sm.gemm.g[warp][rr][cc] = vg;
        sm.gemm.u[warp][rr][cc] = vu;
      }
    }
    __syncthreads();
    if (tid < 64) {
      const int rr_t = tid >> 3, cc_t = tid & 7;
      if (rr_t < m) {
        float gate = sm.gemm.g[0][rr_t][cc_t], up = sm.gemm.u[0][rr_t][cc_t];
#pragma unroll
        for (int s = 1; s < 8; ++s) {
          gate = __fadd_rn(gate, sm.gemm.g[s][rr_t][cc_t]);
          up = __fadd_rn(up, sm.gemm.u[s][rr_t][cc_t]);
        }
        const half gate_h = __float2half_rn(gate);
        const half up_h = __float2half_rn(up);
        const float value = __half2float(gate_h);
        const half activated =
            __float2half_rn(value / __fadd_rn(1.f, expf(-value)));
        shared_out[static_cast<size_t>(rr_t) * kInter + tile * 32 +
                   target_quad * 8 + cc_t] = __hmul(activated, up_h);
      }
    }
  }
}


extern "C" int start_front(const half* x,const half* rw,const half* sw,half* logits,
                            half* shared,float* weights,int* perm,int* ids,int* offsets,
                            int* counter,const half* gw,half* gate,cudaStream_t stream){
  island_moe_front<<<49,256,0,stream>>>(x,rw,sw,logits,shared,weights,perm,ids,offsets,counter,gw,gate);
  return cudaGetLastError();
}
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Skinny NVFP4/MXFP4 GEMM and grouped MoE kernels for SM70/SM75, taken from
// dnv2003/v100-skinny (MIT) with the grouped MoE kernel and the MXFP4 scale
// mode added by its contributors. See LICENSE.v100-skinny in this directory
// for the retained MIT notice.
//
// Weights are prepacked once at load into mma.m8n8k4 fragment order
// ([tile N/32][group K/16][lane 32] x 8B codes, one scale byte per lane and
// scale group); the permutation lives in
// vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py.

// Modified for M=8: precomputed exact gate, no remote stores.
#include <cstdint>
namespace island {
__device__ __forceinline__ half2 fp8e4m3_to_half2(unsigned char b) {
  const unsigned short hb =
      (((unsigned short)b & 0x80u) << 8) | (((unsigned short)b & 0x7Fu) << 7);
  const half hs =
      __hmul(__ushort_as_half(hb), __ushort_as_half(0x5C00));  // *256
  return __halves2half2(hs, hs);
}

__device__ __forceinline__ half2 fp8e4m3_to_half2_raw(unsigned char b) {
  const unsigned short hb =
      (((unsigned short)b & 0x80u) << 8) | (((unsigned short)b & 0x7Fu) << 7);
  const half hs = __ushort_as_half(hb);
  return __halves2half2(hs, hs);
}

enum ScaleMode {
  SCALE_NVFP4_FP8_16 = 0,
  SCALE_MXFP4_E8M0_32 = 1,
  SCALE_FP8_BLOCK_128 = 2,
  SCALE_NVFP4_FP8_16_VEC4 = 3
};

__device__ __forceinline__ void fp8x8_to_half2x4(uint2 q, half2 out[4]) {
  constexpr unsigned kSign = 0x80008000u;
  constexpr unsigned kExponentMantissa = 0x3f803f80u;
  unsigned p0 = __byte_perm(q.x, q.y, 0x0400);
  unsigned p1 = __byte_perm(q.x, q.y, 0x0501);
  unsigned p2 = __byte_perm(q.x, q.y, 0x0602);
  unsigned p3 = __byte_perm(q.x, q.y, 0x0703);
  unsigned v0 = ((p0 << 8) & kSign) | ((p0 << 7) & kExponentMantissa);
  unsigned v1 = ((p1 << 8) & kSign) | ((p1 << 7) & kExponentMantissa);
  unsigned v2 = ((p2 << 8) & kSign) | ((p2 << 7) & kExponentMantissa);
  unsigned v3 = ((p3 << 8) & kSign) | ((p3 << 7) & kExponentMantissa);
  out[0] = *reinterpret_cast<const half2*>(&v0);
  out[1] = *reinterpret_cast<const half2*>(&v1);
  out[2] = *reinterpret_cast<const half2*>(&v2);
  out[3] = *reinterpret_cast<const half2*>(&v3);
}

__device__ __forceinline__ void fp8x8_to_half2x4_scaled(uint2 q, half2 sc2,
                                                        half2 out[4]) {
  fp8x8_to_half2x4(q, out);
  out[0] = __hmul2(out[0], sc2);
  out[1] = __hmul2(out[1], sc2);
  out[2] = __hmul2(out[2], sc2);
  out[3] = __hmul2(out[3], sc2);
}

__device__ __forceinline__ void dequant8_tm(unsigned q, half2 sc2p,
                                            half2 out[4]) {
  // 11-op PRMT+LOP3 formulation (100% bit-identical to shift+mask for all q).
  const unsigned xe1 = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0E0E0E0Eu);
  const unsigned xo = (q & 0x80808080u) | ((q >> 3) & 0x0E0E0E0Eu);
  unsigned v0 = __byte_perm(xe1, 0u, 0x2404u);
  unsigned v1 = __byte_perm(xo, 0u, 0x2404u);
  unsigned v2 = xe1 & 0xFF00FF00u;
  unsigned v3 = xo & 0xFF00FF00u;
  out[0] = __hmul2(*reinterpret_cast<half2*>(&v0), sc2p);
  out[1] = __hmul2(*reinterpret_cast<half2*>(&v1), sc2p);
  out[2] = __hmul2(*reinterpret_cast<half2*>(&v2), sc2p);
  out[3] = __hmul2(*reinterpret_cast<half2*>(&v3), sc2p);
}

// ---------------------------------------------------------------------------
// QPN kernel: Volta-native four-quadpair mma.m8n8k4, M 1..16.
//
// The quadpairs split the N dimension: one warp instruction = four
// independent 8x8x4 MMAs sharing a single 8x4 activation A tile (the A
// fragment map depends only on lane-position inside the quadpair, so
// QP-sibling lanes hold identical A registers). MT template = number of
// 8-row A tiles (MT=2 decodes B once for M 9..16). Weights arrive
// PREPACKED in fragment order ([tile N/32][group K/16][lane 32] x 8B,
// nibbles pre-interleaved so dequant8_tm's (i, i+4) output IS the
// adjacent-k B register pair), built once at weight load by qpn_prepack in
// vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py.
// No smem in the main loop, no barriers except the cross-warp K-reduce
// at output (CTA = 4 warps splitting K to keep the grid at N/32).
// ---------------------------------------------------------------------------

#define SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

__device__ __forceinline__ void skinny_mma_k16_nvfp4_unc(
    float c[8], unsigned qx, unsigned qy, half2 sc2, const uint4* xr4, int g) {
  half2 bq[4];
  const unsigned* B = reinterpret_cast<const unsigned*>(bq);
  {
    const uint4 a01 = __ldg(xr4 + g * 2 + 0);
    dequant8_tm(qx, sc2, bq);
    SKINNY_MMA_8N8K4(c, a01.x, a01.y, B[0], B[1]);
    SKINNY_MMA_8N8K4(c, a01.z, a01.w, B[2], B[3]);
  }
  {
    const uint4 a23 = __ldg(xr4 + g * 2 + 1);
    dequant8_tm(qy, sc2, bq);
    SKINNY_MMA_8N8K4(c, a23.x, a23.y, B[0], B[1]);
    SKINNY_MMA_8N8K4(c, a23.z, a23.w, B[2], B[3]);
  }
}

__device__ __forceinline__ uint4 w2_ld_cg_u4_novol(const void* p) {
  uint4 v;
  asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}

__device__ __forceinline__ void w2_st_cg_u32(void* p, uint32_t v) {
  asm volatile("st.global.cg.u32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void w2_fma8_u4(float acc[8], uint4 y4, float tw) {
  const half* yh = reinterpret_cast<const half*>(&y4);
#pragma unroll
  for (int j = 0; j < 8; ++j) acc[j] = fmaf(__half2float(yh[j]), tw, acc[j]);
}

// Persistent L2-resident tile-contiguous workspace for 1-kernel fused W2
// (M <= 8, H=2048, I=128, topk=8):
//   - g_w2_tile_y[64][64][32] half   = 256 KB (4 KB/tile, 100% conflict-free,
//     ZERO float atomics, ZERO zero-init needed across calls)
//   - g_w2_tile_sh[64][8][32] half   = 32 KB (512 B/tile)
//   - g_w2_tile_done[64][32] uint32  = 8 KB (128B-aligned per-tile counters,
//     ZERO false sharing, self-reset to 0 by last-arriving warp -> CUDA Graph
//     replay safe across consecutive calls).
__device__ __align__(16) half g_w2_tile_y[64][64][32];
__device__ __align__(16) half g_w2_tile_sh[64][8][32];
__device__ __align__(128) unsigned g_w2_tile_done[64][32];

template <int SCALE_MODE>
__global__ void __launch_bounds__(128, 8) island_moe_w2(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ inter,
    const float* __restrict__ topk_weights, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff,
    const half* __restrict__ shared_act, const half* __restrict__ shared_down_w,
    const half* __restrict__ s_gate, half* __restrict__ out) {
  constexpr int tokens = 8;
  constexpr int kHidden = 2048;
  constexpr int kInter = 128;
  constexpr int kNTiles = 64;
  constexpr int kWP = 4;
  constexpr int kTopK = 8;

  __shared__ __align__(16) half s_y[kWP][8][32];


  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int tile = blockIdx.x * kWP + warp;
  const int num_slots = tokens * kTopK;
  unsigned my_inc = 0u;

  if (blockIdx.y == 0) {
    const int col = qp * 8 + r;
    const half* arow = r < tokens ? (shared_act + (size_t)r * kInter) : nullptr;
    const half* wrow = shared_down_w + (size_t)(tile * 32 + col) * kInter;
    constexpr int kShStep = (SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4) ? 4 : 2;
    float sh_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow));
    uint4 whi_n = __ldcs(reinterpret_cast<const uint4*>(wrow + 8));
#pragma unroll
    for (int ch = 0; ch < 8; ch += kShStep) {
      float part[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = ch; g < ch + kShStep; ++g) {
        const uint4 wlo = wlo_n;
        const uint4 whi = whi_n;
        if (g + 1 < 8) {
          wlo_n = __ldcs(reinterpret_cast<const uint4*>(wrow + (g + 1) * 16));
          whi_n =
              __ldcs(reinterpret_cast<const uint4*>(wrow + (g + 1) * 16 + 8));
        }
        uint4 a = make_uint4(0, 0, 0, 0), b = a;
        if (arow) {
          a = __ldg(reinterpret_cast<const uint4*>(arow + g * 16));
          b = __ldg(reinterpret_cast<const uint4*>(arow + g * 16 + 8));
        }
        SKINNY_MMA_8N8K4(part, a.x, a.y, wlo.x, wlo.y);
        SKINNY_MMA_8N8K4(part, a.z, a.w, wlo.z, wlo.w);
        SKINNY_MMA_8N8K4(part, b.x, b.y, whi.x, whi.y);
        SKINNY_MMA_8N8K4(part, b.z, b.w, whi.z, whi.w);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        sh_acc[i] = (ch == 0) ? part[i] : __fadd_rn(sh_acc[i], part[i]);
      }
    }
    const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
    const int row2 = row0 | 2;
    const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
    if (row0 < tokens) {
      const half g0 = s_gate[row0];
      *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) = __hmul2(
          __floats2half2_rn(sh_acc[0], sh_acc[1]), __halves2half2(g0, g0));
      *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) = __hmul2(
          __floats2half2_rn(sh_acc[4], sh_acc[5]), __halves2half2(g0, g0));
    }
    if (row2 < tokens) {
      const half g2 = s_gate[row2];
      *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) = __hmul2(
          __floats2half2_rn(sh_acc[2], sh_acc[3]), __halves2half2(g2, g2));
      *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) = __hmul2(
          __floats2half2_rn(sh_acc[6], sh_acc[7]), __halves2half2(g2, g2));
    }
    __syncwarp();
    if (lane < tokens * 4) {
      const int tok = lane >> 2;
      const int c8 = (lane & 3) * 8;
      const uint4 v = *reinterpret_cast<const uint4*>(&s_y[warp][tok][c8]);
      asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                   :
                   : "l"(&g_w2_tile_sh[tile][tok][c8]), "r"(v.x), "r"(v.y),
                     "r"(v.z), "r"(v.w)
                   : "memory");
    }
    my_inc = 1u;
  } else {
    const int kW2Sp = static_cast<int>(gridDim.y) - 1;
    const half* scales_fp8 = reinterpret_cast<const half*>(qscales);
    for (int grp = static_cast<int>(blockIdx.y) - 1; grp < num_slots;
         grp += kW2Sp) {
      const int beg = __ldg(goff + grp);
      const int cnt = __ldg(goff + grp + 1) - beg;
      if (cnt <= 0) break;
      const int e = __ldg(gids + grp);
      const float gscale_f =
          (SCALE_MODE == SCALE_FP8_BLOCK_128) ? 1.f : __ldg(gscales + e);
      const bool fold256 =
          (SCALE_MODE != SCALE_FP8_BLOCK_128) && (fabsf(gscale_f) < 0.015f);
      const half2 gm2 =
          (SCALE_MODE == SCALE_FP8_BLOCK_128)
              ? __float2half2_rn(1.f)
              : __float2half2_rn(gscale_f * (fold256 ? 4194304.f : 16384.f));
      float fp8_sc_f = 1.f;
      if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
        fp8_sc_f =
            __half2float(__ldg(scales_fp8 + (size_t)e * 16 + (tile >> 2)));
      }

      // T <= 8 with unique top-k experts per token guarantees cnt <= 8.
      const int rows = cnt;
      const int my_slot = (r < rows) ? __ldg(perm + beg + r) : 0;
      const int slot0 = __shfl_sync(0xffffffffu, my_slot, 0);
      const uint4* xr4 = reinterpret_cast<const uint4*>(
          inter + (size_t)((r < rows) ? my_slot : slot0) * kInter);
      float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
        const uint4* cb_fp8 = reinterpret_cast<const uint4*>(qcodes) +
                              ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
        uint4 q0 = __ldcs(cb_fp8);
        uint4 q1 = __ldcs(cb_fp8 + 32);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const uint4 q = q0;
          q0 = q1;
          if (g + 2 < 8) {
            q1 = __ldcs(cb_fp8 + (size_t)(g + 2) * 32);
          }
          half2 bq[4];
          const unsigned* B = reinterpret_cast<const unsigned*>(bq);
          {
            const uint4 a01 = __ldg(xr4 + g * 2 + 0);
            fp8x8_to_half2x4(make_uint2(q.x, q.y), bq);
            SKINNY_MMA_8N8K4(c, a01.x, a01.y, B[0], B[1]);
            SKINNY_MMA_8N8K4(c, a01.z, a01.w, B[2], B[3]);
          }
          {
            const uint4 a23 = __ldg(xr4 + g * 2 + 1);
            fp8x8_to_half2x4(make_uint2(q.z, q.w), bq);
            SKINNY_MMA_8N8K4(c, a23.x, a23.y, B[0], B[1]);
            SKINNY_MMA_8N8K4(c, a23.z, a23.w, B[2], B[3]);
          }
        }
      } else if constexpr (SCALE_MODE == SCALE_NVFP4_FP8_16_VEC4) {
        const uint4* cb_v4 = reinterpret_cast<const uint4*>(qcodes) +
                             ((size_t)e * kNTiles + tile) * 4 * 32 + lane;
        const uint32_t* sb_v4 = reinterpret_cast<const uint32_t*>(qscales) +
                                ((size_t)e * kNTiles + tile) * 2 * 32 + lane;
        auto decode_sb = [&](uint32_t sw, int sh) -> half2 {
          const uint8_t sb = static_cast<uint8_t>((sw >> sh) & 0xffu);
          return __hmul2(
              fold256 ? fp8e4m3_to_half2_raw(sb) : fp8e4m3_to_half2(sb), gm2);
        };
        const uint32_t s03 = __ldcs(sb_v4);
        uint4 q0 = __ldcs(cb_v4);
        uint4 q1 = __ldcs(cb_v4 + 32);
        skinny_mma_k16_nvfp4_unc(c, q0.x, q0.y, decode_sb(s03, 0), xr4, 0);
        skinny_mma_k16_nvfp4_unc(c, q0.z, q0.w, decode_sb(s03, 8), xr4, 1);

        q0 = __ldcs(cb_v4 + 64);
        const uint32_t s47 = __ldcs(sb_v4 + 32);
        skinny_mma_k16_nvfp4_unc(c, q1.x, q1.y, decode_sb(s03, 16), xr4, 2);
        skinny_mma_k16_nvfp4_unc(c, q1.z, q1.w, decode_sb(s03, 24), xr4, 3);

        q1 = __ldcs(cb_v4 + 96);
        skinny_mma_k16_nvfp4_unc(c, q0.x, q0.y, decode_sb(s47, 0), xr4, 4);
        skinny_mma_k16_nvfp4_unc(c, q0.z, q0.w, decode_sb(s47, 8), xr4, 5);

        skinny_mma_k16_nvfp4_unc(c, q1.x, q1.y, decode_sb(s47, 16), xr4, 6);
        skinny_mma_k16_nvfp4_unc(c, q1.z, q1.w, decode_sb(s47, 24), xr4, 7);
      } else {
        // Load all 256B of per-group FP8 scales in a single coalesced 64-bit
        // streaming LDG per lane and distribute via warp shuffle.
        const uint2* cb = reinterpret_cast<const uint2*>(qcodes) +
                          ((size_t)e * kNTiles + tile) * 8 * 32 + lane;
        const uint2 s_all =
            __ldcs(reinterpret_cast<const uint2*>(
                       qscales + ((size_t)e * kNTiles + tile) * 256) +
                   lane);
        const int s_shift = (lane & 3) * 8;
        const int s_hi = lane & 4;
        const int s_lo = lane >> 3;
        uint2 q0 = __ldcs(cb), q1 = __ldcs(cb + 32);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
          const uint2 q = q0;
          q0 = q1;
          if (g + 2 < 8) {
            q1 = __ldcs(cb + (size_t)(g + 2) * 32);
          }
          const int src = (g << 2) | s_lo;
          const uint32_t wx = __shfl_sync(0xffffffffu, s_all.x, src);
          const uint32_t wy = __shfl_sync(0xffffffffu, s_all.y, src);
          const uint8_t sv =
              static_cast<uint8_t>(((s_hi ? wy : wx) >> s_shift) & 0xffu);
          const half2 sc2 = __hmul2(
              fold256 ? fp8e4m3_to_half2_raw(sv) : fp8e4m3_to_half2(sv), gm2);
          skinny_mma_k16_nvfp4_unc(c, q.x, q.y, sc2, xr4, g);
        }
      }

      const int row0 = ((lane & 16) ? 4 : 0) | (lane & 1);
      const int row2 = row0 | 2;
      const int cc = qp * 8 + (((lane >> 1) & 1) << 1);
      if constexpr (SCALE_MODE == SCALE_FP8_BLOCK_128) {
        if (row0 < rows) {
          *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
              __floats2half2_rn(c[0] * fp8_sc_f, c[1] * fp8_sc_f);
          *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
              __floats2half2_rn(c[4] * fp8_sc_f, c[5] * fp8_sc_f);
        }
        if (row2 < rows) {
          *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
              __floats2half2_rn(c[2] * fp8_sc_f, c[3] * fp8_sc_f);
          *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
              __floats2half2_rn(c[6] * fp8_sc_f, c[7] * fp8_sc_f);
        }
      } else {
        if (row0 < rows) {
          *reinterpret_cast<half2*>(&s_y[warp][row0][cc]) =
              __floats2half2_rn(c[0], c[1]);
          *reinterpret_cast<half2*>(&s_y[warp][row0][cc + 4]) =
              __floats2half2_rn(c[4], c[5]);
        }
        if (row2 < rows) {
          *reinterpret_cast<half2*>(&s_y[warp][row2][cc]) =
              __floats2half2_rn(c[2], c[3]);
          *reinterpret_cast<half2*>(&s_y[warp][row2][cc + 4]) =
              __floats2half2_rn(c[6], c[7]);
        }
      }
      __syncwarp();
      // Full-sector 64B coalesced STG.128 writes (4 lanes = 2 full 32B L2
      // sectors -> zero HBM2 RMW fetches when W13 evicted g_w2_tile_y).
      const int out_row = lane >> 2;
      const int out_sl = __shfl_sync(0xffffffffu, my_slot,
                                     (out_row & 3) | ((out_row & 4) << 2));
      if (out_row < rows) {
        const int c8 = (lane & 3) * 8;
        const uint4 v =
            *reinterpret_cast<const uint4*>(&s_y[warp][out_row][c8]);
        asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
                     :
                     : "l"(&g_w2_tile_y[tile][out_sl][c8]), "r"(v.x), "r"(v.y),
                       "r"(v.z), "r"(v.w)
                     : "memory");
      }
      my_inc += static_cast<unsigned>(cnt);
    }
    if (my_inc == 0u) return;
  }

  // Per-warp independent arrival into 128B-padded per-tile counter:
  // all lanes flush their L2 writes before lane 0 signals arrival.
  __threadfence();
  __syncwarp();
  unsigned flag = 0u;
  if (lane == 0) {
    unsigned* cptr = &g_w2_tile_done[tile][0];
    const unsigned prev = atomicAdd(cptr, my_inc);
    const bool last = (prev + my_inc == static_cast<unsigned>(num_slots + 1));
    if (last) {
      w2_st_cg_u32(cptr, 0u);
    }
    flag = last ? 1u : 0u;
  }
  if (__shfl_sync(0xffffffffu, flag, 0) == 0u) return;

  // Prevent non-volatile ld.global.cg loads below from hoisting before arrival.
  asm volatile("" ::: "memory");

  // SMEM-free 128-bit vectorized epilogue: lane < tokens*4 owns (tok,
  // c8..c8+7), loads topk_weights via float4, and batches L2 reads in two
  // 4-slot groups.
  if (lane < tokens * 4) {
    const int tok = lane >> 2;
    const int c8 = (lane & 3) * 8;
    const int sbase = tok * kTopK;
    const float4 tw03 =
        __ldg(reinterpret_cast<const float4*>(topk_weights + sbase));
    const float4 tw47 =
        __ldg(reinterpret_cast<const float4*>(topk_weights + sbase + 4));
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const uint4 y0 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 0][c8]);
    const uint4 y1 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 1][c8]);
    const uint4 y2 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 2][c8]);
    const uint4 y3 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 3][c8]);
    w2_fma8_u4(acc, y0, tw03.x);
    w2_fma8_u4(acc, y1, tw03.y);
    const uint4 y4 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 4][c8]);
    const uint4 y5 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 5][c8]);
    const uint4 y6 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 6][c8]);
    const uint4 y7 = w2_ld_cg_u4_novol(&g_w2_tile_y[tile][sbase + 7][c8]);
    const uint4 sh4 = w2_ld_cg_u4_novol(&g_w2_tile_sh[tile][tok][c8]);
    w2_fma8_u4(acc, y2, tw03.z);
    w2_fma8_u4(acc, y3, tw03.w);
    w2_fma8_u4(acc, y4, tw47.x);
    w2_fma8_u4(acc, y5, tw47.y);
    w2_fma8_u4(acc, y6, tw47.z);
    w2_fma8_u4(acc, y7, tw47.w);

    const half2 o0 = __hadd2(__floats2half2_rn(acc[0], acc[1]),
                             *reinterpret_cast<const half2*>(&sh4.x));
    const half2 o1 = __hadd2(__floats2half2_rn(acc[2], acc[3]),
                             *reinterpret_cast<const half2*>(&sh4.y));
    const half2 o2 = __hadd2(__floats2half2_rn(acc[4], acc[5]),
                             *reinterpret_cast<const half2*>(&sh4.z));
    const half2 o3 = __hadd2(__floats2half2_rn(acc[6], acc[7]),
                             *reinterpret_cast<const half2*>(&sh4.w));
    const uint4 v = make_uint4(*reinterpret_cast<const uint32_t*>(&o0),
                               *reinterpret_cast<const uint32_t*>(&o1),
                               *reinterpret_cast<const uint32_t*>(&o2),
                               *reinterpret_cast<const uint32_t*>(&o3));
    *reinterpret_cast<uint4*>(out + (size_t)tok * kHidden + tile * 32 + c8) = v;
  }
}
}
extern "C" int start_w2(const uint8_t* codes,const uint8_t* scales,const float* gs,
    const half* inter,const float* top,const int* perm,const int* ids,const int* offsets,
    const half* act,const half* down,const half* gate,half* out,cudaStream_t stream) {
  island::island_moe_w2<0><<<dim3(16,40),128,0,stream>>>(
      codes,scales,gs,inter,top,perm,ids,offsets,act,down,gate,out);
  return cudaGetLastError();
}
