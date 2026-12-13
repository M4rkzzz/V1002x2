// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// GDN target-verification recurrent update (sigmoid gating + gated delta rule)
// for SM70. Same contract as fused_sigmoid_gating_delta_rule_update_mixed_qkv
// on the spec-decode route: packed [T, q | k | v] fp16 rows, cu_seqlens,
// per-token state slots [N, S], num_accepted_tokens, fp32 state [slots, HV, V,
// K] updated in place for every token, o [T, HV, V] fp16.
//
// Each CTA cooperatively precomputes all T step Q/K L2 normalizations, gating
// scalars, and V/replay slices into shared memory in parallel across warps
// while initial state loads are in flight from HBM, keeping the serial T-step
// recurrence free of global-memory stalls and low in register pressure.
// Twine: Tree7 adaptation; only M8, H=4, HV=8 with replay, fused norm and conv.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
namespace twine {
constexpr int KD = 128, TMAX = 16, REPLAY_TMAX = 8;

__device__ __forceinline__ float tof(float v) { return v; }
__device__ __forceinline__ float tof(half v) { return __half2float(v); }

struct P {
  const half* qkv;
  const half* a;
  const half* b;
  float* state;
  half* o;
  const int* cu;
  const int* idx;
  const int* nacc;
  long long s_state;  // state slot stride (elements)
  int num_slots;      // state.size(0)
  int s_idx;          // ssm_state_indices row stride
  int qkv_stride;
  int H, HV;
  int lda, ldb;  // row strides of a / b (elements), HV when contiguous
  float scale;
  // replay mode: rbuf holds two sides x nmax sequences of the previous/current
  // round's normalized k [TMAX][H][KD], raw v [TMAX][HV][KD] and (decay, beta)
  // [TMAX][HV][2], fp32.
  float* rbuf;
  const int* rn;  // tokens of the previous round to replay (its accepted
                  // count), per sequence
  unsigned* ctr;  // [round, finished CTAs]
  int nmax;
  // Per-sequence replay slot and buffer side: rmap[n] = 2 * slot + side.
  // The round writes side `side` and replays side `side ^ 1`. Null: the
  // shared round counter `ctr` selects the side and slot = n.
  const int* rmap;
  // Current-round token index whose state is also stored to state slot
  // cks[n] (an aligned prefix checkpoint inside the round), -1 for none.
  // ckt[n] == -1 with cks[n] >= 0 stores the replayed state instead (the
  // round starts on the checkpoint boundary).
  const int* ckt;
  const int* cks;
  // Optional fused gated-RMSNorm epilogue (last CTA per head runs exact
  // 1-warp/token norm in-place on p.o using strided p.z).
  const half* z;
  long long z_row_stride;
  const void* norm_w;
  bool norm_w_f32;
  float norm_eps;
  // Optional fused 4-tap causal conv1d + SiLU + conv_state update (eliminates
  // separate conv1d launch and mixed_qkv HBM write/read roundtrip).
  half* conv_state;
  const half* conv_w;
  const int* conv_acc;
  int conv_state_len;
  int conv_w_rs, conv_w_cs;
  long long conv_st_seq_s, conv_st_dim_s, conv_st_tok_s;
  // Precomputed log2 shifts for power-of-2 HV and (HV / H); -1 otherwise.
  int hv_shift, gqa_shift;
};

constexpr int kMaxFusedNormHeads = 4096;
__device__ unsigned g_gdn_verify_norm_done[kMaxFusedNormHeads];
__device__ unsigned g_gdn_verify_conv_done[kMaxFusedNormHeads];

__device__ __forceinline__ void prefetch_l2(const void* addr) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(addr));
}

__device__ __forceinline__ void gdn_verify_run_fused_norm(const P& p, int bos,
                                                          int Tc, int hv,
                                                          int warp, int lane,
                                                          int warps) {
  if (warp >= Tc) return;
  float w0, w1, w2, w3;
  if (p.norm_w_f32) {
    const float4 wv = __ldg(reinterpret_cast<const float4*>(p.norm_w) + lane);
    w0 = wv.x;
    w1 = wv.y;
    w2 = wv.z;
    w3 = wv.w;
  } else {
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(p.norm_w) + lane);
    const half2 w01 = *reinterpret_cast<const half2*>(&wv.x);
    const half2 w23 = *reinterpret_cast<const half2*>(&wv.y);
    w0 = __low2float(w01);
    w1 = __high2float(w01);
    w2 = __low2float(w23);
    w3 = __high2float(w23);
  }
  const bool is_sigmoid = p.norm_eps < 0.0f;
  const float eps = is_sigmoid ? -p.norm_eps : p.norm_eps;
  for (int t = warp; t < Tc; t += warps) {
    const long long o_off = ((long long)(bos + t) * p.HV + hv) * KD + lane * 4;
    const long long z_off =
        (long long)(bos + t) * p.z_row_stride + (long long)hv * KD + lane * 4;
    const uint2 xv = __ldcg(reinterpret_cast<const uint2*>(p.o + o_off));
    const uint2 zv = __ldg(reinterpret_cast<const uint2*>(p.z + z_off));
    const half2 x01 = *reinterpret_cast<const half2*>(&xv.x);
    const half2 x23 = *reinterpret_cast<const half2*>(&xv.y);
    const float x0 = __low2float(x01), x1 = __high2float(x01);
    const float x2 = __low2float(x23), x3 = __high2float(x23);
    float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
    const half2 z01 = *reinterpret_cast<const half2*>(&zv.x);
    const half2 z23 = *reinterpret_cast<const half2*>(&zv.y);
    const float z0 = __low2float(z01), z1 = __high2float(z01);
    const float z2 = __low2float(z23), z3 = __high2float(z23);
    const float e0 = __fadd_rn(1.0f, __expf(-z0));
    const float e1 = __fadd_rn(1.0f, __expf(-z1));
    const float e2 = __fadd_rn(1.0f, __expf(-z2));
    const float e3 = __fadd_rn(1.0f, __expf(-z3));
    const float g0 = __fdividef(is_sigmoid ? 1.0f : z0, e0);
    const float g1 = __fdividef(is_sigmoid ? 1.0f : z1, e1);
    const float g2 = __fdividef(is_sigmoid ? 1.0f : z2, e2);
    const float g3 = __fdividef(is_sigmoid ? 1.0f : z3, e3);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, s);
    }
    const float rstd = rsqrtf(fmaf(sq, 1.0f / 128.0f, eps));
    const float y0 = (x0 * rstd) * (w0 * g0);
    const float y1 = (x1 * rstd) * (w1 * g1);
    const float y2 = (x2 * rstd) * (w2 * g2);
    const float y3 = (x3 * rstd) * (w3 * g3);
    const half2 o01 = __floats2half2_rn(y0, y1);
    const half2 o23 = __floats2half2_rn(y2, y3);
    uint2 ov;
    ov.x = *reinterpret_cast<const unsigned*>(&o01);
    ov.y = *reinterpret_cast<const unsigned*>(&o23);
    *reinterpret_cast<uint2*>(p.o + o_off) = ov;
  }
}

__device__ __forceinline__ long long seq_floats(int H, int HV) {
  return (long long)REPLAY_TMAX * (H * KD + HV * KD + HV * 2);
}

// Replay mode: the last CTA to finish advances the round counter (selects the
// buffer side).
__device__ __forceinline__ void round_done(const P& p) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(p.ctr + 1, 1u) == gridDim.x * gridDim.y - 1) {
      p.ctr[1] = 0;
      __threadfence();
      atomicAdd(p.ctr, 1u);
    }
  }
}

__device__ __forceinline__ void stcg_half(half* ptr, half val) {
  unsigned short bits = __half_as_ushort(val);
  asm volatile("st.global.cg.u16 [%0], %1;" ::"l"(ptr), "h"(bits) : "memory");
}

__device__ __forceinline__ void stcg_half2(half* ptr, half2 val) {
  unsigned bits = *reinterpret_cast<const unsigned*>(&val);
  asm volatile("st.global.cg.u32 [%0], %1;" ::"l"(ptr), "r"(bits) : "memory");
}

__device__ __forceinline__ void stcg_uint2(void* ptr, uint2 val) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" ::"l"(ptr), "r"(val.x),
               "r"(val.y)
               : "memory");
}

__device__ __forceinline__ void stcs_f4(float4* ptr, float4 val) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(ptr),
               "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w)
               : "memory");
}

__device__ __forceinline__ void stcs_f2(float2* ptr, float2 val) {
  asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" ::"l"(ptr), "f"(val.x),
               "f"(val.y)
               : "memory");
}

__device__ __forceinline__ unsigned atomic_add_acq_rel_gpu(unsigned* addr,
                                                           unsigned val) {
  unsigned prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(addr), "r"(val)
               : "memory");
  return prev;
}

__device__ __forceinline__ float conv4_dot_h2(half c0, half c1, half c2,
                                              half xt, half2 w01, half2 w23) {
  const half2 p01 = __hmul2(__halves2half2(c0, c1), w01);
  const half2 p23 = __hmul2(__halves2half2(c2, xt), w23);
  const float2 f01 = __half22float2(p01);
  const float2 f23 = __half22float2(p23);
  float acc = __fadd_rn(0.0f, f01.x);
  acc = __fadd_rn(acc, f01.y);
  acc = __fadd_rn(acc, f23.x);
  acc = __fadd_rn(acc, f23.y);
  return acc;
}

__device__ __forceinline__ float silu_h16_f(float acc) {
  acc = __fdividef(acc, __fadd_rn(1.0f, __expf(-acc)));
  return __half2float(__float2half_rn(acc));
}

struct alignas(16) Record {
  float *committed,*checkpoint,*current;
  half *conv;
  int64_t dim_stride,token_stride;
  int ck;
};
static_assert(sizeof(Record)==64);
__device__ __forceinline__ char4 unpack(unsigned w){return *reinterpret_cast<char4*>(&w);}
struct SerialTile {
  alignas(16) float q[8][KD];
  alignas(16) float k[8][KD];
  alignas(16) float rk[REPLAY_TMAX][KD];
  alignas(16) float v[8][16];
  alignas(16) float rv[REPLAY_TMAX][16];
  alignas(16) half vseq[11][16];
  alignas(16) half vw[4][16];
  float2 gb[8];
  float2 rgb[REPLAY_TMAX];
  float kq[8];
};

template <typename TA, typename TD, int WARPS, int ROWS, bool REPLAY, int TT,
          bool FusedNorm, bool FusedConv, bool Tree, int Splits>
__global__ __launch_bounds__(WARPS * 32, (WARPS <= 4 ? 4 : 2)) void gdn_verify(
    P p, const uint4* plan, Record* capture, const TA* __restrict__ A_log, const TD* __restrict__ dt_bias) {
  constexpr int CTA_ROWS = KD/Splits;
  static_assert(Splits==8 || Splits==16);
  {
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    int n, hv, h, gqa_ratio;
    bool is_h_owner;
    if (__builtin_expect(p.hv_shift >= 0 && p.gqa_shift >= 0, 1)) {
      n = blockIdx.y >> p.hv_shift;
      hv = blockIdx.y & ((1 << p.hv_shift) - 1);
      h = hv >> p.gqa_shift;
      gqa_ratio = 1 << p.gqa_shift;
      is_h_owner = (hv & (gqa_ratio - 1)) == 0;
    } else {
      n = blockIdx.y / p.HV;
      hv = blockIdx.y - n * p.HV;
      gqa_ratio = p.HV / p.H;
      h = hv / gqa_ratio;
      is_h_owner = (hv - h * gqa_ratio) == 0;
    }

    const int bos = __ldg(p.cu + n), T = __ldg(p.cu + n + 1) - bos;
    if (!T) return;
    const int R0 = min(__ldg(p.rn + n), REPLAY_TMAX);
    if (T <= 0 && R0 <= 0) {
      if (!p.rmap) round_done(p);
      return;
    }
    const int slot0 = (0 < p.s_idx) ? __ldg(p.idx + n * p.s_idx) : -1;
    if (slot0 < 0 || slot0 >= p.num_slots) {
      if constexpr (FusedNorm) {
        const int cta_row0_pad = blockIdx.x * CTA_ROWS;
        const int Tc_pad = min(T, TT);
        if (tid < Tc_pad * CTA_ROWS) {
          const int pt = tid / CTA_ROWS, pc = tid % CTA_ROWS;
          p.o[((long long)(bos + pt) * p.HV + hv) * KD + cta_row0_pad + pc] =
              __float2half(0.0f);
        }
      }
      if (!p.rmap) round_done(p);
      return;
    }
    const int rmap_n = p.rmap ? __ldg(p.rmap + n) : 0;
    const int rs = p.rmap ? (rmap_n >> 1) : n;
    if (rs < 0 || rs >= p.nmax) {
      if (!p.rmap) round_done(p);
      return;
    }

    const int cta_row0 = blockIdx.x * CTA_ROWS;
    const int cta_vo = 2 * p.H * KD + hv * KD + cta_row0;
    const int hw = lane >> 4, l16 = lane & 15;
    constexpr int active=CTA_ROWS/2;
    const int my_row_16 = cta_row0 + (warp%active) * 2 + hw;
    const int row0 = cta_row0 + warp * ROWS;

    // Issue cold-L2 HBM state loads immediately while conv1d/L2-norm execute.
    const long long st_row_off = ((long long)hv * KD + my_row_16) * KD;
    const float4* sp = reinterpret_cast<const float4*>(
        p.state + slot0 * p.s_state + st_row_off);
    float4 st0,st1;
    if(warp<active){st0=__ldcs(sp+l16);st1=__ldcs(sp+16+l16);}

    const int Tc = min(T, TT);
    if constexpr (FusedNorm) {
      if (blockIdx.x == 0 && Tc > 0) {
        if (warp < Tc && (lane & 3) == 0) {
          prefetch_l2(p.z + (long long)(bos + warp) * p.z_row_stride +
                      (long long)hv * KD + lane * 4);
        }
        if (blockIdx.y == 0 && warp == 0 && (lane & 3) == 0) {
          prefetch_l2(reinterpret_cast<const char*>(p.norm_w) +
                      lane * (p.norm_w_f32 ? 16 : 8));
        }
      }
    }

    __shared__ SerialTile smem;
    __shared__ bool is_last_conv;

    const unsigned side =
        p.rmap ? (unsigned)(rmap_n & 1) : (__ldcg(p.ctr) & 1u);
    const long long SEQ = seq_floats(p.H, p.HV);
    float* cur = p.rbuf + ((long long)side * p.nmax + rs) * SEQ;
    const float* prv = p.rbuf + ((long long)(side ^ 1u) * p.nmax + rs) * SEQ;

    if (Tree && !blockIdx.x && !blockIdx.y && !tid) {
      int ck=__ldg(p.cks), depth=__ldg(p.ckt);
      *capture = {p.state+slot0*p.s_state, ck<0?nullptr:p.state+ck*p.s_state,cur,
                  p.conv_state+slot0*p.conv_st_seq_s,p.conv_st_dim_s,p.conv_st_tok_s,
                  ck<0?-1:depth};
    }
    if (warp < R0) {
      *reinterpret_cast<float4*>(&smem.rk[warp][lane * 4]) = __ldg(
          reinterpret_cast<const float4*>(prv + (warp * p.H + h) * KD) + lane);
      if (lane < CTA_ROWS) {
        smem.rv[warp][lane] = __ldg(prv + REPLAY_TMAX * p.H * KD +
                                    (warp * p.HV + hv) * KD + cta_row0 + lane);
      }
      if (lane == 0) {
        smem.rgb[warp] = __ldg(reinterpret_cast<const float2*>(
                                   prv + REPLAY_TMAX * (p.H + p.HV) * KD) +
                               warp * p.HV + hv);
      }
    }

    // Single-warp gating (Warp 7 lanes 0..Tc-1 -> 8x fewer MUFU warp issues).
    if (warp == 7 && lane < Tc) {
      const float negA = -__expf(tof(__ldg(A_log + hv)));
      const float dtb = tof(__ldg(dt_bias + hv));
      const float ar = __half2float(__ldg(p.a + (bos + lane) * p.lda + hv));
      const float br = __half2float(__ldg(p.b + (bos + lane) * p.ldb + hv));
      const float x = ar + dtb;
      const float sp_val = x <= 20.f ? __logf(1.f + __expf(x)) : x;
      smem.gb[lane] = make_float2(__expf(negA * sp_val),
                                  __fdividef(1.f, 1.f + __expf(-br)));
    }

    half* qk_st_base = nullptr;
    half2 qk_col12 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    half2 qk_r01 = qk_col12, qk_r23 = qk_col12, qk_r45 = qk_col12,
          qk_r67 = qk_col12;
    bool conv_ok = false;

    if (Tc > 0) {
      const bool is_k = tid >= KD;
      const int c_local = tid & (KD - 1);
      const int qk_ch = (is_k ? p.H * KD : 0) + h * KD + c_local;
      if constexpr (FusedConv) {
        const int acc_off = __ldg(p.conv_acc + n) - 1;
        conv_ok = (acc_off >= 0 && (acc_off + 2) < p.conv_state_len &&
                   (2 + Tc) <= p.conv_state_len);
        const bool w_vec4 = (p.conv_w_cs == 1) && ((p.conv_w_rs & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(p.conv_w) & 7u) == 0);
        if (warp < Tc && lane < CTA_ROWS) {
          const half vxt =
              __ldg(p.qkv + static_cast<long long>(bos + warp) * p.qkv_stride +
                    cta_vo + lane);
          if (conv_ok)
            smem.vseq[3 + warp][lane] = vxt;
          else
            smem.v[warp][lane] = __half2float(vxt);
        }
        if (conv_ok && warp < 4 && lane >= 16 && lane < 16+CTA_ROWS) {
          const int v_mc = lane - 16;
          const int v_ch = cta_vo + v_mc;
          if (warp < 3) {
            const half* vst_r =
                p.conv_state + static_cast<long long>(slot0) * p.conv_st_seq_s +
                static_cast<long long>(v_ch) * p.conv_st_dim_s;
            smem.vseq[warp][v_mc] = vst_r[(acc_off + warp) * p.conv_st_tok_s];
          } else {
            const half* vwb =
                p.conv_w + static_cast<long long>(v_ch) * p.conv_w_rs;
            if (w_vec4) {
              const uint2 vw4 = __ldg(reinterpret_cast<const uint2*>(vwb));
              const half* vwh = reinterpret_cast<const half*>(&vw4);
              smem.vw[0][v_mc] = vwh[0];
              smem.vw[1][v_mc] = vwh[1];
              smem.vw[2][v_mc] = vwh[2];
              smem.vw[3][v_mc] = vwh[3];
            } else {
              smem.vw[0][v_mc] = __ldg(vwb + 0 * p.conv_w_cs);
              smem.vw[1][v_mc] = __ldg(vwb + 1 * p.conv_w_cs);
              smem.vw[2][v_mc] = __ldg(vwb + 2 * p.conv_w_cs);
              smem.vw[3][v_mc] = __ldg(vwb + 3 * p.conv_w_cs);
            }
          }
        }
        if (conv_ok) {
          qk_st_base = p.conv_state +
                       static_cast<long long>(slot0) * p.conv_st_seq_s +
                       static_cast<long long>(qk_ch) * p.conv_st_dim_s;
          const half c0 = qk_st_base[(acc_off + 0) * p.conv_st_tok_s];
          const half c1 = qk_st_base[(acc_off + 1) * p.conv_st_tok_s];
          const half c2 = qk_st_base[(acc_off + 2) * p.conv_st_tok_s];
          qk_col12 = __halves2half2(c1, c2);
          const half* wb =
              p.conv_w + static_cast<long long>(qk_ch) * p.conv_w_rs;
          half2 w01, w23;
          if (w_vec4) {
            const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(wb));
            w01 = *reinterpret_cast<const half2*>(&w4.x);
            w23 = *reinterpret_cast<const half2*>(&w4.y);
          } else {
            w01 = __halves2half2(__ldg(wb + 0 * p.conv_w_cs),
                                 __ldg(wb + 1 * p.conv_w_cs));
            w23 = __halves2half2(__ldg(wb + 2 * p.conv_w_cs),
                                 __ldg(wb + 3 * p.conv_w_cs));
          }
          float* dst_row = is_k ? &smem.k[0][c_local] : &smem.q[0][c_local];
          const half* qkv_col =
              p.qkv + static_cast<long long>(bos) * p.qkv_stride + qk_ch;
          const half r0 = (0 < Tc) ? __ldg(qkv_col + 0LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r1 = (1 < Tc) ? __ldg(qkv_col + 1LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r2 = (2 < Tc) ? __ldg(qkv_col + 2LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r3 = (3 < Tc) ? __ldg(qkv_col + 3LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r4 = (4 < Tc) ? __ldg(qkv_col + 4LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r5 = (5 < Tc) ? __ldg(qkv_col + 5LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r6 = (6 < Tc) ? __ldg(qkv_col + 6LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r7 = (7 < Tc) ? __ldg(qkv_col + 7LL * p.qkv_stride)
                                   : __float2half(0.f);
          qk_r01 = __halves2half2(r0, r1);
          qk_r23 = __halves2half2(r2, r3);
          qk_r45 = __halves2half2(r4, r5);
          qk_r67 = __halves2half2(r6, r7);
          if constexpr(Tree){
          __shared__ half history[11][256];
          history[0][tid]=c0;history[1][tid]=c1;history[2][tid]=c2;
          history[3][tid]=r0;history[4][tid]=r1;history[5][tid]=r2;history[6][tid]=r3;
          history[7][tid]=r4;history[8][tid]=r5;history[9][tid]=r6;history[10][tid]=r7;
          // A thread owns the entire column, including its three pre-root values.
          #pragma unroll
          for(int r=0;r<8;++r){
            char4 a=unpack(__ldg(&plan[r].y));
            float z=conv4_dot_h2(history[3+a.x][tid],history[3+a.y][tid],
                                 history[3+a.z][tid],history[3+r][tid],w01,w23);
            dst_row[r*KD]=silu_h16_f(z);
          }
          }else{
          const float a0 = conv4_dot_h2(c0, c1, c2, r0, w01, w23);
          const float a1 = conv4_dot_h2(c1, c2, r0, r1, w01, w23);
          const float a2 = conv4_dot_h2(c2, r0, r1, r2, w01, w23);
          const float a3 = conv4_dot_h2(r0, r1, r2, r3, w01, w23);
          if (0 < Tc) dst_row[0 * KD] = silu_h16_f(a0);
          if (1 < Tc) dst_row[1 * KD] = silu_h16_f(a1);
          if (2 < Tc) dst_row[2 * KD] = silu_h16_f(a2);
          if (3 < Tc) dst_row[3 * KD] = silu_h16_f(a3);
          if (Tc > 4) {
            const float a4 = conv4_dot_h2(r1, r2, r3, r4, w01, w23);
            const float a5 = conv4_dot_h2(r2, r3, r4, r5, w01, w23);
            const float a6 = conv4_dot_h2(r3, r4, r5, r6, w01, w23);
            const float a7 = conv4_dot_h2(r4, r5, r6, r7, w01, w23);
            if (4 < Tc) dst_row[4 * KD] = silu_h16_f(a4);
            if (5 < Tc) dst_row[5 * KD] = silu_h16_f(a5);
            if (6 < Tc) dst_row[6 * KD] = silu_h16_f(a6);
            if (7 < Tc) dst_row[7 * KD] = silu_h16_f(a7);
          }
          }
        } else {
          for (int t = 0; t < Tc; ++t) {
            const float vf = __half2float(
                __ldg(p.qkv + static_cast<long long>(bos + t) * p.qkv_stride +
                      qk_ch));
            if (is_k)
              smem.k[t][c_local] = vf;
            else
              smem.q[t][c_local] = vf;
          }
        }
      } else {
        if (warp < Tc && lane < CTA_ROWS) {
          smem.v[warp][lane] = __half2float(
              __ldg(p.qkv + static_cast<long long>(bos + warp) * p.qkv_stride +
                    cta_vo + lane));
        }
        for (int t = 0; t < Tc; ++t) {
          const float vf = __half2float(__ldg(
              p.qkv + static_cast<long long>(bos + t) * p.qkv_stride + qk_ch));
          if (is_k)
            smem.k[t][c_local] = vf;
          else
            smem.q[t][c_local] = vf;
        }
      }
      __syncthreads();

      if constexpr (FusedConv) {
        if (conv_ok && tid == 0) {
          const unsigned total_h_ctas =
              gridDim.x * static_cast<unsigned>(gqa_ratio);
          const unsigned key_idx = static_cast<unsigned>(n * p.H + h);
          const unsigned prev = atomicAdd(&g_gdn_verify_conv_done[key_idx], 1u);
          is_last_conv = (prev == total_h_ctas - 1u);
          if (is_last_conv) g_gdn_verify_conv_done[key_idx] = 0u;
        }
      }

      if (warp < Tc) {
        if constexpr (FusedConv) {
          if (conv_ok && lane < CTA_ROWS) {
            const half2 vw01 =
                __halves2half2(smem.vw[0][lane], smem.vw[1][lane]);
            const half2 vw23 =
                __halves2half2(smem.vw[2][lane], smem.vw[3][lane]);
            char4 a;
            if constexpr(Tree) a=unpack(__ldg(&plan[warp].y));
            else a=make_char4(warp-3,warp-2,warp-1,0);
            smem.v[warp][lane] = silu_h16_f(conv4_dot_h2(
                smem.vseq[3+a.x][lane], smem.vseq[3+a.y][lane],
                smem.vseq[3+a.z][lane], smem.vseq[warp + 3][lane], vw01,
                vw23));
          }
        }
        const float4 q4 =
            *reinterpret_cast<const float4*>(&smem.q[warp][lane * 4]);
        const float4 k4 =
            *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]);
        float sq =
            fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
        float sk =
            fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
        float skq =
            fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
          sq += __shfl_xor_sync(0xffffffffu, sq, s);
          sk += __shfl_xor_sync(0xffffffffu, sk, s);
          skq += __shfl_xor_sync(0xffffffffu, skq, s);
        }
        const float rq = rsqrtf(sq + 1e-6f) * p.scale, rk = rsqrtf(sk + 1e-6f);
        if (lane == 0) smem.kq[warp] = skq * rq * rk;
        *reinterpret_cast<float4*>(&smem.q[warp][lane * 4]) =
            make_float4(q4.x * rq, q4.y * rq, q4.z * rq, q4.w * rq);
        *reinterpret_cast<float4*>(&smem.k[warp][lane * 4]) =
            make_float4(k4.x * rk, k4.y * rk, k4.z * rk, k4.w * rk);
      }
    }
    __syncthreads();

    if(warp<active){
    const int ckt_n = p.ckt ? __ldg(p.ckt + n) : -1;
    const int cks_n = p.ckt ? __ldg(p.cks + n) : -1;

    // Serial 16-lane Replay recurrence (zero Gram barrier, 4-stage
    // SHFL)
    if (R0 > 0) {
#pragma unroll 1
      for (int t=0; t<R0; ++t) {
        const float2 rgb = smem.rgb[t];
        const float4 ka =
            *reinterpret_cast<const float4*>(&smem.rk[t][l16 * 4]);
        const float4 kb =
            *reinterpret_cast<const float4*>(&smem.rk[t][64 + l16 * 4]);
        float d = fmaf(st0.x, ka.x,
                       fmaf(st0.y, ka.y, fmaf(st0.z, ka.z, st0.w * ka.w))) +
                  fmaf(st1.x, kb.x,
                       fmaf(st1.y, kb.y, fmaf(st1.z, kb.z, st1.w * kb.w)));
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) d += __shfl_xor_sync(0xffffffffu, d, s);
        const float u = (smem.rv[t][warp * 2 + hw] - rgb.x * d) * rgb.y;
        st0.x = fmaf(u, ka.x, rgb.x * st0.x);
        st0.y = fmaf(u, ka.y, rgb.x * st0.y);
        st0.z = fmaf(u, ka.z, rgb.x * st0.z);
        st0.w = fmaf(u, ka.w, rgb.x * st0.w);
        st1.x = fmaf(u, kb.x, rgb.x * st1.x);
        st1.y = fmaf(u, kb.y, rgb.x * st1.y);
        st1.z = fmaf(u, kb.z, rgb.x * st1.z);
        st1.w = fmaf(u, kb.w, rgb.x * st1.w);
      }
      const int rcs = (ckt_n < 0 && p.ckt) ? cks_n : -1;
      stcs_f4(
          reinterpret_cast<float4*>(p.state + slot0 * p.s_state + st_row_off) +
              l16,
          st0);
      stcs_f4(
          reinterpret_cast<float4*>(p.state + slot0 * p.s_state + st_row_off) +
              16 + l16,
          st1);
      if (rcs >= 0) {
        stcs_f4(
            reinterpret_cast<float4*>(p.state + rcs * p.s_state + st_row_off) +
                l16,
            st0);
        stcs_f4(
            reinterpret_cast<float4*>(p.state + rcs * p.s_state + st_row_off) +
                16 + l16,
            st1);
      }
    }

    // Serial 16-lane Verify recurrence with direct stcg_half2 output
    auto emit_o_h2 = [&](int t_idx, float v0, float v1) {
      half* o_ptr = p.o + ((long long)(bos + t_idx) * p.HV + hv) * KD + row0;
      const half2 h2 = __floats2half2_rn(v0, v1);
      if constexpr (FusedNorm)
        stcg_half2(o_ptr, h2);
      else
        *reinterpret_cast<half2*>(o_ptr) = h2;
    };

    if constexpr(Tree){
      float4 a0s,b0s,a1s,b1s;
      const unsigned visit=__ldg(&plan[lane&7].w);
      #pragma unroll 1
      for(int step=0;step<8;++step){
        const unsigned order=__shfl_sync(0xffffffffu,visit,step);
        const int row=order&255,load=(order>>8)&255,save=(order>>16)&255;
        if(load==0){st0=a0s;st1=b0s;}
        if(load==1){st0=a1s;st1=b1s;}
      const float2 gb = smem.gb[row];
      const float kq = smem.kq[row];
      const float4 qa = *reinterpret_cast<const float4*>(&smem.q[row][l16 * 4]);
      const float4 qb =
          *reinterpret_cast<const float4*>(&smem.q[row][64 + l16 * 4]);
      const float4 ka = *reinterpret_cast<const float4*>(&smem.k[row][l16 * 4]);
      const float4 kb =
          *reinterpret_cast<const float4*>(&smem.k[row][64 + l16 * 4]);
      float d =
          fmaf(st0.x, ka.x,
               fmaf(st0.y, ka.y, fmaf(st0.z, ka.z, st0.w * ka.w))) +
          fmaf(st1.x, kb.x, fmaf(st1.y, kb.y, fmaf(st1.z, kb.z, st1.w * kb.w)));
      float oq =
          fmaf(st0.x, qa.x,
               fmaf(st0.y, qa.y, fmaf(st0.z, qa.z, st0.w * qa.w))) +
          fmaf(st1.x, qb.x, fmaf(st1.y, qb.y, fmaf(st1.z, qb.z, st1.w * qb.w)));
#pragma unroll
      for (int s = 8; s > 0; s >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, s);
        oq += __shfl_xor_sync(0xffffffffu, oq, s);
      }
      const float u = (smem.v[row][warp * 2 + hw] - gb.x * d) * gb.y;
      const float ov = fmaf(u, kq, gb.x * oq);
      const float ov_hi = __shfl_xor_sync(0xffffffffu, ov, 16);
      if (lane == 0) emit_o_h2(row, ov, ov_hi);
      {
        st0.x = fmaf(u, ka.x, gb.x * st0.x);
        st0.y = fmaf(u, ka.y, gb.x * st0.y);
        st0.z = fmaf(u, ka.z, gb.x * st0.z);
        st0.w = fmaf(u, ka.w, gb.x * st0.w);
        st1.x = fmaf(u, kb.x, gb.x * st1.x);
        st1.y = fmaf(u, kb.y, gb.x * st1.y);
        st1.z = fmaf(u, kb.z, gb.x * st1.z);
        st1.w = fmaf(u, kb.w, gb.x * st1.w);
      }

        if(save==0){a0s=st0;b0s=st1;}
        if(save==1){a1s=st0;b1s=st1;}
      }
    }else{
    for (int tv=0; tv < Tc; ++tv) {
      const float2 gb = smem.gb[tv];
      const float kq = smem.kq[tv];
      const bool ck = (ckt_n == tv) && (cks_n >= 0);
      const bool need_hs = (tv + 1 < Tc) || ck;
      const float4 qa = *reinterpret_cast<const float4*>(&smem.q[tv][l16 * 4]);
      const float4 qb =
          *reinterpret_cast<const float4*>(&smem.q[tv][64 + l16 * 4]);
      const float4 ka = *reinterpret_cast<const float4*>(&smem.k[tv][l16 * 4]);
      const float4 kb =
          *reinterpret_cast<const float4*>(&smem.k[tv][64 + l16 * 4]);
      float d =
          fmaf(st0.x, ka.x,
               fmaf(st0.y, ka.y, fmaf(st0.z, ka.z, st0.w * ka.w))) +
          fmaf(st1.x, kb.x, fmaf(st1.y, kb.y, fmaf(st1.z, kb.z, st1.w * kb.w)));
      float oq =
          fmaf(st0.x, qa.x,
               fmaf(st0.y, qa.y, fmaf(st0.z, qa.z, st0.w * qa.w))) +
          fmaf(st1.x, qb.x, fmaf(st1.y, qb.y, fmaf(st1.z, qb.z, st1.w * qb.w)));
#pragma unroll
      for (int s = 8; s > 0; s >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, s);
        oq += __shfl_xor_sync(0xffffffffu, oq, s);
      }
      const float u = (smem.v[tv][warp * 2 + hw] - gb.x * d) * gb.y;
      const float ov = fmaf(u, kq, gb.x * oq);
      const float ov_hi = __shfl_xor_sync(0xffffffffu, ov, 16);
      if (lane == 0) emit_o_h2(tv, ov, ov_hi);
      if (need_hs) {
        st0.x = fmaf(u, ka.x, gb.x * st0.x);
        st0.y = fmaf(u, ka.y, gb.x * st0.y);
        st0.z = fmaf(u, ka.z, gb.x * st0.z);
        st0.w = fmaf(u, ka.w, gb.x * st0.w);
        st1.x = fmaf(u, kb.x, gb.x * st1.x);
        st1.y = fmaf(u, kb.y, gb.x * st1.y);
        st1.z = fmaf(u, kb.z, gb.x * st1.z);
        st1.w = fmaf(u, kb.w, gb.x * st1.w);
        if (ck) {
          stcs_f4(reinterpret_cast<float4*>(p.state + cks_n * p.s_state +
                                            st_row_off) +
                      l16,
                  st0);
          stcs_f4(reinterpret_cast<float4*>(p.state + cks_n * p.s_state +
                                            st_row_off) +
                      16 + l16,
                  st1);
        }
      }
    }

    }
    } // active state warps
    if constexpr (FusedNorm) {
      if (Tc > 0) {
        __syncthreads();
        __shared__ bool is_last;
        if (tid == 0) {
          const unsigned prev =
              atomic_add_acq_rel_gpu(&g_gdn_verify_norm_done[blockIdx.y], 1u);
          is_last = (prev == gridDim.x - 1u);
          if (is_last) g_gdn_verify_norm_done[blockIdx.y] = 0u;
        }
        __syncthreads();
        if (is_last) {
          gdn_verify_run_fused_norm(p, bos, Tc, hv, warp, lane, WARPS);
        }
      }
    }

    // Deferred non-critical global stores (overlapped with FusedNorm on 7/8
    // CTAs).
    if (Tc > 0) {
      constexpr int groups=CTA_ROWS/4;
      if (tid < Tc * groups) {
        const int vt = tid/groups, vc4 = (tid%groups)*4;
        stcs_f4(
            reinterpret_cast<float4*>(cur + REPLAY_TMAX * p.H * KD +
                                      (vt * p.HV + hv) * KD + cta_row0 + vc4),
            *reinterpret_cast<const float4*>(&smem.v[vt][vc4]));
      }
      if (blockIdx.x == 0 && warp < Tc) {
        if (is_h_owner) {
          stcs_f4(reinterpret_cast<float4*>(cur + (warp * p.H + h) * KD) + lane,
                  *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]));
        }
        if (lane == 0) {
          stcs_f2(
              reinterpret_cast<float2*>(cur + REPLAY_TMAX * (p.H + p.HV) * KD) +
                  warp * p.HV + hv,
              smem.gb[warp]);
        }
      }
      if constexpr (FusedConv) {
        if (conv_ok) {
          if (warp < Tc && lane < CTA_ROWS) {
            half* vst = p.conv_state +
                        static_cast<long long>(slot0) * p.conv_st_seq_s +
                        static_cast<long long>(cta_vo + lane) * p.conv_st_dim_s;
            vst[(2 + warp) * p.conv_st_tok_s] = smem.vseq[warp + 3][lane];
            if (warp == 0) {
              vst[0 * p.conv_st_tok_s] = smem.vseq[1][lane];
              vst[1 * p.conv_st_tok_s] = smem.vseq[2][lane];
            }
          }
          if (is_last_conv) {
            auto st_qk = [&](int p2, half2 r2) {
              const int t0 = p2 * 2;
              if (p.conv_st_tok_s == 1 &&
                  ((reinterpret_cast<uintptr_t>(qk_st_base) & 3u) == 0)) {
                if (t0 + 1 < Tc)
                  *reinterpret_cast<half2*>(qk_st_base + 2 + t0) = r2;
                else if (t0 < Tc)
                  qk_st_base[2 + t0] = __low2half(r2);
              } else {
                if (t0 < Tc)
                  qk_st_base[(2 + t0) * p.conv_st_tok_s] = __low2half(r2);
                if (t0 + 1 < Tc)
                  qk_st_base[(3 + t0) * p.conv_st_tok_s] = __high2half(r2);
              }
            };
            if (p.conv_st_tok_s == 1 &&
                ((reinterpret_cast<uintptr_t>(qk_st_base) & 3u) == 0)) {
              *reinterpret_cast<half2*>(qk_st_base + 0) = qk_col12;
            } else {
              qk_st_base[0 * p.conv_st_tok_s] = __low2half(qk_col12);
              qk_st_base[1 * p.conv_st_tok_s] = __high2half(qk_col12);
            }
            st_qk(0, qk_r01);
            st_qk(1, qk_r23);
            st_qk(2, qk_r45);
            st_qk(3, qk_r67);
          }
        }
      }
    }
    if (!p.rmap) round_done(p);
  }
}
template <typename TA, typename TD, int WARPS, int ROWS, bool REPLAY, int TT,
          bool FusedNorm, bool FusedConv, bool Tree, int Splits>
__global__ __launch_bounds__(512,1) void gdn_verify_overlap(
    P p, const uint4* plan, Record* capture, const TA* __restrict__ A_log, const TD* __restrict__ dt_bias) {
  constexpr int CTA_ROWS = KD/Splits;
  static_assert(Splits==8 || Splits==16);
  {
    const int tid=threadIdx.x&255, warp=tid>>5, lane=tid&31;
    const bool state_team=threadIdx.x<256;
    const int n=0,hv=blockIdx.y,h=hv/2,gqa_ratio=2;
    const bool is_h_owner=!(hv&1);
    const int bos = __ldg(p.cu + n), T = __ldg(p.cu + n + 1) - bos;
    if (!T) return;
    const int R0 = min(__ldg(p.rn + n), REPLAY_TMAX);
    if (T <= 0 && R0 <= 0) {
      return;
    }
    const int slot0 = (0 < p.s_idx) ? __ldg(p.idx + n * p.s_idx) : -1;
    if (slot0 < 0 || slot0 >= p.num_slots) {
      if constexpr (FusedNorm) {
        const int cta_row0_pad = blockIdx.x * CTA_ROWS;
        const int Tc_pad = min(T, TT);
        if (state_team && tid < Tc_pad * CTA_ROWS) {
          const int pt = tid / CTA_ROWS, pc = tid % CTA_ROWS;
          p.o[((long long)(bos + pt) * p.HV + hv) * KD + cta_row0_pad + pc] =
              __float2half(0.0f);
        }
      }
      return;
    }
    const int rmap_n = __ldg(p.rmap);
    const int rs = rmap_n >> 1;
    if (rs < 0 || rs >= p.nmax) {
      return;
    }

    const int cta_row0 = blockIdx.x * CTA_ROWS;
    const int cta_vo = 2 * p.H * KD + hv * KD + cta_row0;
    const int hw = lane >> 4, l16 = lane & 15;
    constexpr int active=CTA_ROWS/2;
    const int my_row_16 = cta_row0 + (warp%active) * 2 + hw;
    const int row0 = cta_row0 + warp * ROWS;

    // Issue cold-L2 HBM state loads immediately while conv1d/L2-norm execute.
    const long long st_row_off = ((long long)hv * KD + my_row_16) * KD;
    const float4* sp = reinterpret_cast<const float4*>(
        p.state + slot0 * p.s_state + st_row_off);
    float4 st0,st1;
    if(state_team){st0=__ldcs(sp+l16);st1=__ldcs(sp+16+l16);}

    const int Tc = min(T, TT);
    if constexpr (FusedNorm) {
      if (!state_team && blockIdx.x == 0 && Tc > 0) {
        if (warp < Tc && (lane & 3) == 0) {
          prefetch_l2(p.z + (long long)(bos + warp) * p.z_row_stride +
                      (long long)hv * KD + lane * 4);
        }
        if (blockIdx.y == 0 && warp == 0 && (lane & 3) == 0) {
          prefetch_l2(reinterpret_cast<const char*>(p.norm_w) +
                      lane * (p.norm_w_f32 ? 16 : 8));
        }
      }
    }

    __shared__ SerialTile smem;
    __shared__ bool is_last_conv;

    const unsigned side =
        unsigned(rmap_n&1);
    const long long SEQ = seq_floats(p.H, p.HV);
    float* cur = p.rbuf + ((long long)side * p.nmax + rs) * SEQ;
    const float* prv = p.rbuf + ((long long)(side ^ 1u) * p.nmax + rs) * SEQ;

    if (!blockIdx.x && !blockIdx.y && !threadIdx.x) {
      int ck=__ldg(p.cks), depth=__ldg(p.ckt);
      *capture = {p.state+slot0*p.s_state, ck<0?nullptr:p.state+ck*p.s_state,cur,
                  p.conv_state+slot0*p.conv_st_seq_s,p.conv_st_dim_s,p.conv_st_tok_s,
                  ck<0?-1:depth};
    }
    half* qk_st_base = nullptr;
    half2 qk_col12 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    half2 qk_r01 = qk_col12, qk_r23 = qk_col12, qk_r45 = qk_col12,
          qk_r67 = qk_col12;
    bool conv_ok = false;

    if(state_team){
    if (warp < R0) {
      *reinterpret_cast<float4*>(&smem.rk[warp][lane * 4]) = __ldg(
          reinterpret_cast<const float4*>(prv + (warp * p.H + h) * KD) + lane);
      if (lane < CTA_ROWS) {
        smem.rv[warp][lane] = __ldg(prv + REPLAY_TMAX * p.H * KD +
                                    (warp * p.HV + hv) * KD + cta_row0 + lane);
      }
      if (lane == 0) {
        smem.rgb[warp] = __ldg(reinterpret_cast<const float2*>(
                                   prv + REPLAY_TMAX * (p.H + p.HV) * KD) +
                               warp * p.HV + hv);
      }
    }

      asm volatile("bar.sync 2,256;" ::: "memory");
    const int ckt_n = p.ckt ? __ldg(p.ckt + n) : -1;
    const int cks_n = p.ckt ? __ldg(p.cks + n) : -1;

    // Serial 16-lane Replay recurrence (zero Gram barrier, 4-stage
    // SHFL)
    if (R0 > 0) {
#pragma unroll 2
      for (int t=0; t<R0; ++t) {
        const float2 rgb = smem.rgb[t];
        const float4 ka =
            *reinterpret_cast<const float4*>(&smem.rk[t][l16 * 4]);
        const float4 kb =
            *reinterpret_cast<const float4*>(&smem.rk[t][64 + l16 * 4]);
        float d = fmaf(st0.x, ka.x,
                       fmaf(st0.y, ka.y, fmaf(st0.z, ka.z, st0.w * ka.w))) +
                  fmaf(st1.x, kb.x,
                       fmaf(st1.y, kb.y, fmaf(st1.z, kb.z, st1.w * kb.w)));
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) d += __shfl_xor_sync(0xffffffffu, d, s);
        const float u = (smem.rv[t][warp * 2 + hw] - rgb.x * d) * rgb.y;
        st0.x = fmaf(u, ka.x, rgb.x * st0.x);
        st0.y = fmaf(u, ka.y, rgb.x * st0.y);
        st0.z = fmaf(u, ka.z, rgb.x * st0.z);
        st0.w = fmaf(u, ka.w, rgb.x * st0.w);
        st1.x = fmaf(u, kb.x, rgb.x * st1.x);
        st1.y = fmaf(u, kb.y, rgb.x * st1.y);
        st1.z = fmaf(u, kb.z, rgb.x * st1.z);
        st1.w = fmaf(u, kb.w, rgb.x * st1.w);
      }
      const int rcs = (ckt_n < 0 && p.ckt) ? cks_n : -1;
      stcs_f4(
          reinterpret_cast<float4*>(p.state + slot0 * p.s_state + st_row_off) +
              l16,
          st0);
      stcs_f4(
          reinterpret_cast<float4*>(p.state + slot0 * p.s_state + st_row_off) +
              16 + l16,
          st1);
      if (rcs >= 0) {
        stcs_f4(
            reinterpret_cast<float4*>(p.state + rcs * p.s_state + st_row_off) +
                l16,
            st0);
        stcs_f4(
            reinterpret_cast<float4*>(p.state + rcs * p.s_state + st_row_off) +
                16 + l16,
            st1);
      }
    }

    }else{
    // Single-warp gating (Warp 7 lanes 0..Tc-1 -> 8x fewer MUFU warp issues).
    if (warp == 7 && lane < Tc) {
      const float negA = -__expf(tof(__ldg(A_log + hv)));
      const float dtb = tof(__ldg(dt_bias + hv));
      const float ar = __half2float(__ldg(p.a + (bos + lane) * p.lda + hv));
      const float br = __half2float(__ldg(p.b + (bos + lane) * p.ldb + hv));
      const float x = ar + dtb;
      const float sp_val = x <= 20.f ? __logf(1.f + __expf(x)) : x;
      smem.gb[lane] = make_float2(__expf(negA * sp_val),
                                  __fdividef(1.f, 1.f + __expf(-br)));
    }

    if (Tc > 0) {
      const bool is_k = tid >= KD;
      const int c_local = tid & (KD - 1);
      const int qk_ch = (is_k ? p.H * KD : 0) + h * KD + c_local;
      if constexpr (FusedConv) {
        const int acc_off = __ldg(p.conv_acc + n) - 1;
        conv_ok = (acc_off >= 0 && (acc_off + 2) < p.conv_state_len &&
                   (2 + Tc) <= p.conv_state_len);
        const bool w_vec4 = (p.conv_w_cs == 1) && ((p.conv_w_rs & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(p.conv_w) & 7u) == 0);
        if (warp < Tc && lane < CTA_ROWS) {
          const half vxt =
              __ldg(p.qkv + static_cast<long long>(bos + warp) * p.qkv_stride +
                    cta_vo + lane);
          if (conv_ok)
            smem.vseq[3 + warp][lane] = vxt;
          else
            smem.v[warp][lane] = __half2float(vxt);
        }
        if (conv_ok && warp < 4 && lane >= 16 && lane < 16+CTA_ROWS) {
          const int v_mc = lane - 16;
          const int v_ch = cta_vo + v_mc;
          if (warp < 3) {
            const half* vst_r =
                p.conv_state + static_cast<long long>(slot0) * p.conv_st_seq_s +
                static_cast<long long>(v_ch) * p.conv_st_dim_s;
            smem.vseq[warp][v_mc] = vst_r[(acc_off + warp) * p.conv_st_tok_s];
          } else {
            const half* vwb =
                p.conv_w + static_cast<long long>(v_ch) * p.conv_w_rs;
            if (w_vec4) {
              const uint2 vw4 = __ldg(reinterpret_cast<const uint2*>(vwb));
              const half* vwh = reinterpret_cast<const half*>(&vw4);
              smem.vw[0][v_mc] = vwh[0];
              smem.vw[1][v_mc] = vwh[1];
              smem.vw[2][v_mc] = vwh[2];
              smem.vw[3][v_mc] = vwh[3];
            } else {
              smem.vw[0][v_mc] = __ldg(vwb + 0 * p.conv_w_cs);
              smem.vw[1][v_mc] = __ldg(vwb + 1 * p.conv_w_cs);
              smem.vw[2][v_mc] = __ldg(vwb + 2 * p.conv_w_cs);
              smem.vw[3][v_mc] = __ldg(vwb + 3 * p.conv_w_cs);
            }
          }
        }
        if (conv_ok) {
          qk_st_base = p.conv_state +
                       static_cast<long long>(slot0) * p.conv_st_seq_s +
                       static_cast<long long>(qk_ch) * p.conv_st_dim_s;
          const half c0 = qk_st_base[(acc_off + 0) * p.conv_st_tok_s];
          const half c1 = qk_st_base[(acc_off + 1) * p.conv_st_tok_s];
          const half c2 = qk_st_base[(acc_off + 2) * p.conv_st_tok_s];
          qk_col12 = __halves2half2(c1, c2);
          const half* wb =
              p.conv_w + static_cast<long long>(qk_ch) * p.conv_w_rs;
          half2 w01, w23;
          if (w_vec4) {
            const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(wb));
            w01 = *reinterpret_cast<const half2*>(&w4.x);
            w23 = *reinterpret_cast<const half2*>(&w4.y);
          } else {
            w01 = __halves2half2(__ldg(wb + 0 * p.conv_w_cs),
                                 __ldg(wb + 1 * p.conv_w_cs));
            w23 = __halves2half2(__ldg(wb + 2 * p.conv_w_cs),
                                 __ldg(wb + 3 * p.conv_w_cs));
          }
          float* dst_row = is_k ? &smem.k[0][c_local] : &smem.q[0][c_local];
          const half* qkv_col =
              p.qkv + static_cast<long long>(bos) * p.qkv_stride + qk_ch;
          const half r0 = (0 < Tc) ? __ldg(qkv_col + 0LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r1 = (1 < Tc) ? __ldg(qkv_col + 1LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r2 = (2 < Tc) ? __ldg(qkv_col + 2LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r3 = (3 < Tc) ? __ldg(qkv_col + 3LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r4 = (4 < Tc) ? __ldg(qkv_col + 4LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r5 = (5 < Tc) ? __ldg(qkv_col + 5LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r6 = (6 < Tc) ? __ldg(qkv_col + 6LL * p.qkv_stride)
                                   : __float2half(0.f);
          const half r7 = (7 < Tc) ? __ldg(qkv_col + 7LL * p.qkv_stride)
                                   : __float2half(0.f);
          qk_r01 = __halves2half2(r0, r1);
          qk_r23 = __halves2half2(r2, r3);
          qk_r45 = __halves2half2(r4, r5);
          qk_r67 = __halves2half2(r6, r7);
          if constexpr(Tree){
          __shared__ half history[11][256];
          history[0][tid]=c0;history[1][tid]=c1;history[2][tid]=c2;
          history[3][tid]=r0;history[4][tid]=r1;history[5][tid]=r2;history[6][tid]=r3;
          history[7][tid]=r4;history[8][tid]=r5;history[9][tid]=r6;history[10][tid]=r7;
          // A thread owns the entire column, including its three pre-root values.
          #pragma unroll
          for(int r=0;r<8;++r){
            char4 a=unpack(__ldg(&plan[r].y));
            float z=conv4_dot_h2(history[3+a.x][tid],history[3+a.y][tid],
                                 history[3+a.z][tid],history[3+r][tid],w01,w23);
            dst_row[r*KD]=silu_h16_f(z);
          }
          }else{
          const float a0 = conv4_dot_h2(c0, c1, c2, r0, w01, w23);
          const float a1 = conv4_dot_h2(c1, c2, r0, r1, w01, w23);
          const float a2 = conv4_dot_h2(c2, r0, r1, r2, w01, w23);
          const float a3 = conv4_dot_h2(r0, r1, r2, r3, w01, w23);
          if (0 < Tc) dst_row[0 * KD] = silu_h16_f(a0);
          if (1 < Tc) dst_row[1 * KD] = silu_h16_f(a1);
          if (2 < Tc) dst_row[2 * KD] = silu_h16_f(a2);
          if (3 < Tc) dst_row[3 * KD] = silu_h16_f(a3);
          if (Tc > 4) {
            const float a4 = conv4_dot_h2(r1, r2, r3, r4, w01, w23);
            const float a5 = conv4_dot_h2(r2, r3, r4, r5, w01, w23);
            const float a6 = conv4_dot_h2(r3, r4, r5, r6, w01, w23);
            const float a7 = conv4_dot_h2(r4, r5, r6, r7, w01, w23);
            if (4 < Tc) dst_row[4 * KD] = silu_h16_f(a4);
            if (5 < Tc) dst_row[5 * KD] = silu_h16_f(a5);
            if (6 < Tc) dst_row[6 * KD] = silu_h16_f(a6);
            if (7 < Tc) dst_row[7 * KD] = silu_h16_f(a7);
          }
          }
        } else {
          for (int t = 0; t < Tc; ++t) {
            const float vf = __half2float(
                __ldg(p.qkv + static_cast<long long>(bos + t) * p.qkv_stride +
                      qk_ch));
            if (is_k)
              smem.k[t][c_local] = vf;
            else
              smem.q[t][c_local] = vf;
          }
        }
      } else {
        if (warp < Tc && lane < CTA_ROWS) {
          smem.v[warp][lane] = __half2float(
              __ldg(p.qkv + static_cast<long long>(bos + warp) * p.qkv_stride +
                    cta_vo + lane));
        }
        for (int t = 0; t < Tc; ++t) {
          const float vf = __half2float(__ldg(
              p.qkv + static_cast<long long>(bos + t) * p.qkv_stride + qk_ch));
          if (is_k)
            smem.k[t][c_local] = vf;
          else
            smem.q[t][c_local] = vf;
        }
      }
      asm volatile("bar.sync 1,256;" ::: "memory");

      if constexpr (FusedConv) {
        if (conv_ok && tid == 0) {
          const unsigned total_h_ctas =
              gridDim.x * static_cast<unsigned>(gqa_ratio);
          const unsigned key_idx = static_cast<unsigned>(n * p.H + h);
          const unsigned prev = atomicAdd(&g_gdn_verify_conv_done[key_idx], 1u);
          is_last_conv = (prev == total_h_ctas - 1u);
          if (is_last_conv) g_gdn_verify_conv_done[key_idx] = 0u;
        }
      }

      if (warp < Tc) {
        if constexpr (FusedConv) {
          if (conv_ok && lane < CTA_ROWS) {
            const half2 vw01 =
                __halves2half2(smem.vw[0][lane], smem.vw[1][lane]);
            const half2 vw23 =
                __halves2half2(smem.vw[2][lane], smem.vw[3][lane]);
            char4 a;
            if constexpr(Tree) a=unpack(__ldg(&plan[warp].y));
            else a=make_char4(warp-3,warp-2,warp-1,0);
            smem.v[warp][lane] = silu_h16_f(conv4_dot_h2(
                smem.vseq[3+a.x][lane], smem.vseq[3+a.y][lane],
                smem.vseq[3+a.z][lane], smem.vseq[warp + 3][lane], vw01,
                vw23));
          }
        }
        const float4 q4 =
            *reinterpret_cast<const float4*>(&smem.q[warp][lane * 4]);
        const float4 k4 =
            *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]);
        float sq =
            fmaf(q4.x, q4.x, fmaf(q4.y, q4.y, fmaf(q4.z, q4.z, q4.w * q4.w)));
        float sk =
            fmaf(k4.x, k4.x, fmaf(k4.y, k4.y, fmaf(k4.z, k4.z, k4.w * k4.w)));
        float skq =
            fmaf(q4.x, k4.x, fmaf(q4.y, k4.y, fmaf(q4.z, k4.z, q4.w * k4.w)));
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
          sq += __shfl_xor_sync(0xffffffffu, sq, s);
          sk += __shfl_xor_sync(0xffffffffu, sk, s);
          skq += __shfl_xor_sync(0xffffffffu, skq, s);
        }
        const float rq = rsqrtf(sq + 1e-6f) * p.scale, rk = rsqrtf(sk + 1e-6f);
        if (lane == 0) smem.kq[warp] = skq * rq * rk;
        *reinterpret_cast<float4*>(&smem.q[warp][lane * 4]) =
            make_float4(q4.x * rq, q4.y * rq, q4.z * rq, q4.w * rq);
        *reinterpret_cast<float4*>(&smem.k[warp][lane * 4]) =
            make_float4(k4.x * rk, k4.y * rk, k4.z * rk, k4.w * rk);
      }
    }
    }
    __syncthreads();
    if(state_team){
    // Serial 16-lane Verify recurrence with direct stcg_half2 output
    auto emit_o_h2 = [&](int t_idx, float v0, float v1) {
      half* o_ptr = p.o + ((long long)(bos + t_idx) * p.HV + hv) * KD + row0;
      const half2 h2 = __floats2half2_rn(v0, v1);
      if constexpr (FusedNorm)
        stcg_half2(o_ptr, h2);
      else
        *reinterpret_cast<half2*>(o_ptr) = h2;
    };

    if constexpr(Tree){
      float4 a0s,b0s,a1s,b1s;
      const unsigned visit=__ldg(&plan[lane&7].w);
      #pragma unroll 2
      for(int step=0;step<8;++step){
        const unsigned order=__shfl_sync(0xffffffffu,visit,step);
        const int row=order&255,load=(order>>8)&255,save=(order>>16)&255;
        if(load==0){st0=a0s;st1=b0s;}
        if(load==1){st0=a1s;st1=b1s;}
      const float2 gb = smem.gb[row];
      const float kq = smem.kq[row];
      const float4 qa = *reinterpret_cast<const float4*>(&smem.q[row][l16 * 4]);
      const float4 qb =
          *reinterpret_cast<const float4*>(&smem.q[row][64 + l16 * 4]);
      const float4 ka = *reinterpret_cast<const float4*>(&smem.k[row][l16 * 4]);
      const float4 kb =
          *reinterpret_cast<const float4*>(&smem.k[row][64 + l16 * 4]);
      float d =
          fmaf(st0.x, ka.x,
               fmaf(st0.y, ka.y, fmaf(st0.z, ka.z, st0.w * ka.w))) +
          fmaf(st1.x, kb.x, fmaf(st1.y, kb.y, fmaf(st1.z, kb.z, st1.w * kb.w)));
      float oq =
          fmaf(st0.x, qa.x,
               fmaf(st0.y, qa.y, fmaf(st0.z, qa.z, st0.w * qa.w))) +
          fmaf(st1.x, qb.x, fmaf(st1.y, qb.y, fmaf(st1.z, qb.z, st1.w * qb.w)));
#pragma unroll
      for (int s = 8; s > 0; s >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, s);
        oq += __shfl_xor_sync(0xffffffffu, oq, s);
      }
      const float u = (smem.v[row][warp * 2 + hw] - gb.x * d) * gb.y;
      const float ov = fmaf(u, kq, gb.x * oq);
      const float ov_hi = __shfl_xor_sync(0xffffffffu, ov, 16);
      if (lane == 0) emit_o_h2(row, ov, ov_hi);
      {
        st0.x = fmaf(u, ka.x, gb.x * st0.x);
        st0.y = fmaf(u, ka.y, gb.x * st0.y);
        st0.z = fmaf(u, ka.z, gb.x * st0.z);
        st0.w = fmaf(u, ka.w, gb.x * st0.w);
        st1.x = fmaf(u, kb.x, gb.x * st1.x);
        st1.y = fmaf(u, kb.y, gb.x * st1.y);
        st1.z = fmaf(u, kb.z, gb.x * st1.z);
        st1.w = fmaf(u, kb.w, gb.x * st1.w);
      }

        if(save==0){a0s=st0;b0s=st1;}
        if(save==1){a1s=st0;b1s=st1;}
      }
    }
    }else{
    // Deferred non-critical global stores (overlapped with FusedNorm on 7/8
    // CTAs).
    if (Tc > 0) {
      constexpr int groups=CTA_ROWS/4;
      if (tid < Tc * groups) {
        const int vt = tid/groups, vc4 = (tid%groups)*4;
        stcs_f4(
            reinterpret_cast<float4*>(cur + REPLAY_TMAX * p.H * KD +
                                      (vt * p.HV + hv) * KD + cta_row0 + vc4),
            *reinterpret_cast<const float4*>(&smem.v[vt][vc4]));
      }
      if (blockIdx.x == 0 && warp < Tc) {
        if (is_h_owner) {
          stcs_f4(reinterpret_cast<float4*>(cur + (warp * p.H + h) * KD) + lane,
                  *reinterpret_cast<const float4*>(&smem.k[warp][lane * 4]));
        }
        if (lane == 0) {
          stcs_f2(
              reinterpret_cast<float2*>(cur + REPLAY_TMAX * (p.H + p.HV) * KD) +
                  warp * p.HV + hv,
              smem.gb[warp]);
        }
      }
      if constexpr (FusedConv) {
        if (conv_ok) {
          if (warp < Tc && lane < CTA_ROWS) {
            half* vst = p.conv_state +
                        static_cast<long long>(slot0) * p.conv_st_seq_s +
                        static_cast<long long>(cta_vo + lane) * p.conv_st_dim_s;
            vst[(2 + warp) * p.conv_st_tok_s] = smem.vseq[warp + 3][lane];
            if (warp == 0) {
              vst[0 * p.conv_st_tok_s] = smem.vseq[1][lane];
              vst[1 * p.conv_st_tok_s] = smem.vseq[2][lane];
            }
          }
          if (is_last_conv) {
            auto st_qk = [&](int p2, half2 r2) {
              const int t0 = p2 * 2;
              if (p.conv_st_tok_s == 1 &&
                  ((reinterpret_cast<uintptr_t>(qk_st_base) & 3u) == 0)) {
                if (t0 + 1 < Tc)
                  *reinterpret_cast<half2*>(qk_st_base + 2 + t0) = r2;
                else if (t0 < Tc)
                  qk_st_base[2 + t0] = __low2half(r2);
              } else {
                if (t0 < Tc)
                  qk_st_base[(2 + t0) * p.conv_st_tok_s] = __low2half(r2);
                if (t0 + 1 < Tc)
                  qk_st_base[(3 + t0) * p.conv_st_tok_s] = __high2half(r2);
              }
            };
            if (p.conv_st_tok_s == 1 &&
                ((reinterpret_cast<uintptr_t>(qk_st_base) & 3u) == 0)) {
              *reinterpret_cast<half2*>(qk_st_base + 0) = qk_col12;
            } else {
              qk_st_base[0 * p.conv_st_tok_s] = __low2half(qk_col12);
              qk_st_base[1 * p.conv_st_tok_s] = __high2half(qk_col12);
            }
            st_qk(0, qk_r01);
            st_qk(1, qk_r23);
            st_qk(2, qk_r45);
            st_qk(3, qk_r67);
          }
        }
      }
    }
    }
    if constexpr (FusedNorm) {
      if (Tc > 0) {
        __syncthreads();
        __shared__ bool is_last;
        if (threadIdx.x == 0) {
          const unsigned prev =
              atomic_add_acq_rel_gpu(&g_gdn_verify_norm_done[blockIdx.y], 1u);
          is_last = (prev == gridDim.x - 1u);
          if (is_last) g_gdn_verify_norm_done[blockIdx.y] = 0u;
        }
        __syncthreads();
        if (is_last && state_team) {
          gdn_verify_run_fused_norm(p, bos, Tc, hv, warp, lane, WARPS);
        }
      }
    }

  }
}
// Compact the live prefixes before the existing Mamba alignment bookkeeping.
// The normal *and* T=0 native replay kernels can consume the compacted bank.
__global__ void pack_accept(const Record* records,const int* path,const int* n){
  int len=*n;
  if(path[len-1]==len-1)return; // strict insertion order => the entire prefix is dense
  int t=threadIdx.x,part=blockIdx.x;
  Record rec=records[blockIdx.y];
  int row=t>>5,lane=t&31;
  bool move=row<len && path[row]!=row;
  if(part<13){
    int width=part<4?4:8;
    float4* base=(float4*)(rec.current+(part<4?0:4096)+(part<4?part:part-4)*128);
    bool gate=part==12;
    if(gate){base=(float4*)(rec.current+12288);move=move && lane<4;}
    int stride=gate?4:width*32;
    float4 u;
    if(move)u=base[path[row]*stride+lane];
    __syncthreads();
    if(move)base[row*stride+lane]=u;
  }else{
    // Each thread owns all time slots for a single dimension, so no read/write overlap.
    half* conv=rec.conv+((part-13)*256+t)*rec.dim_stride;
    #pragma unroll
    for(int k=1;k<8;++k){
      if(k<len && path[k]!=k)conv[(k+2)*rec.token_stride]=conv[(path[k]+2)*rec.token_stride];
    }
  }
}

// Publish only the winning prefix of an in-packet checkpoint.
struct ReplayTile {alignas(16) float rk[8][128];float rv[8][16];float2 rgb[8];};
__global__ void checkpoint(const Record* records,const int* n){
  int R0=records[blockIdx.z].ck+1;
  if(R0==0 || R0>*n)return;
  Record rec=records[blockIdx.z];
  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,l16=tid&15,hw=lane>>4;
  const int hv=blockIdx.y,h=hv>>1,row=blockIdx.x*16;
  int off=(hv*128+row+tid/16)*32+l16;
  float4 st0=((float4*)rec.committed)[off],st1=((float4*)rec.committed)[off+16];
  __shared__ ReplayTile smem;
  if(warp<R0){
    *reinterpret_cast<float4*>(&smem.rk[warp][lane*4])=
      __ldg(reinterpret_cast<const float4*>(rec.current+(warp*4+h)*128)+lane);
    if(lane<16)smem.rv[warp][lane]=__ldg(rec.current+4096+(warp*8+hv)*128+row+lane);
    if(!lane)smem.rgb[warp]=__ldg(reinterpret_cast<const float2*>(rec.current+12288)+warp*8+hv);
  }
  __syncthreads();
    if (R0 > 0) {
#pragma unroll 1
      for (int t=0; t<R0; ++t) {
        const float2 rgb = smem.rgb[t];
        const float4 ka =
            *reinterpret_cast<const float4*>(&smem.rk[t][l16 * 4]);
        const float4 kb =
            *reinterpret_cast<const float4*>(&smem.rk[t][64 + l16 * 4]);
        float d = fmaf(st0.x, ka.x,
                       fmaf(st0.y, ka.y, fmaf(st0.z, ka.z, st0.w * ka.w))) +
                  fmaf(st1.x, kb.x,
                       fmaf(st1.y, kb.y, fmaf(st1.z, kb.z, st1.w * kb.w)));
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) d += __shfl_xor_sync(0xffffffffu, d, s);
        const float u = (smem.rv[t][warp * 2 + hw] - rgb.x * d) * rgb.y;
        st0.x = fmaf(u, ka.x, rgb.x * st0.x);
        st0.y = fmaf(u, ka.y, rgb.x * st0.y);
        st0.z = fmaf(u, ka.z, rgb.x * st0.z);
        st0.w = fmaf(u, ka.w, rgb.x * st0.w);
        st1.x = fmaf(u, kb.x, rgb.x * st1.x);
        st1.y = fmaf(u, kb.y, rgb.x * st1.y);
        st1.z = fmaf(u, kb.z, rgb.x * st1.z);
        st1.w = fmaf(u, kb.w, rgb.x * st1.w);
      }
    }

  stcs_f4((float4*)rec.checkpoint+off,st0);
  stcs_f4((float4*)rec.checkpoint+off+16,st1);
}

extern "C" int twine_run(const half* qkv,const half* a,const half* b,const float* A,const half* dt,
      float* state,half* out,const int* cu,const int* idx,float* rbuf,const int* rn,
      const int* rmap,const int* ckt,const int* cks,const half* z,const void* norm,
      half* conv,const half* w,const int* acc,const uint4* plan,Record* record,int splits,
      int state_stride,int slots,int qkv_stride,int lda,int ldb,int nmax,
      int z_stride,int is_float,float eps,int seq_s,int dim_s,int tok_s,int len,int wr,int wc,cudaStream_t stream){
  P p{};
  p.qkv=qkv;p.a=a;p.b=b;p.state=state;p.o=out;p.cu=cu;p.idx=idx;
  p.s_state=state_stride;p.num_slots=slots;p.s_idx=1;p.qkv_stride=qkv_stride;
  p.H=4;p.HV=8;p.hv_shift=3;p.gqa_shift=1;p.lda=lda;p.ldb=ldb;p.scale=0x1.6a09e6p-4f;
  p.rbuf=rbuf;p.rn=rn;p.nmax=nmax;p.rmap=rmap;p.ckt=ckt;p.cks=cks;
  p.z=z;p.z_row_stride=z_stride;p.norm_w=norm;p.norm_w_f32=is_float;p.norm_eps=eps;
  p.conv_state=conv;p.conv_w=w;p.conv_acc=acc;p.conv_state_len=len;
  p.conv_w_rs=wr;p.conv_w_cs=wc;p.conv_st_seq_s=seq_s;p.conv_st_dim_s=dim_s;p.conv_st_tok_s=tok_s;
  if(plan){
    if(splits==8) gdn_verify<float,half,8,2,true,8,true,true,true,8><<<dim3(8,8),256,0,stream>>>(p,plan,record,A,dt);
    else gdn_verify_overlap<float,half,8,2,true,8,true,true,true,8><<<dim3(8,8),512,0,stream>>>(p,plan,record,A,dt);
  }else{
    if(splits==8) gdn_verify<float,half,8,2,true,8,true,true,false,8><<<dim3(8,8),256,0,stream>>>(p,plan,record,A,dt);
    else gdn_verify<float,half,8,2,true,8,true,true,false,16><<<dim3(16,8),256,0,stream>>>(p,plan,record,A,dt);
  }
  return cudaGetLastError();
}
extern "C" int twine_commit(const Record* records,int layers,const int* path,const int* count,cudaStream_t stream){
  pack_accept<<<dim3(21,layers),256,0,stream>>>(records,path,count);
  checkpoint<<<dim3(8,8,layers),256,0,stream>>>(records,count);
  return cudaGetLastError();
}
// Plain decode after speculation. The plain checkpoint is always at the
// boundary; unlike the DFS checkpoint this must update the committed slot too.
__global__ void flush_rows(float* state,const int* idx,const float* tape,const int* counts,
                           const int* side,const int* slot,int istride,int stride,int slots,int nmax){
  int n=blockIdx.z,R0=counts[n];
  if(!R0)return;
  int src=idx[n*istride];
  if(src<0 || src>=slots)return;
  int m=side[n],ck=slot?slot[n]:-1;
  Record rec{};
  rec.committed=state+(long long)src*stride;
  rec.current=const_cast<float*>(tape)+(((m&1)^1)*nmax+(m>>1))*12416;
  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,l16=tid&15,hw=lane>>4;
  const int hv=blockIdx.y,h=hv>>1,row=blockIdx.x*16;
  int off=(hv*128+row+tid/16)*32+l16;
  float4 st0=((float4*)rec.committed)[off],st1=((float4*)rec.committed)[off+16];
  __shared__ ReplayTile smem;
  if(warp<R0){
    *reinterpret_cast<float4*>(&smem.rk[warp][lane*4])=
      __ldg(reinterpret_cast<const float4*>(rec.current+(warp*4+h)*128)+lane);
    if(lane<16)smem.rv[warp][lane]=__ldg(rec.current+4096+(warp*8+hv)*128+row+lane);
    if(!lane)smem.rgb[warp]=__ldg(reinterpret_cast<const float2*>(rec.current+12288)+warp*8+hv);
  }
  __syncthreads();
    if (R0 > 0) {
#pragma unroll 1
      for (int t=0; t<R0; ++t) {
        const float2 rgb = smem.rgb[t];
        const float4 ka =
            *reinterpret_cast<const float4*>(&smem.rk[t][l16 * 4]);
        const float4 kb =
            *reinterpret_cast<const float4*>(&smem.rk[t][64 + l16 * 4]);
        float d = fmaf(st0.x, ka.x,
                       fmaf(st0.y, ka.y, fmaf(st0.z, ka.z, st0.w * ka.w))) +
                  fmaf(st1.x, kb.x,
                       fmaf(st1.y, kb.y, fmaf(st1.z, kb.z, st1.w * kb.w)));
#pragma unroll
        for (int s = 8; s > 0; s >>= 1) d += __shfl_xor_sync(0xffffffffu, d, s);
        const float u = (smem.rv[t][warp * 2 + hw] - rgb.x * d) * rgb.y;
        st0.x = fmaf(u, ka.x, rgb.x * st0.x);
        st0.y = fmaf(u, ka.y, rgb.x * st0.y);
        st0.z = fmaf(u, ka.z, rgb.x * st0.z);
        st0.w = fmaf(u, ka.w, rgb.x * st0.w);
        st1.x = fmaf(u, kb.x, rgb.x * st1.x);
        st1.y = fmaf(u, kb.y, rgb.x * st1.y);
        st1.z = fmaf(u, kb.z, rgb.x * st1.z);
        st1.w = fmaf(u, kb.w, rgb.x * st1.w);
      }
    }


  stcs_f4((float4*)rec.committed+off,st0);
  stcs_f4((float4*)rec.committed+off+16,st1);
  if(ck>=0){
    float4* dst=(float4*)(state+(long long)ck*stride);
    stcs_f4(dst+off,st0);stcs_f4(dst+off+16,st1);
  }
}
extern "C" int twine_flush(float* state,const int* idx,const float* tape,const int* counts,
    const int* side,const int* slot,int rows,int istride,int stride,int slots,int nmax,cudaStream_t stream){
  flush_rows<<<dim3(8,8,rows),256,0,stream>>>(state,idx,tape,counts,side,slot,istride,stride,slots,nmax);
  return cudaGetLastError();
}
} // namespace twine
