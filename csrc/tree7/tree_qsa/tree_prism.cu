#include "tree7.cuh"
// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
// Modified: one grid for QSA decode indexing, causal selection and INT8 main KV.
#include <cstdint>
namespace prism {
__device__ __forceinline__ uint8_t quant_int8_rni_byte(float x) {
  int q;
  asm("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(x));
  q = max(-127, min(127, q));
  return static_cast<uint8_t>(static_cast<int8_t>(q));
}

__device__ __forceinline__ float sanitize_kv(float x) {
  if (isfinite(x)) return x;
  return isnan(x) ? 0.0f : copysignf(65504.0f, x);
}



__device__ __forceinline__ int64_t load_idx(const void* ptr, bool is_i64,
                                            int64_t off) {
  return is_i64 ? static_cast<const int64_t*>(ptr)[off]
                : static_cast<int64_t>(static_cast<const int32_t*>(ptr)[off]);
}

template <bool CosIsHalf>
__device__ __forceinline__ void norm_rope_d128(
    float x0, float x1, float x2, float x3, int64_t pos_t, int64_t pos_h,
    int64_t pos_w, const void* __restrict__ cos_sin_ptr, int64_t cos_sin_stride,
    const half* __restrict__ norm_w, float eps, bool is_mrope, int mrope_h,
    int mrope_w, half& o0, half& o1, half& o2, half& o3) {
  const int lane = threadIdx.x & 31;
  float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
  for (int s = 16; s > 0; s >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, s);
  }
  const float rrms = rsqrtf(sq * (1.0f / 128.0f) + eps);
  const float w0 = __half2float(__ldg(norm_w + lane)) + 1.0f;
  const float w1 = __half2float(__ldg(norm_w + lane + 32)) + 1.0f;
  const float w2 = __half2float(__ldg(norm_w + lane + 64)) + 1.0f;
  const float w3 = __half2float(__ldg(norm_w + lane + 96)) + 1.0f;

  int64_t pos = pos_t;
  if (is_mrope) {
    const int rem = lane % 3;
    if (rem == 1 && lane <= 3 * mrope_h) {
      pos = pos_h;
    } else if (rem == 2 && lane <= 3 * mrope_w) {
      pos = pos_w;
    }
  }
  const int64_t cs_off = pos * cos_sin_stride + lane;
  if constexpr (CosIsHalf) {
    const half* cs = static_cast<const half*>(cos_sin_ptr);
    const half ch = __ldg(cs + cs_off);
    const half sh = __ldg(cs + cs_off + 32);
    const half r0 = __float2half_rn(x0 * rrms * w0);
    const half r1 = __float2half_rn(x1 * rrms * w1);
    o0 = __hsub(__hmul(r0, ch), __hmul(r1, sh));
    o1 = __hadd(__hmul(r1, ch), __hmul(r0, sh));
    o2 = __float2half_rn(x2 * rrms * w2);
    o3 = __float2half_rn(x3 * rrms * w3);
  } else {
    const float* cs = static_cast<const float*>(cos_sin_ptr);
    const float cf = __ldg(cs + cs_off);
    const float sf = __ldg(cs + cs_off + 32);
    const float r0 = x0 * rrms * w0;
    const float r1 = x1 * rrms * w1;
    o0 = __float2half_rn(r0 * cf - r1 * sf);
    o1 = __float2half_rn(r1 * cf + r0 * sf);
    o2 = __float2half_rn(x2 * rrms * w2);
    o3 = __float2half_rn(x3 * rrms * w3);
  }
}

struct Main {
  const half *qkv,*qw,*kw,*cs;
  half *query,*gate;
  int *selected;
  int8_t *kc,*vc;
  float *ks,*vs;
  int ldq, stride_out;
};

struct alignas(8) Quad { half h[4]; };
__device__ __forceinline__ Quad quad(const half* ptr) {
  Quad r;
  *reinterpret_cast<uint2*>(&r) = __ldg(reinterpret_cast<const uint2*>(ptr));
  return r;
}
__device__ __forceinline__ float squares(Quad x) {
  float a=__half2float(x.h[0]), b=__half2float(x.h[1]);
  float c=__half2float(x.h[2]), d=__half2float(x.h[3]);
  return __fmaf_rn(d,d,__fmaf_rn(c,c,__fmaf_rn(a,a,__fmul_rn(b,b))));
}

// Exactly the two independent 128-element trees in triton_per_fused_1.
// Use the two halves of each lane's registers instead of a shared-memory join.
__device__ __forceinline__ void main_row(const Main& b, const tree7::Metadata& m, int t, int h){
  const int l=threadIdx.x;
  if(l>=32) return;
  const bool k=h==4, v=h==5;
  const half* row=b.qkv+t*b.ldq+(v ? 2304 : 512*h);
  Quad x[2]={quad(row+l*4),quad(row+l*4+128)};
  if(!v){
    const half* w=k ? b.kw : b.qw;
    Quad weights[2]={quad(w+l*4),quad(w+l*4+128)};
    float s=squares(x[0]),r=squares(x[1]);
    #pragma unroll
    for(int i=16;i;i>>=1){
      s=__fadd_rn(s,__shfl_xor_sync(0xffffffffu,s,i));
      r=__fadd_rn(r,__shfl_xor_sync(0xffffffffu,r,i));
    }
    float norm=rsqrtf(__fadd_rn(__fmul_rn(__fadd_rn(s,r),1.f/256.f),1.e-6f));
    float vals[2][4];
    #pragma unroll
    for(int j=0;j<2;++j){
      #pragma unroll
      for(int i=0;i<4;++i)
        vals[j][i]=__fmul_rn(__fmul_rn(__half2float(x[j].h[i]),norm),__fadd_rn(1.f,__half2float(weights[j].h[i])));
    }
    // mRoPE [11,11,10]. The second product is rounded before FMA.
    // The FULL graph does not cast to half between RMS and rotary.
    if(l<16){
      #pragma unroll
      for(int i=0;i<4;++i){
        int pair=(l&7)*4+i;
        int axis=pair%3;
        int pos=static_cast<int>(tree7::coordinate(m,axis,t));
        const half* trig=b.cs+pos*64+pair;
        float peer=__shfl_xor_sync(65535u,vals[0][i],8);
        float sin_term=__fmul_rn(peer,__half2float(trig[32]));
        vals[0][i]=__fmaf_rn(vals[0][i],__half2float(trig[0]), l<8 ? -sin_term:sin_term);
      }
    }
    #pragma unroll
    for(int j=0;j<2;++j){
      #pragma unroll
      for(int i=0;i<4;++i)x[j].h[i]=__float2half_rn(vals[j][i]);
    }
    if(!k){
      int offset=(t*4+h)*256;
      *reinterpret_cast<uint2*>(b.query+offset+l*4)=*reinterpret_cast<const uint2*>(&x[0]);
      *reinterpret_cast<uint2*>(b.query+offset+l*4+128)=*reinterpret_cast<const uint2*>(&x[1]);
      reinterpret_cast<uint4*>(b.gate+offset)[l]=__ldg(reinterpret_cast<const uint4*>(row+256)+l);
      return;
    }
  }
  float vals[2][4], mx=0.f;
  #pragma unroll
  for(int j=0;j<2;++j){
    #pragma unroll
    for(int i=0;i<4;++i){
      vals[j][i]=sanitize_kv(__half2float(x[j].h[i]));
      mx=fmaxf(mx,fabsf(vals[j][i]));
    }
  }
  #pragma unroll
  for(int i=16;i;i>>=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,i));
  // Installed FA2 SASS: RCP followed by 127*RCP, not correctly rounded DIV.
  float inv=mx>0.f ? __fdividef(127.f,mx) : 0.f;
  int8_t *dst=(k?b.kc:b.vc)+t*256;
  #pragma unroll
  for(int j=0;j<2;++j){
    uint32_t bits=0;
    #pragma unroll
    for(int i=0;i<4;++i)bits|=static_cast<uint32_t>(quant_int8_rni_byte(vals[j][i]*inv))<<(8*i);
    reinterpret_cast<uint32_t*>(dst)[32*j+l]=bits;
  }
  if(l==0)(k?b.ks:b.vs)[t]=mx>0.f ? mx*(1.f/127.f) : 1.f;
}

#include "prepare.cuh"
}
#include <math_constants.h>
namespace prism {
constexpr int D = 256, H = 6, C = 64, PAD = 264;
struct Args {
  const Bank* bank;
  const half* q;
  const unsigned char* history;
  const float* scales;
  const int* indices;
  const int* table;
  const int* requests;
  const int64_t* positions;
  const int* lengths;
  const half* gate;
  const half* hot;          // [hot_tokens, 2, D] FP16 or encoded E4M3 bytes
  const float* hot_scales;  // [hot_tokens, 2], encoded hot storage only
  const int* resolved;      // [M, width] hot token, -1 host, -2 invalid
  const int32_t* page_slots;
  const int32_t* tags;
  int hot_pages;
  int64_t page_slots_len;
  half* out;
  float* out_f32;
  float* lse;
  float* partial;
  float* state;
  int M, blocks, page, width, table_width, num_requests, splits, tiles;
  // rows_fp8 over one window of a history staged in parts: write the
  // window-normalized FP32 rows to `partial` and (max, sum) to `state`.
  int window;
  // merge over one window (FP16 history): window-normalized FP32 rows
  // and per-head (max, sum) instead of the gated output.
  float* wout;
  float* wstate;
  int64_t qs0, qs1, is0, ts0, os0, os1, gs0, gs1, rs0, ls0;
  // Separate-plane GPU-KV INT8 pointers & element strides (when GPU_INT8=true).
  const int8_t* k_cache;
  const int8_t* v_cache;
  const float* k_scales;
  const float* v_scales;
  int64_t kb_s, kt_s, vb_s, vt_s, ksb_s, kst_s, vsb_s, vst_s;
};

__device__ __forceinline__ float fast_exp2(float x) {
  float result;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
}

__device__ __forceinline__ void mma(float (&d)[8], uint32_t a0, uint32_t a1,
                                    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t int8x2_half(uint32_t word,
                                                uint32_t selector) {
  const uint32_t biased =
      __byte_perm(word, 0x64646464u, selector) ^ 0x00800080u;
  const uint32_t bias_bits = 0x64806480u;  // half2(1152.0f, 1152.0f)
  const half2 h2 = __hsub2(*reinterpret_cast<const half2*>(&biased),
                           *reinterpret_cast<const half2*>(&bias_bits));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

// Eight signed INT8 codes as four exact unscaled FP16 pairs.
__device__ __forceinline__ uint4 decode8_int8_unscaled(const uint2 packed) {
  return make_uint4(
      int8x2_half(packed.x, 0x4140u), int8x2_half(packed.x, 0x4342u),
      int8x2_half(packed.y, 0x4140u), int8x2_half(packed.y, 0x4342u));
}

// Eight signed INT8 codes scaled to FP16 without lookup tables.
__device__ __forceinline__ uint4 decode8_int8_scaled(const uint2 packed,
                                                     float scale) {
  const uint32_t h0 = int8x2_half(packed.x, 0x4140u);
  const uint32_t h1 = int8x2_half(packed.x, 0x4342u);
  const uint32_t h2 = int8x2_half(packed.y, 0x4140u);
  const uint32_t h3 = int8x2_half(packed.y, 0x4342u);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&h3));
  const half2 r0 =
      __floats2half2_rn(__fmul_rn(f0.x, scale), __fmul_rn(f0.y, scale));
  const half2 r1 =
      __floats2half2_rn(__fmul_rn(f1.x, scale), __fmul_rn(f1.y, scale));
  const half2 r2 =
      __floats2half2_rn(__fmul_rn(f2.x, scale), __fmul_rn(f2.y, scale));
  const half2 r3 =
      __floats2half2_rn(__fmul_rn(f3.x, scale), __fmul_rn(f3.y, scale));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&r0),
                    *reinterpret_cast<const uint32_t*>(&r1),
                    *reinterpret_cast<const uint32_t*>(&r2),
                    *reinterpret_cast<const uint32_t*>(&r3));
}

template <int NH = H>
__device__ __forceinline__ void merge_head(const Args& a, int row, int head,
                                           int t, float* weights,
                                           float* denom_parts, float* scalars) {
  const int64_t state_base = int64_t(row * NH + head) * 33 * 2;
  if (t < 32) {
    const int s0 = t, s1 = t + 32;
    const float m0 = s0 < 33 && a.state[state_base + s0 * 2 + 1] > 0
                         ? a.state[state_base + s0 * 2]
                         : -1e20f;
    const float m1 = s1 < 33 && a.state[state_base + s1 * 2 + 1] > 0
                         ? a.state[state_base + s1 * 2]
                         : -1e20f;
    float maximum = fmaxf(m0, m1);
#pragma unroll
    for (int s = 16; s; s >>= 1)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
    if (!t) scalars[0] = maximum;
  }
  __syncthreads();
  if (t < 64) {
    const bool valid = t < 33 && a.state[state_base + t * 2 + 1] > 0;
    const float weight =
        valid ? fast_exp2(a.state[state_base + t * 2] - scalars[0]) : 0.f;
    weights[t] = weight;
    denom_parts[t] = valid ? weight * a.state[state_base + t * 2 + 1] : 0.f;
  }
  __syncthreads();
  if (t < 32) {
    float sum = denom_parts[t] + denom_parts[t + 32];
#pragma unroll
    for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
    if (!t) scalars[1] = sum;
  }
  __syncthreads();
  float numerator = 0.f;
  #pragma unroll 4
  for (int s = 0; s < 33; ++s) {
    const float w = weights[s];
    if (w != 0.f) {
      numerator = __fmaf_rn(
          w, a.partial[((row * NH + head) * 33 + s) * D + t], numerator);
    }
  }
  const float denominator = scalars[1];
  float result = denominator > 0 ? __fdiv_rn(numerator, denominator) : 0.f;
  if (a.wout) {
    a.wout[int64_t(row * NH + head) * D + t] = result;
    if (!t) {
      a.wstate[int64_t(row * NH + head) * 2] = scalars[0];
      a.wstate[int64_t(row * NH + head) * 2 + 1] = denominator;
    }
    return;
  }
  if (a.lse && !t) {
    a.lse[row * a.ls0 + head] =
        denominator > 0.f ? (scalars[0] + log2f(denominator)) : -CUDART_INF_F;
  }
  if (a.gate) {
    result = __half2float(__float2half_rn(result));
    const float gate = __half2float(a.gate[row * a.gs0 + head * a.gs1 + t]);
    result *= __fdiv_rn(1.f, 1.f + fast_exp2(-gate * 1.4426950408889634f));
  }
  if (a.out_f32) {
    a.out_f32[row * a.os0 + head * a.os1 + t] = result;
  } else {
    a.out[row * a.os0 + head * a.os1 + t] = __float2half_rn(result);
  }
}

// SPDX-License-Identifier: Apache-2.0
// Short: two neighboring 4-head queries occupy the full M8 MMA tile. Both
// see the same contiguous pages but have independent causal masks. Sparse:
// preserve every selected token in its individual query's original order.
constexpr int KP=272, SPLITS=33;
template<bool Pair>
__global__ __launch_bounds__(256,2) void tile64(Args a){
  constexpr int NH=Pair?8:4;
  // 33 regular columns and two shadow columns per pair. The latter
  // cover the second row of the one or two tiles containing live tree KV.
  const int row=blockIdx.y, x=blockIdx.x;
  const int t=threadIdx.x, warp=t>>5, lane=t&31;
  const int root=a.bank->logical[0];
  const bool shadow=Pair && x>=SPLITS;
  const int split=shadow ? root/64+x-SPLITS : x;
  const bool own=Pair && split>=root/64 && split<=(root+7)/64;
  if(shadow && !own)return;
  const int first=Pair ? row*2+int(shadow):row;
  const int last=Pair && !own ? first+1:first;
  const int heads=own ? 4:NH;
  const int pos0=a.positions[first],pos1=a.positions[last];
  const int length=a.lengths[0];
  const int start=split*C;
  const int limit=Pair ? min(max(pos0,pos1)+1,length):length;
  if(start>=limit){
    if(t<heads)reinterpret_cast<float2*>(a.state)[(first*4+t)*SPLITS+split]=make_float2(-1e20f,0.f);
    #pragma unroll
    for(int i=0;i<heads;++i)a.partial[((first*4+i)*SPLITS+split)*D+t]=0.f;
    return;
  }
  __shared__ __align__(16) half query[8][PAD];
  __shared__ __align__(16) unsigned char tile[C][KP];
  __shared__ float scores[4][8][C];
  __shared__ int slots[C], valid[C];
  __shared__ float kscale[C],vscale[C];
  if(t<C){
    int col=start+t;
    int logical=Pair ? col : (col<2051 ? a.indices[first*a.is0+col] : -1);
    int use0=(a.requests[first]==0 && logical>=0 && logical<length && logical<=pos0);
    int use1=Pair && !own && a.requests[last]==0 && logical>=0 && logical<length && logical<=pos1;
    int depth=logical-root;
    if(use0 && depth>=0){
      int src=ancestor(a.bank,first,depth);
      slots[t]=-2-src;
      valid[t]=1;
      kscale[t]=a.bank->ks[src];
      vscale[t]=a.bank->vs[src];
    } else {
    int block=(use0|use1) && logical/64<a.table_width ? a.table[logical/64]:-1;
    bool live=block>=0 && block<a.blocks;
    valid[t]=live ? use0|(use1<<1):0;
    slots[t]=live ? block*130+(logical&63):-1;
    kscale[t]=live ? __ldg(a.k_scales+block*8320+(logical&63)):0.f;
    vscale[t]=live ? __ldg(a.v_scales+block*8320+(logical&63)):0.f;
    }
  }
  const uint4 qv=warp<heads ? __ldg(reinterpret_cast<const uint4*>(a.q+(first*4+warp)*D)+lane):make_uint4(0,0,0,0);
  *reinterpret_cast<uint4*>(&query[warp][lane*8])=qv;
  __syncthreads();
  constexpr int kChunks=8;
  uint2 vraw[kChunks];
  #pragma unroll
  for(int i=0;i<kChunks;++i){
    int tok=warp+8*i;
    int slot=slots[tok];
    uint2 kraw=make_uint2(0,0);
    vraw[i]=make_uint2(0,0);
    if(slot<-1){
      int idx=(-2-slot)*32+lane;
      kraw=__ldg(reinterpret_cast<const uint2*>(a.bank->k)+idx);
      vraw[i]=__ldg(reinterpret_cast<const uint2*>(a.bank->v)+idx);
    } else if(slot>=0){
      int idx=slot*32+lane;
      kraw=__ldg(reinterpret_cast<const uint2*>(a.k_cache)+idx);
      vraw[i]=__ldg(reinterpret_cast<const uint2*>(a.v_cache)+idx);
    }
    *reinterpret_cast<uint2*>(&tile[tok][lane*8])=kraw;
  }
  __syncthreads();
  const int nt = warp & 1, kw = warp >> 1;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int nr =
      nt * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  const float ks = kscale[nr];
  float acc[8] = {};
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int k = kw * 64 + s * 16;
    const uint4 q0 = *reinterpret_cast<const uint4*>(&query[r8][k]);
    const uint4 q1 = *reinterpret_cast<const uint4*>(&query[r8][k + 8]);
    const uint4 k0=decode8_int8_scaled(*reinterpret_cast<const uint2*>(&tile[nr][k]),ks);
    const uint4 k1=decode8_int8_scaled(*reinterpret_cast<const uint2*>(&tile[nr][k+8]),ks);
    mma(acc, q0.x, q0.y, k0.x, k0.y);
    mma(acc, q0.z, q0.w, k0.z, k0.w);
    mma(acc, q1.x, q1.y, k1.x, k1.y);
    mma(acc, q1.z, q1.w, k1.z, k1.w);
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int h = (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
    const int col = nt * 32 + ((lane >> 2) & 3) * 8 +
                    ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
    scores[kw][h][col] = acc[e];
  }
  __syncthreads();

  for(int v=t;v<NH*C;v+=256){
    int h=v/C,k=v%C;
    float sum=((scores[0][h][k]+scores[1][h][k])+scores[2][h][k])+scores[3][h][k];
    scores[0][h][k]=(valid[k]&(1<<(h>>2))) ? sum*(0.0625f*1.4426950408889634f):-1e20f;
  }
  __syncthreads();
  if(warp<heads){
    float maximum=fmaxf(scores[0][warp][lane],scores[0][warp][lane+32]);
    #pragma unroll
    for(int s=16;s;s>>=1)maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,s));
    const int bit=1<<(warp>>2);
    float p0=(valid[lane]&bit) ? fast_exp2(scores[0][warp][lane]-maximum):0.f;
    float p1=(valid[lane+32]&bit) ? fast_exp2(scores[0][warp][lane+32]-maximum):0.f;
    scores[0][warp][lane]=p0;
    scores[0][warp][lane+32]=p1;
    float sum=p0+p1;
    #pragma unroll
    for(int s=16;s;s>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,s);
    if(!lane)reinterpret_cast<float2*>(a.state)[(first*4+warp)*SPLITS+split]=make_float2(maximum,sum);
  }
  __syncthreads();
  #pragma unroll
  for(int i=0;i<kChunks;++i)*reinterpret_cast<uint2*>(&tile[warp+8*i][lane*8])=vraw[i];
  __syncthreads();
  float result[NH]={};
  #pragma unroll 4
  for(int k=0;k<C;++k){
    float x=static_cast<float>(static_cast<int8_t>(tile[k][t]));
    float v=__half2float(__float2half_rn(__fmul_rn(x,vscale[k])));
    #pragma unroll
    for(int h=0;h<NH;++h){
      float value=(Pair && !(valid[k]&(1<<(h>>2)))) ? 0.f:v;
      result[h]=__fmaf_rn(scores[0][h][k],value,result[h]);
    }
  }
  #pragma unroll
  for(int h=0;h<heads;++h)a.partial[((first*4+h)*SPLITS+split)*D+t]=result[h];
}

__global__ void join33(Args a){
  __shared__ float weights[64],denom_parts[64],scalars[2];
  merge_head<4>(a,blockIdx.x/4,blockIdx.x%4,threadIdx.x,weights,denom_parts,scalars);
}

#include "launch.cuh"
