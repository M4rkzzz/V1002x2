// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <algorithm>
#include <type_traits>
// Isolated qsa-next candidate: mode 3 changes only launch_bounds 3 -> 2.
// Direct device E4M3/FP16 history: FP16 QK operands, FP32 QK/PV,
// probability and merge. No protected-hot ownership or staging is required.
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <torch/extension.h>

namespace device_qsa {
constexpr int D = 256, H = 6, C = 64, PAD = 264;
struct Args {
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
  int page_shift;
};

__device__ __forceinline__ float fast_exp2(float x) {
  float result;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
}

__device__ __forceinline__ float e4m3(unsigned c) {
  const unsigned sign = (c & 128u) << 24;
  const unsigned magnitude = c & 127u;
  if (magnitude == 127u) return __uint_as_float(sign | 0x7fc00000u);
  const unsigned normal = (magnitude << 20) + (120u << 23);
  const float subnormal = float(magnitude & 7u) * 0x1p-9f;
  const unsigned bits = magnitude < 8u ? __float_as_uint(subnormal) : normal;
  return __uint_as_float(bits | sign);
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

// B row-major: lane holds B[k = lane & 3][n = (lane & 16 ? 4 : 0) + i] of its
// quad pair's 8 columns (i = 0..3, pairs in b0, b1); A and D as in mma().
__device__ __forceinline__ void mma_rr(float (&d)[8], uint32_t a0, uint32_t a1,
                                       uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// lut: the 256 E4M3 code values (e4m3(code)), in shared memory.
__device__ __forceinline__ uint4 decode8_raw(const uint2 packed, float scale,
                                             const float* lut) {
  uint4 result;
  unsigned* words = reinterpret_cast<unsigned*>(&result);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned p = j < 2 ? packed.x : packed.y;
    const unsigned code0 = (p >> (16 * (j & 1))) & 255u;
    const unsigned code1 = (p >> (16 * (j & 1) + 8)) & 255u;
    const half lo = __float2half_rn(__fmul_rn(lut[code0], scale));
    const half hi = __float2half_rn(__fmul_rn(lut[code1], scale));
    words[j] =
        unsigned(__half_as_ushort(lo)) | (unsigned(__half_as_ushort(hi)) << 16);
  }
  return result;
}

// E4M3 code -> its exact value without a table: sign and the 7 magnitude bits
// placed as FP16 bits give value * 2^-8 for normals and subnormals alike
// (code 0x7f, NaN in E4M3, decodes as 480). No shared-memory lookups, so
// no bank conflicts on random codes; identical to e4m3() otherwise.
__device__ __forceinline__ float e4m3_bits(unsigned c) {
  const unsigned short h =
      static_cast<unsigned short>(((c & 0x80u) << 8) | ((c & 0x7fu) << 7));
  return __half2float(__ushort_as_half(h)) * 256.f;
}

__device__ __forceinline__ uint4 decode8_bits(const uint2 packed, float scale) {
  uint4 result;
  unsigned* words = reinterpret_cast<unsigned*>(&result);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned p = j < 2 ? packed.x : packed.y;
    const unsigned code0 = (p >> (16 * (j & 1))) & 255u;
    const unsigned code1 = (p >> (16 * (j & 1) + 8)) & 255u;
    const half lo = __float2half_rn(__fmul_rn(e4m3_bits(code0), scale));
    const half hi = __float2half_rn(__fmul_rn(e4m3_bits(code1), scale));
    words[j] =
        unsigned(__half_as_ushort(lo)) | (unsigned(__half_as_ushort(hi)) << 16);
  }
  return result;
}

__device__ __forceinline__ float e4m3_exact(unsigned c, bool hot_src) {
  if (!hot_src && (c & 0x7fu) == 0x7fu)
    return __uint_as_float(((c & 0x80u) << 24) | 0x7fc00000u);
  return e4m3_bits(c);
}

__device__ __forceinline__ uint4 decode8_exact(const uint2 packed, float scale,
                                               bool hot_src) {
  uint4 result;
  unsigned* words = reinterpret_cast<unsigned*>(&result);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned p = j < 2 ? packed.x : packed.y;
    const unsigned code0 = (p >> (16 * (j & 1))) & 255u;
    const unsigned code1 = (p >> (16 * (j & 1) + 8)) & 255u;
    const half lo =
        __float2half_rn(__fmul_rn(e4m3_exact(code0, hot_src), scale));
    const half hi =
        __float2half_rn(__fmul_rn(e4m3_exact(code1, hot_src), scale));
    words[j] =
        unsigned(__half_as_ushort(lo)) | (unsigned(__half_as_ushort(hi)) << 16);
  }
  return result;
}

// Two E4M3 codes (bytes `lo`, `hi` of `word`, selected by __byte_perm) as an
// FP16 pair holding value * 2^-8 exactly: sign to bit 15, the 7 magnitude
// bits to bits 7..13. Normals and subnormals alike; no rounding.
__device__ __forceinline__ uint32_t e4m3x2_half(uint32_t word,
                                                uint32_t selector) {
  const uint32_t x = __byte_perm(word, 0u, selector);  // [c0, 0, c1, 0]
  return ((x << 8) & 0x80008000u) | ((x << 7) & 0x3f803f80u);
}

// Eight E4M3 codes as four FP16 pairs of value * 2^-8 (unscaled).
__device__ __forceinline__ uint4 decode8_unscaled(const uint2 packed) {
  return make_uint4(
      e4m3x2_half(packed.x, 0x4140u), e4m3x2_half(packed.x, 0x4342u),
      e4m3x2_half(packed.y, 0x4140u), e4m3x2_half(packed.y, 0x4342u));
}

// Bit-identical fast path for encoded hot storage (no 0x7f NaN codes): decode
// 2 codes at a time via __byte_perm and fold 2^8 into scale256 = scale * 256.f.
__device__ __forceinline__ uint4 decode8_hot_fast(const uint2 packed,
                                                  float scale256) {
  const uint32_t h0 = e4m3x2_half(packed.x, 0x4140u);
  const uint32_t h1 = e4m3x2_half(packed.x, 0x4342u);
  const uint32_t h2 = e4m3x2_half(packed.y, 0x4140u);
  const uint32_t h3 = e4m3x2_half(packed.y, 0x4342u);
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&h3));
  const half2 r0 =
      __floats2half2_rn(__fmul_rn(f0.x, scale256), __fmul_rn(f0.y, scale256));
  const half2 r1 =
      __floats2half2_rn(__fmul_rn(f1.x, scale256), __fmul_rn(f1.y, scale256));
  const half2 r2 =
      __floats2half2_rn(__fmul_rn(f2.x, scale256), __fmul_rn(f2.y, scale256));
  const half2 r3 =
      __floats2half2_rn(__fmul_rn(f3.x, scale256), __fmul_rn(f3.y, scale256));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&r0),
                    *reinterpret_cast<const uint32_t*>(&r1),
                    *reinterpret_cast<const uint32_t*>(&r2),
                    *reinterpret_cast<const uint32_t*>(&r3));
}

// Two signed INT8 codes (bytes `lo`, `hi` of `word`, selected by __byte_perm)
// as an exact FP16 pair: (0x6400 | (b ^ 0x80)) - 1152.0 == b for all int8 b.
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
template <int MIN_BLOCKS, bool MMA_PV, bool IS_INT8 = false,
          bool GPU_INT8 = false, int NH = H, int Address = 0>
__global__ __launch_bounds__(256, MIN_BLOCKS) void rows_fp8(Args a) {
  const int row = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  __shared__ __align__(16) half query[8][PAD];
  // Padded rows: the QK K reads (8-row groups), the PV V reads (4 rows) and
  // the PV probability reads (8 head rows) would otherwise share banks.
  constexpr int RKP = 296, SP = C + 4;
  __shared__ __align__(16) unsigned char tile[C][RKP];
  __shared__ __align__(16) float scores[4][8][SP];
  __shared__ int64_t slots[3][C];
  __shared__ float kscale[3][C], vscale[3][C];
  __shared__ float alpha[8], denom[8];
  const int req = a.requests[row];
  const int64_t position = a.positions ? a.positions[row] : INT64_MAX;
  const bool live = req >= 0 && req < a.num_requests;
  const int length = (live && a.lengths) ? a.lengths[req] : INT_MAX;
  const int ntiles = (a.width + C - 1) / C;
  // Locate stages (threads t < C, key t of the located tile).
  int logical = -1;
  int64_t found = -1;
  float found_k = 0.f, found_v = 0.f;
  auto stage_index = [&](int j) {
    const int col = j * C + t;
    logical = t < C && j < ntiles && col < a.width
                  ? a.indices[row * a.is0 + col]
                  : -1;
  };
  // Address 0 uses the production arithmetic. Address 1 handles
  // power-of-two page sizes, and 2 additionally flattens dense strides.
  auto block_index = [&](int64_t slot) {
    if constexpr (Address > 0) return slot >> a.page_shift;
    else return slot / a.page;
  };
  auto page_offset = [&](int64_t slot) {
    if constexpr (Address > 0) return slot & (a.page - 1);
    else return slot % a.page;
  };
  auto stage_table = [&]() {
    found = -1;
    if (live && logical >= 0 && logical <= position && logical < length &&
        block_index(logical) < a.table_width) {
      const int physical = a.table[req * a.ts0 + block_index(logical)];
      if (physical >= 0 && physical < a.blocks)
        found = int64_t(physical) * a.page + page_offset(logical);
    }
  };
  // Scales: for E4M3, times 2^8 because tiles decode to value * 2^-8;
  // for INT8, K uses factor 1 while V pre-boosts by 127.0f so p * vscale
  // stays in FP16 normal range without ever exceeding 65504.0f (rescaled by
  // 1/127.0f at emit, 0 loop cost).
  auto stage_scales = [&]() {
    constexpr float kKDecodeFactor = IS_INT8 ? 1.f : 256.f;
    constexpr float kVDecodeFactor = IS_INT8 ? 127.f : 256.f;
    if constexpr (GPU_INT8) {
      if (found >= 0) {
        int64_t k_address, v_address;
        if constexpr (Address == 2) {
          k_address = found * a.kst_s;
          v_address = found * a.vst_s;
        } else {
          const int64_t block = block_index(found), off = page_offset(found);
          k_address = block * a.ksb_s + off * a.kst_s;
          v_address = block * a.vsb_s + off * a.vst_s;
        }
        found_k = __ldg(a.k_scales + k_address) * kKDecodeFactor;
        found_v = __ldg(a.v_scales + v_address) * kVDecodeFactor;
      } else {
        found_k = 0.f;
        found_v = 0.f;
      }
    } else {
      found_k = found >= 0 ? __ldg(a.scales + found * 2) * kKDecodeFactor : 0.f;
      found_v =
          found >= 0 ? __ldg(a.scales + found * 2 + 1) * kVDecodeFactor : 0.f;
    }
  };
  auto stage_store = [&](int b) {
    if (t < C) {
      slots[b][t] = found;
      kscale[b][t] = found_k;
      vscale[b][t] = found_v;
    }
    return t < C && found >= 0;
  };
  constexpr int kChunks = C * 32 / 256;
  uint2 kraw[kChunks], vraw[kChunks];
  auto load = [&](uint2(&raw)[kChunks], int b, int kv) {
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int v = t + i * 256, token = v / 32, dim = (v % 32) * 8;
      const int64_t slot = slots[b][token];
      raw[i] = make_uint2(0, 0);
      if (slot >= 0) {
        if constexpr (GPU_INT8) {
          const int8_t* ptr;
          if constexpr (Address == 2) {
            ptr = kv ? a.v_cache + slot * a.vt_s + dim
                     : a.k_cache + slot * a.kt_s + dim;
          } else {
            const int64_t block = block_index(slot), off = page_offset(slot);
            ptr = kv ? a.v_cache + block * a.vb_s + off * a.vt_s + dim
                     : a.k_cache + block * a.kb_s + off * a.kt_s + dim;
          }
          raw[i] = __ldg(reinterpret_cast<const uint2*>(ptr));
        } else {
          const int64_t block = block_index(slot), off = page_offset(slot);
          raw[i] = __ldg(reinterpret_cast<const uint2*>(
              a.history + (int64_t(block) * 2 * a.page + off) * D + dim +
              (kv ? int64_t(a.page) * D : 0)));
        }
      }
    }
  };
  auto store = [&](const uint2(&raw)[kChunks]) {
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int v = t + i * 256, token = v / 32, dim = (v % 32) * 8;
      *reinterpret_cast<uint2*>(&tile[token][dim]) = raw[i];
    }
  };
  {
    const int head = t / 32, d8 = (t % 32) * 8;
    const uint4 qv = head < NH ? __ldg(reinterpret_cast<const uint4*>(
                                     a.q + row * a.qs0 + head * a.qs1 + d8))
                               : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&query[head][d8]) = qv;
  }
  // Prologue: tiles 0 and 1 located, tile 0's K/V in flight.
  stage_index(0);
  stage_table();
  stage_scales();
  int count0 = __syncthreads_count(stage_store(0));
  stage_index(1);
  stage_table();
  stage_scales();
  int count1 = __syncthreads_count(stage_store(1));
  if (count0) {
    load(kraw, 0, 0);
    load(vraw, 0, 1);
  }
  const int nt = warp & 1, kw = warp >> 1;
  const int r8 = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int nr =
      nt * 32 + ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0);
  float running_max = -1e20f, running_sum = 0.f;  // head `warp`
  float result[NH] = {};
  float pv[8] = {};  // MMA_PV: element e is head pv_head(e), dim pv_dim(e)
  const int c8 = r8;
  const int pv_base = warp * 32 + ((lane >> 2) & 3) * 8;
  auto pv_head = [&](int e) {
    return (e & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
  };
  auto pv_dim = [&](int e) {
    return pv_base + ((e & 1) | (((lane >> 1) & 1) << 1) | ((e >> 2) << 2));
  };
  for (int j = 0; j < ntiles; ++j) {
    const int b = j % 3, b1 = (j + 1) % 3, b2 = (j + 2) % 3;
    const bool current = count0 > 0;
    stage_index(j + 2);
    if (current) store(kraw);
    // Tile j + 1's K overlaps the rest of this tile.
    if (count1) load(kraw, b1, 0);
    __syncthreads();  // K tile published
    if (current) {
      float acc[8] = {};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int k = kw * 64 + s * 16;
        const uint4 q0 = *reinterpret_cast<const uint4*>(&query[r8][k]);
        const uint4 q1 = *reinterpret_cast<const uint4*>(&query[r8][k + 8]);
        const uint4 k0 =
            IS_INT8 ? decode8_int8_unscaled(
                          *reinterpret_cast<const uint2*>(&tile[nr][k]))
                    : decode8_unscaled(
                          *reinterpret_cast<const uint2*>(&tile[nr][k]));
        const uint4 k1 =
            IS_INT8 ? decode8_int8_unscaled(
                          *reinterpret_cast<const uint2*>(&tile[nr][k + 8]))
                    : decode8_unscaled(
                          *reinterpret_cast<const uint2*>(&tile[nr][k + 8]));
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
    }
    stage_table();
    __syncthreads();  // QK partials published, K tile retired
    if (current) {
      store(vraw);
      // Warp `warp` owns head row `warp`: reduce the four K-quarter
      // partials of its keys, then the online-softmax update.
      float s0 = ((scores[0][warp][lane] + scores[1][warp][lane]) +
                  scores[2][warp][lane]) +
                 scores[3][warp][lane];
      float s1 = ((scores[0][warp][lane + 32] + scores[1][warp][lane + 32]) +
                  scores[2][warp][lane + 32]) +
                 scores[3][warp][lane + 32];
      const bool v0 = slots[b][lane] >= 0, v1 = slots[b][lane + 32] >= 0;
      // Per-key K scale after the dot product (unscaled K operands).
      s0 = v0 ? s0 * kscale[b][lane] * (0.0625f * 1.4426950408889634f) : -1e20f;
      s1 = v1 ? s1 * kscale[b][lane + 32] * (0.0625f * 1.4426950408889634f)
              : -1e20f;
      float maximum = fmaxf(s0, s1);
#pragma unroll
      for (int s = 16; s; s >>= 1)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, s));
      maximum = fmaxf(maximum, running_max);
      const float p0 = v0 ? fast_exp2(s0 - maximum) : 0.f;
      const float p1 = v1 ? fast_exp2(s1 - maximum) : 0.f;
      // PV weights carry the per-key V scale (unscaled V operands).
      scores[0][warp][lane] = p0 * vscale[b][lane];
      scores[0][warp][lane + 32] = p1 * vscale[b][lane + 32];
      float sum = p0 + p1;
#pragma unroll
      for (int s = 16; s; s >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, s);
      const float scale = fast_exp2(running_max - maximum);
      running_sum = running_sum * scale + sum;
      running_max = maximum;
      if (lane == 0) alpha[warp] = scale;
    }
    // Tile j + 1's V overlaps this tile's PV and the next QK.
    if (count1) load(vraw, b1, 1);
    stage_scales();
    __syncthreads();  // V tile, probabilities and alpha published
    if (current) {
      if constexpr (MMA_PV) {
#pragma unroll
        for (int e = 0; e < 8; ++e) pv[e] *= alpha[pv_head(e)];
        // Row-major V operand: 4 consecutive dims of key k + (lane & 3).
        const int vk = lane & 3, vn = pv_base + ((lane & 16) ? 4 : 0);
#pragma unroll 4
        for (int k = 0; k < C; k += 4) {
          const float4 p = *reinterpret_cast<const float4*>(&scores[0][c8][k]);
          const half2 p01 = __floats2half2_rn(p.x, p.y);
          const half2 p23 = __floats2half2_rn(p.z, p.w);
          const uint32_t codes =
              *reinterpret_cast<const uint32_t*>(&tile[k + vk][vn]);
          const uint32_t v01 = IS_INT8 ? int8x2_half(codes, 0x4140u)
                                       : e4m3x2_half(codes, 0x4140u);
          const uint32_t v23 = IS_INT8 ? int8x2_half(codes, 0x4342u)
                                       : e4m3x2_half(codes, 0x4342u);
          mma_rr(pv, *reinterpret_cast<const uint32_t*>(&p01),
                 *reinterpret_cast<const uint32_t*>(&p23), v01, v23);
        }
      } else {
#pragma unroll
        for (int h = 0; h < NH; ++h) result[h] *= alpha[h];
#pragma unroll 4
        for (int k = 0; k < C; ++k) {
          const float value =
              IS_INT8 ? static_cast<float>(static_cast<int8_t>(tile[k][t]))
                      : e4m3_bits(tile[k][t]) * (1.f / 256.f);
#pragma unroll
          for (int h = 0; h < NH; ++h)
            result[h] = __fmaf_rn(scores[0][h][k], value, result[h]);
        }
      }
    }
    // Publishes tile j + 2's location; tile/scores free for the next tile.
    const int count2 = __syncthreads_count(stage_store(b2));
    count0 = count1;
    count1 = count2;
  }
  if (lane == 0) denom[warp] = running_sum;
  if (a.window && lane == 0 && warp < NH) {
    a.state[(int64_t(row) * NH + warp) * 2] = running_max;
    a.state[(int64_t(row) * NH + warp) * 2 + 1] = running_sum;
  } else if (a.lse && lane == 0 && warp < NH) {
    a.lse[row * a.ls0 + warp] =
        running_sum > 0.f ? (running_max + log2f(running_sum)) : -CUDART_INF_F;
  }
  __syncthreads();
  auto emit = [&](int h, int dim, float sum) {
    constexpr float kInvVBoost = IS_INT8 ? (1.f / 127.f) : 1.f;
    float value = denom[h] > 0 ? __fdiv_rn(sum * kInvVBoost, denom[h]) : 0.f;
    if (a.window) {
      a.partial[(int64_t(row) * NH + h) * D + dim] = value;
      return;
    }
    if (a.gate) {
      value = __half2float(__float2half_rn(value));
      const float gate = __half2float(a.gate[row * a.gs0 + h * a.gs1 + dim]);
      value *= __fdiv_rn(1.f, 1.f + fast_exp2(-gate * 1.4426950408889634f));
    }
    if (a.out_f32) {
      a.out_f32[row * a.os0 + h * a.os1 + dim] = value;
    } else {
      a.out[row * a.os0 + h * a.os1 + dim] = __float2half_rn(value);
    }
  };
  if constexpr (MMA_PV) {
#pragma unroll
    for (int e = 0; e < 8; ++e)
      if (pv_head(e) < NH) emit(pv_head(e), pv_dim(e), pv[e]);
  } else {
#pragma unroll
    for (int h = 0; h < NH; ++h) emit(h, t, result[h]);
  }
}


}  // namespace device_qsa

TORCH_LIBRARY(dsh_qsa_next, m) {
  m.def(
      "run_int8_prefill(Tensor q, Tensor k_cache, Tensor v_cache, "
      "Tensor k_scales, Tensor v_scales, Tensor indices, Tensor table, "
      "Tensor requests, Tensor? positions, Tensor? lengths, Tensor(a!) out, "
      "Tensor? gate=None, Tensor(b!)? lse=None, int mode=1) -> ()");
  m.impl(
      "run_int8_prefill", torch::kCUDA,
      [](torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
         torch::Tensor k_scales, torch::Tensor v_scales, torch::Tensor indices,
         torch::Tensor table, torch::Tensor requests,
         std::optional<torch::Tensor> positions,
         std::optional<torch::Tensor> lengths, torch::Tensor out,
         std::optional<torch::Tensor> gate, std::optional<torch::Tensor> lse,
         int64_t mode) {
        const c10::cuda::CUDAGuard guard(q.device());
        TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kHalf &&
                    q.dim() == 3 && q.size(0) > 0 &&
                    (q.size(1) % 6 == 0 || q.size(1) % 4 == 0) &&
                    q.size(2) == 256 && q.stride(2) == 1);
        TORCH_CHECK(k_cache.is_cuda() && v_cache.is_cuda() &&
                    k_cache.scalar_type() == at::kChar &&
                    v_cache.scalar_type() == at::kChar && k_cache.dim() == 4 &&
                    v_cache.dim() == 4 && k_cache.sizes() == v_cache.sizes() &&
                    k_cache.size(2) == 1 && k_cache.size(3) == 256 &&
                    k_cache.stride(3) == 1 && v_cache.stride(3) == 1);
        TORCH_CHECK(
            k_scales.is_cuda() && v_scales.is_cuda() &&
            k_scales.scalar_type() == at::kFloat &&
            v_scales.scalar_type() == at::kFloat && k_scales.dim() == 3 &&
            v_scales.dim() == 3 && k_scales.size(0) == k_cache.size(0) &&
            k_scales.size(1) == k_cache.size(1) && k_scales.size(2) == 1 &&
            v_scales.sizes() == k_scales.sizes());
        TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == at::kInt &&
                    indices.dim() == 2 && indices.size(0) == q.size(0) &&
                    indices.size(1) > 0 && indices.stride(1) == 1);
        TORCH_CHECK(table.is_cuda() && table.scalar_type() == at::kInt &&
                    table.dim() == 2 && table.stride(1) == 1 &&
                    requests.is_cuda() && requests.scalar_type() == at::kInt &&
                    requests.numel() == q.size(0) && requests.is_contiguous());
        if (positions) {
          TORCH_CHECK(
              positions->is_cuda() && positions->scalar_type() == at::kLong &&
              positions->numel() == q.size(0) && positions->is_contiguous());
        }
        if (lengths) {
          TORCH_CHECK(
              lengths->is_cuda() && lengths->scalar_type() == at::kInt &&
              lengths->numel() == table.size(0) && lengths->is_contiguous());
        }
        const bool out_is_f32 = out.scalar_type() == at::kFloat;
        TORCH_CHECK(out.is_cuda() && out.sizes() == q.sizes() &&
                    (out.scalar_type() == at::kHalf || out_is_f32) &&
                    out.stride(2) == 1);
        if (gate) {
          TORCH_CHECK(gate->is_cuda() && gate->sizes() == q.sizes() &&
                      gate->scalar_type() == at::kHalf && gate->stride(2) == 1);
        }
        if (lse) {
          TORCH_CHECK(lse->is_cuda() && lse->scalar_type() == at::kFloat &&
                      lse->dim() == 2 && lse->size(0) == q.size(0) &&
                      lse->size(1) == q.size(1) && lse->stride(1) == 1);
        }
        TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                    q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(v_cache.data_ptr()) % 8 == 0 &&
                    k_cache.stride(0) % 8 == 0 && k_cache.stride(1) % 8 == 0 &&
                    v_cache.stride(0) % 8 == 0 && v_cache.stride(1) % 8 == 0);
        const int64_t M = q.size(0);
        const int64_t total_heads = q.size(1);
        TORCH_CHECK(M > 32 && total_heads == 8);
        const auto stream = at::cuda::getCurrentCUDAStream();
        {
          const auto& q_sl = q;
          const auto& o_sl = out;
          constexpr int head_step = 8;
          constexpr int h0 = 0;
          device_qsa::Args a{};
          a.q = reinterpret_cast<const half*>(q_sl.data_ptr());
          a.k_cache = k_cache.data_ptr<int8_t>();
          a.v_cache = v_cache.data_ptr<int8_t>();
          a.k_scales = k_scales.data_ptr<float>();
          a.v_scales = v_scales.data_ptr<float>();
          a.kb_s = k_cache.stride(0);
          a.kt_s = k_cache.stride(1);
          a.vb_s = v_cache.stride(0);
          a.vt_s = v_cache.stride(1);
          a.ksb_s = k_scales.stride(0);
          a.kst_s = k_scales.stride(1);
          a.vsb_s = v_scales.stride(0);
          a.vst_s = v_scales.stride(1);
          a.indices = indices.data_ptr<int>();
          a.table = table.data_ptr<int>();
          a.requests = requests.data_ptr<int>();
          a.positions = positions ? positions->data_ptr<int64_t>() : nullptr;
          a.lengths = lengths ? lengths->data_ptr<int>() : nullptr;
          a.out =
              out_is_f32 ? nullptr : reinterpret_cast<half*>(o_sl.data_ptr());
          a.out_f32 = out_is_f32 ? o_sl.data_ptr<float>() : nullptr;
          if (gate) {
            auto g_sl = gate->narrow(1, h0, head_step);
            a.gate = reinterpret_cast<const half*>(g_sl.data_ptr());
            a.gs0 = g_sl.stride(0);
            a.gs1 = g_sl.stride(1);
          }
          if (lse) {
            auto l_sl = lse->narrow(1, h0, head_step);
            a.lse = l_sl.data_ptr<float>();
            a.ls0 = l_sl.stride(0);
          }
          a.M = static_cast<int>(M);
          a.blocks = static_cast<int>(k_cache.size(0));
          a.page = static_cast<int>(k_cache.size(1));
          a.width = static_cast<int>(indices.size(1));
          a.table_width = static_cast<int>(table.size(1));
          a.num_requests = static_cast<int>(table.size(0));
          a.tiles = 1;
          a.qs0 = q_sl.stride(0);
          a.qs1 = q_sl.stride(1);
          a.is0 = indices.stride(0);
          a.ts0 = table.stride(0);
          a.os0 = o_sl.stride(0);
          a.os1 = o_sl.stride(1);
          if (mode == 0 || (a.page & (a.page - 1))) {
            device_qsa::rows_fp8<3, true, true, true, 8, 0><<<a.M, 256, 0, stream>>>(a);
          } else {
            a.page_shift = __builtin_ctz(static_cast<unsigned>(a.page));
            const bool dense = a.kb_s == a.kt_s * a.page && a.vb_s == a.vt_s * a.page &&
                               a.ksb_s == a.kst_s * a.page && a.vsb_s == a.vst_s * a.page;
            if (dense && mode == 3) {
              device_qsa::rows_fp8<2, true, true, true, 8, 2><<<a.M, 256, 0, stream>>>(a);
            } else if (dense && mode == 2) {
              device_qsa::rows_fp8<3, true, true, true, 8, 2><<<a.M, 256, 0, stream>>>(a);
            } else {
              device_qsa::rows_fp8<3, true, true, true, 8, 1><<<a.M, 256, 0, stream>>>(a);
            }
          }
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
      });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
