#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ void mma8(float (&d)[8], uint32_t a0, uint32_t a1,
                                      uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}


#pragma once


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

static constexpr int SMALL_SLOTS = 4;
static constexpr size_t SMALL_LOW_MAX_BYTES = 65536; // 64 KB
static constexpr size_t SMALL_LOW_HALF_BYTES = SMALL_LOW_MAX_BYTES / 2;

static constexpr int SMALL_PUSH_MAX_BLOCKS = 8;
static constexpr int SMALL1_BLOCKS = 1;
static constexpr int SMALL2_BLOCKS = 2;
static constexpr int SMALL4_BLOCKS = 4;

static constexpr int SMALL8_BLOCKS = 8;
static constexpr size_t SMALL8_MAX_BYTES = 262144; // 256 KB
static constexpr size_t SMALL8_HALF_BYTES = SMALL8_MAX_BYTES / 2;

static constexpr int SMALL_AG_SLOTS = 4;
static constexpr size_t SMALL_AG_MAX_CHUNK = 65536; // 64 KB per rank

static constexpr int HC_SLOTS = 4;
static constexpr size_t HC_DOWN_SLOT_BYTES = 8192;  // up to M=16 * (128+4) * 2B = 4224 B
static constexpr size_t HC_UP_SLOT_BYTES = 32768;   // up to M=16 * 1024 * 2B = 32768 B

static constexpr int LARGE_SLOTS = 2;
static constexpr int LARGE_BLOCKS = 32;

static constexpr int PF_SLOTS = 2;
static constexpr int PF_MAX_PIPE = 32;
static constexpr int PF_NV_BLOCKS = 64;
static constexpr size_t PF_MAX_CHUNK_BYTES = 16 * 1024 * 1024; // 16 MiB

static constexpr int FLAG_STRIDE = 32; // 128 bytes per flag

__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* ptr) {
  uint32_t val;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
}

__device__ __forceinline__ void st_rel_sys(uint32_t* ptr, uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void wait_ge(const uint32_t* ptr, uint32_t target) {
  while (ld_acq_sys(ptr) < target) {
  }
}

__device__ __forceinline__ uint4 add_fp16_u4(uint4 a, uint4 b) {
  uint4 r;
  const __half2* ah = reinterpret_cast<const __half2*>(&a);
  const __half2* bh = reinterpret_cast<const __half2*>(&b);
  __half2* rh = reinterpret_cast<__half2*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 af = __half22float2(ah[i]);
    float2 bf = __half22float2(bh[i]);
    af.x += bf.x;
    af.y += bf.y;
    rh[i] = __float22half2_rn(af);
  }
  return r;
}


struct SmallDevOffs {
  size_t in_off, out_off;
  size_t nv_in_flag_off, nv_in_ack_off, nv_out_flag_off, nv_out_ack_off;
};

struct SmallHostOffs {
  size_t buf_off, flag_off, ack_off;
};

// 32 KiB TP4 reduce. Each rank owns 16 KiB. Local NVLink pairs (0,1),(2,3),
// NUMA peers (0,2),(1,3). One ordered caller stream per rank and handle.
// Every 64-bit system-scope message contains BOTH its tag and its data;
// no cross-address ordering assumption, including for the 3 planes of a tile.
namespace tagwire {
using U64 = unsigned long long;
constexpr int Width=1024, Plane=3*Width;
// Two alternating slots; peer can't complete s+1 without our s+1 transmission,
// which follows completion of our s reads. All cells overwritten once per use.
struct alignas(256) Dev {
  U64 take[2][Plane], give[2][Plane];
  uint32_t epoch[32];
};
struct alignas(256) Host {
  U64 data[2][Plane];
  uint32_t flag[2][32][FLAG_STRIDE];
};
}
struct DevIpcLayout {
  size_t tw;
  SmallDevOffs s1, s2, s4, s8, lg, push;
  size_t sag_in_off, sag_out_off;
  size_t sag_nv1_flag_off, sag_nv1_ack_off, sag_nv2_flag_off, sag_nv2_ack_off;
  size_t hc_down_buf_off, hc_down_flag_off, hc_down_ack_off;
  size_t hc_up_buf_off, hc_up_flag_off, hc_up_ack_off;
  size_t pf_nv_stage_off;
  size_t pf_nv_flag_off, pf_nv_ack_off;
  size_t total_bytes;
};


struct HostRankLayout {
  size_t tw;
  SmallHostOffs s1, s2, s4, s8, lg, push;
  size_t sag_buf_off, sag_flag_off, sag_ack_off;
  size_t pf_buf_off, pf_flag_off, pf_ack_off;
  size_t per_rank_bytes;
};


struct Handle2x2 {
  int tag_path=0;
  int rank;
  int nv_partner;
  int remote_peer;
  int half_id;
  bool remote_numa_write;
  bool use_hw_stream_mem_ops;
  int default_small_blocks;
  int small_push_blocks = 0;
  uint32_t owner_bytes = 0;
  int wave_parts = 0;
  int link_mode=0,link_parts=8;
  bool small_push_register = false;
  int configured_push_blocks = 0;
  int default_pipe_chunks;
  size_t max_bytes;
  size_t large_half_bytes;
  DevIpcLayout dL;
  HostRankLayout hL;

  uint8_t* dev_self = nullptr;
  uint8_t* dev_peer = nullptr;
  uint32_t* d_seq_push = nullptr;
  uint32_t* d_seq_s1 = nullptr;
  uint32_t* d_seq_s2 = nullptr;
  uint32_t* d_seq_s4 = nullptr;
  uint32_t* d_seq_s8 = nullptr;
  uint32_t* d_seq_lg = nullptr;
  uint32_t* d_seq_sag = nullptr;
  uint32_t* d_seq_hc_down = nullptr;
  uint32_t* d_seq_hc_up = nullptr;

  uint8_t* pf_send_dev[PF_SLOTS] = {nullptr, nullptr};
  uint8_t* pf_recv_dev = nullptr;
  uint32_t pf_host_seq = 0;
  uint32_t pf_nv_seq = 0;

  int shm_fd = -1;
  void* host_ptr = nullptr;
  bool host_registered = false;
  uint8_t* host_dev_ptr = nullptr;
  size_t total_shm_bytes = 0;

  bool prefill_parallel_h2d = false;
  cudaStream_t dma_stream = nullptr;
  cudaStream_t h2d_stream = nullptr;
  cudaEvent_t ev_h2d = nullptr;
  cudaEvent_t ev_p1 = nullptr;
  cudaEvent_t ev_d2h[PF_SLOTS] = {nullptr, nullptr};
  bool ev_d2h_recorded[PF_SLOTS] = {false, false};
};
namespace tagwire {
struct Endpoints {Dev *self,*pair; Host *here,*there; int half;};

__device__ __forceinline__ void put(U64* p,U64 data) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(p),"l"(data) : "memory");
}
__device__ __forceinline__ U64 get(const U64* p) {
  U64 x;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(x) : "l"(p) : "memory");
  return x;
}
__device__ __forceinline__ void publish(U64* p,uint4 x,unsigned tag) {
  // 3+3+2 half elements; no floating-point representation reserved as a flag.
  const U64 seq=U64(tag)<<48;
  put(p,seq|(U64(x.y&65535)<<32)|x.x);
  put(p+Width,seq|(U64(x.y>>16)<<32)|x.z);
  put(p+2*Width,seq|x.w);
}
__device__ __forceinline__ uint4 arrive(const U64* p,unsigned tag) {
  U64 u,v,w;
  do {
    u=get(p); v=get(p+Width); w=get(p+2*Width);
  } while(((u>>48)!=tag)|((v>>48)!=tag)|((w>>48)!=tag));
  return make_uint4(unsigned(u), (unsigned(u>>32)&65535)|(unsigned(v>>32)<<16),
                    unsigned(v),unsigned(w));
}
static Endpoints endpoints(Handle2x2* h,int i) {
  auto* host=h->host_dev_ptr+h->hL.tw;
  Endpoints m{reinterpret_cast<Dev*>(h->dev_self+h->dL.tw)+i,
              reinterpret_cast<Dev*>(h->dev_peer+h->dL.tw)+i,
              reinterpret_cast<Host*>(host+h->rank*h->hL.per_rank_bytes)+i,
              reinterpret_cast<Host*>(host+h->remote_peer*h->hL.per_rank_bytes)+i,h->half_id};
  return m;
}
}
template<int N, int Window>
__device__ __forceinline__ void down_pipe(const uint4* __restrict__ a, const uint4* __restrict__ w,
                           float* __restrict__ sums) {
  constexpr int Parts = N==272 ? 22:19;
  constexpr int Length = N==272 ? 48:56;
  const int lane=threadIdx.x, group=(lane>>2)&3;
  const int z=blockIdx.x;
  const int tile=blockIdx.y;
  const int r=(lane&3) | ((lane&16)>>2);
  const int n0=tile*32+group*8;
  const uint4* ax=a + r*1024+z*Length;
  const uint4* bw=w + ((n0<N?n0:0)+r)*1024+z*Length;
  float d[8]={};
  if (z==Parts-1) pipe_mma<16,Window>(d,ax,bw);
  else pipe_mma<Length,Window>(d,ax,bw);
  if (n0<N) {
#pragma unroll
    for (int e=0; e<8; e+=2) {
      const int row = (e&2) | ((lane&16)>>2) | (lane&1);
      const int col = n0 + (lane&2) + (e&4);
      *reinterpret_cast<float2*>(sums+(z*8+row)*N+col) = make_float2(d[e],d[e+1]);
    }
  }
}

__device__ __forceinline__ half activate(float v) {
  const float x = __half2float(__float2half_rn(v)) * .25f;
  float e, inv;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x*1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.f+e));
  return __float2half_rn(x*inv);
}

template <int N, bool Raw>
__global__ void finish_down(const float* __restrict__ sums, half* __restrict__ out,
                            half* __restrict__ inj) {
  constexpr int Parts = N==272 ? 22:19;
  const int idx=blockIdx.x*32+threadIdx.x;
  float x=sums[idx];
#pragma unroll
  for (int z=1; z<Parts; ++z) x=__fadd_rn(x, sums[z*8*N+idx]);
  if constexpr (Raw) out[idx]=__float2half_rn(x);
  else {
    const int r=idx/N, c=idx%N;
    if (c < 256) out[r*256+c]=activate(x);
    else if (c<260) inj[r*4+c-256]=__float2half_rn(x);
  }
}


__device__ __forceinline__ float sigmoid_h(float g) {
  float v, p = -__half2float(__float2half_rn(g)) * 1.4426950408889634f;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(v) : "f"(p));
  return __fdividef(1.0f, 1.0f + v);
}


__device__ __forceinline__ void mix(const float (&d)[8],const half* x,half* out,int warp) {
  int lane = threadIdx.x & 31, group = (lane >> 2) & 3;
  int base_col = 8 * warp + group * 2048;
#pragma unroll
  for (int e=0;e<8;e+=2) {
    int row = (e & 2) | ((lane & 16) >> 2) | (lane & 1);
    int col = base_col + (lane & 2) + (e & 4);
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
template<int N, int Window>
__device__ __forceinline__ void down_flat(const uint4* __restrict__ a, const uint4* __restrict__ w,
                           float* __restrict__ sums) {
  constexpr int Parts = N==272 ? 22:19;
  constexpr int Length = N==272 ? 48:56;
  const int lane=threadIdx.x, group=(lane>>2)&3;
  const int z=blockIdx.x%Parts;
  const int tile=blockIdx.x/Parts;
  const int r=(lane&3) | ((lane&16)>>2);
  const int n0=tile*32+group*8;
  const uint4* ax=a + r*1024+z*Length;
  const uint4* bw=w + ((n0<N?n0:0)+r)*1024+z*Length;
  float d[8]={};
  if (z==Parts-1) pipe_mma<16,Window>(d,ax,bw);
  else pipe_mma<Length,Window>(d,ax,bw);
  if (n0<N) {
#pragma unroll
    for (int e=0; e<8; e+=2) {
      const int row = (e&2) | ((lane&16)>>2) | (lane&1);
      const int col = n0 + (lane&2) + (e&4);
      *reinterpret_cast<float2*>(sums+(z*8+row)*N+col) = make_float2(d[e],d[e+1]);
    }
  }
}
template <int N, bool Raw>
__device__ __forceinline__ void fold(const float* __restrict__ sums, half* __restrict__ out,
                            half* __restrict__ inj) {
  constexpr int Parts = N==272 ? 22:19;
  const int idx=blockIdx.x*32+threadIdx.x;
  float x=sums[idx];
#pragma unroll
  for (int z=1; z<Parts; ++z) x=__fadd_rn(x, sums[z*8*N+idx]);
  if constexpr (Raw) out[idx]=__float2half_rn(x);
  else {
    const int r=idx/N, c=idx%N;
    if (c < 256) out[r*256+c]=activate(x);
    else if (c<260) inj[r*4+c-256]=__float2half_rn(x);
  }
}


__device__ __forceinline__ uint4 small_push_load(const uint4* ptr) {
  uint4 value;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(ptr) : "memory");
  return value;
}

