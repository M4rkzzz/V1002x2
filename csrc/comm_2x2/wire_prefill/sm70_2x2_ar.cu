#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cerrno>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      throw std::runtime_error(std::string("CUDA error: ") +                   \
                               cudaGetErrorString(err__) + " at " + __FILE__ + \
                               ":" + std::to_string(__LINE__));                \
    }                                                                          \
  } while (0)

#define CU_CHECK(call)                                                         \
  do {                                                                         \
    CUresult err__ = (call);                                                   \
    if (err__ != CUDA_SUCCESS) {                                               \
      const char* s__ = nullptr;                                               \
      cuGetErrorString(err__, &s__);                                           \
      throw std::runtime_error(std::string("CU error: ") +                     \
                               (s__ ? s__ : std::to_string((int)err__)) +      \
                               " at " + __FILE__ + ":" +                       \
                               std::to_string(__LINE__));                      \
    }                                                                          \
  } while (0)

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

__device__ __forceinline__ float dot_fp16_u4(uint4 a, uint4 b) {
  const __half2* ah = reinterpret_cast<const __half2*>(&a);
  const __half2* bh = reinterpret_cast<const __half2*>(&b);
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 af = __half22float2(ah[i]);
    float2 bf = __half22float2(bh[i]);
    s = fmaf(af.x, bf.x, s);
    s = fmaf(af.y, bf.y, s);
  }
  return s;
}

__global__ void signal_sys_flag_kernel(uint32_t* flag, uint32_t val) {
  __threadfence_system();
  st_rel_sys(flag, val);
}

__global__ void wait_sys_flag_kernel(const uint32_t* flag, uint32_t target) {
  wait_ge(flag, target);
}

static inline size_t int8_g128_wire_bytes(size_t fp16_bytes) {
  size_t num_elems = fp16_bytes / 2;
  size_t num_groups = (num_elems + 127) / 128;
  size_t q_bytes = (num_elems + 15) & ~size_t(15);
  size_t s_bytes = (num_groups * 2 + 15) & ~size_t(15);
  return q_bytes + s_bytes;
}

__global__ void quantize_fp16_to_int8_g128_kernel(
    const __half* __restrict__ src,
    int8_t* __restrict__ dst_q,
    __half* __restrict__ dst_s,
    uint32_t num_groups) {
  const uint32_t g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (g >= num_groups) return;
  const int lane = threadIdx.x & 31;
  const uint32_t base = g * 128 + lane * 4;

  const __half2 h0 = *reinterpret_cast<const __half2*>(src + base);
  const __half2 h1 = *reinterpret_cast<const __half2*>(src + base + 2);
  float2 f0 = __half22float2(h0);
  float2 f1 = __half22float2(h1);

  float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
  }
  float scale = amax * (1.0f / 127.0f);
  float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

  if (lane == 0) {
    dst_s[g] = __float2half_rn(scale);
  }
  int q0 = max(-127, min(127, __float2int_rn(f0.x * inv_scale)));
  int q1 = max(-127, min(127, __float2int_rn(f0.y * inv_scale)));
  int q2 = max(-127, min(127, __float2int_rn(f1.x * inv_scale)));
  int q3 = max(-127, min(127, __float2int_rn(f1.y * inv_scale)));

  uint32_t packed = (uint32_t(uint8_t(int8_t(q0)))) |
                    (uint32_t(uint8_t(int8_t(q1))) << 8) |
                    (uint32_t(uint8_t(int8_t(q2))) << 16) |
                    (uint32_t(uint8_t(int8_t(q3))) << 24);
  *reinterpret_cast<uint32_t*>(dst_q + base) = packed;
}

template <bool ADD_TO_DST>
__global__ void dequant_int8_g128_to_fp16_kernel(
    const int8_t* __restrict__ src_q,
    const __half* __restrict__ src_s,
    __half* __restrict__ dst,
    uint32_t num_groups) {
  const uint32_t g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (g >= num_groups) return;
  const int lane = threadIdx.x & 31;
  const uint32_t base = g * 128 + lane * 4;

  float scale = __half2float(src_s[g]);
  uint32_t packed = *reinterpret_cast<const uint32_t*>(src_q + base);
  float f0 = float(int8_t(packed & 0xff)) * scale;
  float f1 = float(int8_t((packed >> 8) & 0xff)) * scale;
  float f2 = float(int8_t((packed >> 16) & 0xff)) * scale;
  float f3 = float(int8_t((packed >> 24) & 0xff)) * scale;

  if constexpr (ADD_TO_DST) {
    float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(dst + base));
    float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(dst + base + 2));
    f0 += d0.x; f1 += d0.y;
    f2 += d1.x; f3 += d1.y;
  }
  *reinterpret_cast<__half2*>(dst + base) = __float22half2_rn(make_float2(f0, f1));
  *reinterpret_cast<__half2*>(dst + base + 2) = __float22half2_rn(make_float2(f2, f3));
}

__global__ void add_fp16_inplace_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, uint32_t nvecs) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t i = idx; i < nvecs; i += stride) {
    dst[i] = add_fp16_u4(dst[i], src[i]);
  }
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
#include "layout.cuh"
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

static size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

static void alloc_small_dev(size_t& cur, SmallDevOffs& o, int slots, size_t half_bytes, int blocks) {
  o.in_off = cur; cur += align256(slots * half_bytes);
  o.out_off = cur; cur += align256(slots * half_bytes);
  size_t fb = align256(slots * blocks * FLAG_STRIDE * sizeof(uint32_t));
  o.nv_in_flag_off = cur; cur += fb;
  o.nv_in_ack_off = cur; cur += fb;
  o.nv_out_flag_off = cur; cur += fb;
  o.nv_out_ack_off = cur; cur += fb;
}

static void alloc_small_host(size_t& cur, SmallHostOffs& o, int slots, size_t half_bytes, int blocks) {
  o.buf_off = cur; cur += align256(slots * half_bytes);
  size_t fb = align256(slots * blocks * FLAG_STRIDE * sizeof(uint32_t));
  o.flag_off = cur; cur += fb;
  o.ack_off = cur; cur += fb;
}

static DevIpcLayout compute_dev_layout(size_t max_bytes) {
  DevIpcLayout L{};
  size_t cur = 0;
  size_t large_half = align256(max_bytes / 2);

  alloc_small_dev(cur, L.s1, SMALL_SLOTS, SMALL_LOW_HALF_BYTES, SMALL1_BLOCKS);
  alloc_small_dev(cur, L.s2, SMALL_SLOTS, SMALL_LOW_HALF_BYTES, SMALL2_BLOCKS);
  alloc_small_dev(cur, L.s4, SMALL_SLOTS, SMALL_LOW_HALF_BYTES, SMALL4_BLOCKS);
  alloc_small_dev(cur, L.s8, SMALL_SLOTS, SMALL8_HALF_BYTES, SMALL8_BLOCKS);
  alloc_small_dev(cur, L.lg, LARGE_SLOTS, large_half, LARGE_BLOCKS);

  L.sag_in_off = cur; cur += align256(SMALL_AG_SLOTS * SMALL_AG_MAX_CHUNK);
  L.sag_out_off = cur; cur += align256(SMALL_AG_SLOTS * SMALL_AG_MAX_CHUNK);
  size_t sag_fb = align256(SMALL_AG_SLOTS * FLAG_STRIDE * sizeof(uint32_t));
  L.sag_nv1_flag_off = cur; cur += sag_fb;
  L.sag_nv1_ack_off = cur; cur += sag_fb;
  L.sag_nv2_flag_off = cur; cur += sag_fb;
  L.sag_nv2_ack_off = cur; cur += sag_fb;

  size_t hc_fb = align256(HC_SLOTS * FLAG_STRIDE * sizeof(uint32_t));
  L.hc_down_buf_off = cur; cur += align256(HC_SLOTS * HC_DOWN_SLOT_BYTES);
  L.hc_down_flag_off = cur; cur += hc_fb;
  L.hc_down_ack_off = cur; cur += hc_fb;
  L.hc_up_buf_off = cur; cur += align256(HC_SLOTS * HC_UP_SLOT_BYTES);
  L.hc_up_flag_off = cur; cur += hc_fb;
  L.hc_up_ack_off = cur; cur += hc_fb;

  L.pf_nv_stage_off = cur; cur += align256(2 * PF_MAX_CHUNK_BYTES);
  size_t pf_fb = align256(PF_NV_BLOCKS * FLAG_STRIDE * sizeof(uint32_t));
  L.pf_nv_flag_off = cur; cur += pf_fb;
  L.pf_nv_ack_off = cur; cur += pf_fb;

  L.push.in_off = cur;
  cur += align256(SMALL_SLOTS * SMALL_LOW_MAX_BYTES);
  size_t push_fb = align256(SMALL_SLOTS * SMALL_PUSH_MAX_BLOCKS * FLAG_STRIDE * sizeof(uint32_t));
  L.push.nv_in_flag_off = cur; cur += push_fb;
  L.push.nv_in_ack_off = cur; cur += push_fb;
  L.tw=cur; cur+=sizeof(tagwire::Dev)*6;
  L.total_bytes = cur + sizeof(neon::Device);
  return L;
}

struct HostRankLayout {
  size_t tw;
  SmallHostOffs s1, s2, s4, s8, lg, push;
  size_t sag_buf_off, sag_flag_off, sag_ack_off;
  size_t pf_buf_off, pf_flag_off, pf_ack_off;
  size_t per_rank_bytes;
};

static HostRankLayout compute_host_layout(size_t max_bytes) {
  HostRankLayout H{};
  size_t cur = 0;
  size_t large_half = align256(max_bytes / 2);

  alloc_small_host(cur, H.s1, SMALL_SLOTS, SMALL_LOW_HALF_BYTES, SMALL1_BLOCKS);
  alloc_small_host(cur, H.s2, SMALL_SLOTS, SMALL_LOW_HALF_BYTES, SMALL2_BLOCKS);
  alloc_small_host(cur, H.s4, SMALL_SLOTS, SMALL_LOW_HALF_BYTES, SMALL4_BLOCKS);
  alloc_small_host(cur, H.s8, SMALL_SLOTS, SMALL8_HALF_BYTES, SMALL8_BLOCKS);
  alloc_small_host(cur, H.lg, LARGE_SLOTS, large_half, LARGE_BLOCKS);

  H.sag_buf_off = cur; cur += align256(SMALL_AG_SLOTS * SMALL_AG_MAX_CHUNK);
  size_t sag_fb = align256(SMALL_AG_SLOTS * FLAG_STRIDE * sizeof(uint32_t));
  H.sag_flag_off = cur; cur += sag_fb;
  H.sag_ack_off = cur; cur += sag_fb;

  // Leave a page boundary between prefill data and the decode staging area.
  constexpr size_t page_alignment = 64 * 1024;
  cur = (cur + page_alignment - 1) & ~(page_alignment - 1);
  H.pf_buf_off = cur; cur += align256(PF_SLOTS * PF_MAX_CHUNK_BYTES);
  H.pf_flag_off = cur; cur += align256(PF_SLOTS * PF_MAX_PIPE * FLAG_STRIDE * sizeof(uint32_t));
  H.pf_ack_off = cur; cur += align256(PF_SLOTS * FLAG_STRIDE * sizeof(uint32_t));

  alloc_small_host(cur, H.push, SMALL_SLOTS, SMALL_LOW_MAX_BYTES, SMALL_PUSH_MAX_BLOCKS);
  H.tw=cur; cur+=sizeof(tagwire::Host)*6;
  cur += sizeof(neon::Host);
  H.per_rank_bytes = (cur + (2 * 1024 * 1024 - 1)) & ~size_t(2 * 1024 * 1024 - 1);
  return H;
}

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

#include "small_push.cuh"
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

// Path 0 uses tagged words only on NVLink. 1 also carries the host hop in-band.
// 2 first waits for the first host word of a warp to avoid flooding PCIe with polls.
template<int Path, int Threads, bool Pair>
__global__ void reduce32(const uint4* a,const uint4* b,uint4* out,Endpoints m) {
  int c=blockIdx.x,t=threadIdx.x,i=c*Threads+t;
  int own=m.half*Width+i, other=(1-m.half)*Width+i;
  __shared__ unsigned seq;
  if(!t) seq=++m.self->epoch[c];
  uint4 x=a[own], y=a[other];
  if constexpr(Pair) {x=add_fp16_u4(x,b[own]);y=add_fp16_u4(y,b[other]);}
  __syncthreads();
  unsigned s=seq, slot=s&1, tag=(s+0xff00u)&65535u;
  publish(m.pair->take[slot]+i,y,tag);
  uint4 part=add_fp16_u4(x,arrive(m.self->take[slot]+i,tag));
  uint4 remote;
  if constexpr(Path==0) {
    small_push_store(reinterpret_cast<uint4*>(m.there->data[slot])+i,part);
    __syncthreads();
    if(t==0){
      st_rel_sys(m.there->flag[slot][c],s);
      while(ld_acq_sys(m.here->flag[slot][c])!=s){}
    }
    __syncthreads();
    remote=small_push_load(reinterpret_cast<const uint4*>(m.here->data[slot])+i);
  } else {
    publish(m.there->data[slot]+i,part,tag);
    if constexpr(Path==2) {
      if(!(t&31)) while((get(m.here->data[slot]+i)>>48)!=tag){}
      __syncwarp();
    }
    remote=arrive(m.here->data[slot]+i,tag);
  }
  uint4 sum=add_fp16_u4(part,remote);
  publish(m.pair->give[slot]+i,sum,tag);
  out[own]=sum;
  out[other]=arrive(m.self->give[slot]+i,tag);
}

template<bool Pair>
static void launch(Handle2x2* h,const uint4* a,const uint4* b,uint4* out,cudaStream_t stream){
  // Disjoint counters and storage for each bench variant. The model selects once.
  int i=h->tag_path-1;
  auto* host=h->host_dev_ptr+h->hL.tw;
  Endpoints m{reinterpret_cast<Dev*>(h->dev_self+h->dL.tw)+i,
              reinterpret_cast<Dev*>(h->dev_peer+h->dL.tw)+i,
              reinterpret_cast<Host*>(host+h->rank*h->hL.per_rank_bytes)+i,
              reinterpret_cast<Host*>(host+h->remote_peer*h->hL.per_rank_bytes)+i,h->half_id};
  switch (h->tag_path) {
    case 1: reduce32<0,128,Pair><<<8,128,0,stream>>>(a,b,out,m);break;
    case 2: reduce32<1,128,Pair><<<8,128,0,stream>>>(a,b,out,m);break;
    case 3: reduce32<2,128,Pair><<<8,128,0,stream>>>(a,b,out,m);break;
    case 4: reduce32<0,64,Pair><<<16,64,0,stream>>>(a,b,out,m);break;
    case 5: reduce32<1,64,Pair><<<16,64,0,stream>>>(a,b,out,m);break;
    case 6: reduce32<2,64,Pair><<<16,64,0,stream>>>(a,b,out,m);break;
  }
}
}


// ======================== DECODE SMALL AR & SMALL AG ========================
template <int N_SLOTS, int N_BLOCKS, int MAX_REG, bool SUM2>
__global__ void sm70_2x2_ar_small_kernel(
    const uint4* __restrict__ inp_a,
    const uint4* __restrict__ inp_b,
    uint4* __restrict__ out,
    uint32_t total_vecs,
    int half_id,
    size_t half_slot_bytes,
    uint8_t* __restrict__ my_in_base,
    uint8_t* __restrict__ peer_in_base,
    uint8_t* __restrict__ my_out_base,
    uint8_t* __restrict__ peer_out_base,
    uint32_t* __restrict__ my_nv_in_flag,
    const uint32_t* __restrict__ peer_nv_in_flag,
    uint32_t* __restrict__ my_nv_in_ack,
    const uint32_t* __restrict__ peer_nv_in_ack,
    uint32_t* __restrict__ my_nv_out_flag,
    const uint32_t* __restrict__ peer_nv_out_flag,
    uint32_t* __restrict__ my_nv_out_ack,
    const uint32_t* __restrict__ peer_nv_out_ack,
    uint8_t* __restrict__ my_host_base,
    const uint8_t* __restrict__ remote_host_base,
    uint32_t* __restrict__ my_host_flag,
    const uint32_t* __restrict__ remote_host_flag,
    uint32_t* __restrict__ my_host_ack,
    const uint32_t* __restrict__ remote_host_ack,
    uint32_t* __restrict__ d_seq) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;

  __shared__ uint32_t s_seq;
  if (tid == 0) {
    uint32_t seq = d_seq[b] + 1;
    d_seq[b] = seq;
    s_seq = seq;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const uint32_t slot = seq & (N_SLOTS - 1);
  const int fidx = (slot * N_BLOCKS + b) * FLAG_STRIDE;

  const uint32_t half0_vecs = total_vecs / 2;
  const uint32_t half1_vecs = total_vecs - half0_vecs;

  const uint32_t my_start = (half_id == 0) ? 0 : half0_vecs;
  const uint32_t my_len = (half_id == 0) ? half0_vecs : half1_vecs;
  const uint32_t pt_start = (half_id == 0) ? half0_vecs : 0;
  const uint32_t pt_len = (half_id == 0) ? half1_vecs : half0_vecs;

  const uint32_t my_s0 = (uint64_t(my_len) * b) / N_BLOCKS;
  const uint32_t my_s1 = (uint64_t(my_len) * (b + 1)) / N_BLOCKS;
  const uint32_t pt_s0 = (uint64_t(pt_len) * b) / N_BLOCKS;
  const uint32_t pt_s1 = (uint64_t(pt_len) * (b + 1)) / N_BLOCKS;

  uint4* my_in = reinterpret_cast<uint4*>(my_in_base + slot * half_slot_bytes);
  const uint4* peer_in = reinterpret_cast<const uint4*>(peer_in_base + slot * half_slot_bytes);
  uint4* my_out = reinterpret_cast<uint4*>(my_out_base + slot * half_slot_bytes);
  const uint4* peer_out = reinterpret_cast<const uint4*>(peer_out_base + slot * half_slot_bytes);
  uint4* my_host = reinterpret_cast<uint4*>(my_host_base + slot * half_slot_bytes);
  const uint4* remote_host = reinterpret_cast<const uint4*>(remote_host_base + slot * half_slot_bytes);

  if (tid == 0 && seq > N_SLOTS) {
    wait_ge(&peer_nv_in_ack[fidx], seq - N_SLOTS);
  }
  __syncthreads();

  for (uint32_t i = pt_s0 + tid; i < pt_s1; i += blockDim.x) {
    uint4 v = inp_a[pt_start + i];
    if constexpr (SUM2) {
      v = add_fp16_u4(v, inp_b[pt_start + i]);
    }
    my_in[i] = v;
  }
  __syncthreads();
  if (tid == 0) {
    st_rel_sys(&my_nv_in_flag[fidx], seq);
    wait_ge(&peer_nv_in_flag[fidx], seq);
    if (seq > N_SLOTS) {
      wait_ge(&remote_host_ack[fidx], seq - N_SLOTS);
    }
  }
  __syncthreads();

  uint4 reg_local[MAX_REG];
  int k = 0;
  for (uint32_t i = my_s0 + tid; i < my_s1; i += blockDim.x, ++k) {
    uint4 v = inp_a[my_start + i];
    if constexpr (SUM2) {
      v = add_fp16_u4(v, inp_b[my_start + i]);
    }
    uint4 pv = peer_in[i];
    uint4 sum_local = add_fp16_u4(v, pv);
    if (k < MAX_REG) {
      reg_local[k] = sum_local;
    } else {
      out[my_start + i] = sum_local;
    }
    my_host[i] = sum_local;
  }
  __syncthreads();
  if (tid == 0) {
    st_rel_sys(&my_nv_in_ack[fidx], seq);
    st_rel_sys(&my_host_flag[fidx], seq);
    wait_ge(&remote_host_flag[fidx], seq);
    if (seq > N_SLOTS) {
      wait_ge(&peer_nv_out_ack[fidx], seq - N_SLOTS);
    }
  }
  __syncthreads();

  k = 0;
  for (uint32_t i = my_s0 + tid; i < my_s1; i += blockDim.x, ++k) {
    uint4 sl = (k < MAX_REG) ? reg_local[k] : out[my_start + i];
    uint4 rv = remote_host[i];
    uint4 total = add_fp16_u4(sl, rv);
    out[my_start + i] = total;
    my_out[i] = total;
  }
  __syncthreads();
  if (tid == 0) {
    st_rel_sys(&my_host_ack[fidx], seq);
    st_rel_sys(&my_nv_out_flag[fidx], seq);
    wait_ge(&peer_nv_out_flag[fidx], seq);
  }
  __syncthreads();

  for (uint32_t i = pt_s0 + tid; i < pt_s1; i += blockDim.x) {
    out[pt_start + i] = peer_out[i];
  }
  __syncthreads();
  if (tid == 0) {
    st_rel_sys(&my_nv_out_ack[fidx], seq);
  }
}

__global__ void sm70_2x2_small_ag_kernel(
    const uint32_t* __restrict__ inp,
    uint32_t* __restrict__ out,
    uint32_t chunk_u32s,
    int rank,
    uint8_t* __restrict__ my_nv1_base,
    const uint8_t* __restrict__ peer_nv1_base,
    uint8_t* __restrict__ my_nv2_base,
    const uint8_t* __restrict__ peer_nv2_base,
    uint32_t* __restrict__ my_nv1_flag,
    const uint32_t* __restrict__ peer_nv1_flag,
    uint32_t* __restrict__ my_nv1_ack,
    const uint32_t* __restrict__ peer_nv1_ack,
    uint32_t* __restrict__ my_nv2_flag,
    const uint32_t* __restrict__ peer_nv2_flag,
    uint32_t* __restrict__ my_nv2_ack,
    const uint32_t* __restrict__ peer_nv2_ack,
    uint8_t* __restrict__ my_host_base,
    const uint8_t* __restrict__ remote_host_base,
    uint32_t* __restrict__ my_host_flag,
    const uint32_t* __restrict__ remote_host_flag,
    uint32_t* __restrict__ my_host_ack,
    const uint32_t* __restrict__ remote_host_ack,
    uint32_t* __restrict__ d_seq) {
  const int tid = threadIdx.x;
  __shared__ uint32_t s_seq;
  if (tid == 0) {
    uint32_t seq = d_seq[0] + 1;
    d_seq[0] = seq;
    s_seq = seq;
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const uint32_t slot = seq & (SMALL_AG_SLOTS - 1);
  const int fidx = slot * FLAG_STRIDE;

  uint32_t* my_nv1 = reinterpret_cast<uint32_t*>(my_nv1_base + slot * SMALL_AG_MAX_CHUNK);
  const uint32_t* peer_nv1 = reinterpret_cast<const uint32_t*>(peer_nv1_base + slot * SMALL_AG_MAX_CHUNK);
  uint32_t* my_nv2 = reinterpret_cast<uint32_t*>(my_nv2_base + slot * SMALL_AG_MAX_CHUNK);
  const uint32_t* peer_nv2 = reinterpret_cast<const uint32_t*>(peer_nv2_base + slot * SMALL_AG_MAX_CHUNK);
  uint32_t* my_host = reinterpret_cast<uint32_t*>(my_host_base + slot * SMALL_AG_MAX_CHUNK);
  const uint32_t* remote_host = reinterpret_cast<const uint32_t*>(remote_host_base + slot * SMALL_AG_MAX_CHUNK);

  uint32_t* out_me = out + size_t(rank) * chunk_u32s;
  uint32_t* out_pt = out + size_t(rank ^ 1) * chunk_u32s;
  uint32_t* out_rm = out + size_t(rank ^ 2) * chunk_u32s;
  uint32_t* out_pr = out + size_t(rank ^ 3) * chunk_u32s;

  if (tid == 0 && seq > SMALL_AG_SLOTS) {
    wait_ge(&peer_nv1_ack[fidx], seq - SMALL_AG_SLOTS);
    wait_ge(&remote_host_ack[fidx], seq - SMALL_AG_SLOTS);
  }
  __syncthreads();
  for (uint32_t i = tid; i < chunk_u32s; i += blockDim.x) {
    uint32_t v = inp[i];
    out_me[i] = v;
    my_nv1[i] = v;
    my_host[i] = v;
  }
  __syncthreads();
  if (tid == 0) {
    st_rel_sys(&my_nv1_flag[fidx], seq);
    st_rel_sys(&my_host_flag[fidx], seq);
    wait_ge(&peer_nv1_flag[fidx], seq);
  }
  __syncthreads();
  for (uint32_t i = tid; i < chunk_u32s; i += blockDim.x) {
    out_pt[i] = peer_nv1[i];
  }
  __syncthreads();
  if (tid == 0) {
    st_rel_sys(&my_nv1_ack[fidx], seq);
    wait_ge(&remote_host_flag[fidx], seq);
    if (seq > SMALL_AG_SLOTS) {
      wait_ge(&peer_nv2_ack[fidx], seq - SMALL_AG_SLOTS);
    }
  }
  __syncthreads();
  for (uint32_t i = tid; i < chunk_u32s; i += blockDim.x) {
    uint32_t v = remote_host[i];
    out_rm[i] = v;
    my_nv2[i] = v;
  }
  __syncthreads();
  if (tid == 0) {
    st_rel_sys(&my_host_ack[fidx], seq);
    st_rel_sys(&my_nv2_flag[fidx], seq);
    wait_ge(&peer_nv2_flag[fidx], seq);
  }
  __syncthreads();
  for (uint32_t i = tid; i < chunk_u32s; i += blockDim.x) {
    out_pr[i] = peer_nv2[i];
  }
  __syncthreads();
  if (tid == 0) {
    st_rel_sys(&my_nv2_ack[fidx], seq);
  }
}

// ======================== DECODE LOCAL 2-KERNEL FUSED HC (ZERO NV6 SYNC, ZERO EXTRA VRAM) ========================
// Kernel 1: Fused down_proj [N, 8192] + silu(x / 4) for lora [M, 256] and raw inj [M, 4]
// Grid = (N + 3) / 4 (= 65 blocks, 1 wave on 80 SMs!), Block = 256 (8 warps cooperate on K=8192)
template <int MAX_M>
__global__ void local_hc_down_silu_kernel(
    const uint4* __restrict__ xn,      // [M, 1024 uint4]
    const uint4* __restrict__ w_down,  // [N, 1024 uint4]
    __half* __restrict__ out_lora,     // [M, 256]
    __half* __restrict__ out_inj,      // [M, 4] or nullptr
    int M, int N, int has_inj) {
  const int n_base = blockIdx.x * 4;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  float acc[4][MAX_M];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[r][m] = 0.0f;
  }

  // 256 threads * 4 iters = 1024 uint4 = 8192 FP16
#pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    const int k = tid + iter * 256;
    uint4 xv[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) xv[m] = xn[size_t(m) * 1024 + k];
    }
    uint4 wv[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (n_base + r < N) wv[r] = w_down[size_t(n_base + r) * 1024 + k];
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      if (n_base + r < N) {
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
          if (m < M) acc[r][m] += dot_fp16_u4(wv[r], xv[m]);
        }
      }
    }
  }

  __shared__ float smem[8][4][MAX_M];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        float v = acc[r][m];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          v += __shfl_xor_sync(0xffffffff, v, off);
        }
        if (lane == 0) smem[warp][r][m] = v;
      }
    }
  }
  __syncthreads();

  if (tid < 4 * M) {
    const int r = tid / M;
    const int m = tid % M;
    const int n = n_base + r;
    if (n < N) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) sum += smem[w][r][m];
      if (n < 256) {
        float x = sum * 0.25f;
        out_lora[m * 256 + n] = __float2half_rn(x / (1.0f + __expf(-x)));
      } else if (has_inj && n < 260) {
        out_inj[m * 4 + (n - 256)] = __float2half_rn(sum);
      }
    }
  }
}

// Kernel 2: Fused up_proj [4, 2048, 256] (in-place [8192, 256]) + sigmoid gate_mix / 4 -> out_block [M, 2048]
// Grid = 128 blocks (16 cols/block = 2 cols/warp), Block = 256 (8 warps)
template <int MAX_M>
__global__ void local_hc_up_gatemix_kernel(
    const __half* __restrict__ lora,    // [M, 256]
    const __half* __restrict__ xn,      // [M, 8192] (= [M, 4, 2048])
    const uint4* __restrict__ w_up,     // [4, 2048, 32 uint4] (= in-place up_proj.weight [8192, 256])
    __half* __restrict__ out_block,     // [M, 2048]
    int M) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int col0 = blockIdx.x * 16 + warp * 2;

  __shared__ uint4 s_lora[MAX_M][32];
  const uint4* lora_u4 = reinterpret_cast<const uint4*>(lora);
  for (int idx = tid; idx < M * 32; idx += blockDim.x) {
    s_lora[idx >> 5][idx & 31] = lora_u4[idx];
  }
  __syncthreads();

  float mix0 = 0.0f;
  float mix1 = 0.0f;

#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const size_t base_row = size_t(c) * 2048 + col0;
    const uint4 w0 = w_up[base_row * 32 + lane];
    const uint4 w1 = w_up[(base_row + 1) * 32 + lane];
    float my_d0 = 0.0f;
    float my_d1 = 0.0f;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        uint4 lv = s_lora[m][lane];
        float d0 = dot_fp16_u4(w0, lv);
        float d1 = dot_fp16_u4(w1, lv);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          d0 += __shfl_xor_sync(0xffffffff, d0, off);
          d1 += __shfl_xor_sync(0xffffffff, d1, off);
        }
        if (lane == m) {
          my_d0 = d0;
          my_d1 = d1;
        }
      }
    }
    if (lane < M) {
      float g0 = 1.0f / (1.0f + __expf(-my_d0));
      float g1 = 1.0f / (1.0f + __expf(-my_d1));
      __half2 x2 = *reinterpret_cast<const __half2*>(xn + size_t(lane) * 8192 + c * 2048 + col0);
      float2 xf = __half22float2(x2);
      mix0 = fmaf(g0, xf.x, mix0);
      mix1 = fmaf(g1, xf.y, mix1);
    }
  }

  if (lane < M) {
    __half2 out2 = __floats2half2_rn(mix0 * 0.25f, mix1 * 0.25f);
    *reinterpret_cast<__half2*>(out_block + size_t(lane) * 2048 + col0) = out2;
  }
}

// ======================== DECODE 2-WAY NV6-SHARDED FUSED HC ========================
// Step 1A: Compute local half of hc_down (132 cols on half_id=0 [128 lora + 4 inj], 128 cols on half_id=1)
// Grid = N_half (132 or 128), Block = 256 (8 warps cooperate across K=8192)
template <int MAX_M>
__global__ void nv6_hc_down_gemm_kernel(
    const uint4* __restrict__ xn,          // [M, 1024 uint4]
    const uint4* __restrict__ w_down_half, // [N_half, 1024 uint4]
    __half* __restrict__ out_lora,         // [M, 256]
    __half* __restrict__ out_inj,          // [M, 4] or nullptr
    __half* __restrict__ my_nv_buf_base,   // HC_SLOTS * HC_DOWN_SLOT_BYTES
    const uint32_t* __restrict__ peer_ack,
    const uint32_t* __restrict__ d_seq,
    int M, int half_id, int has_inj) {
  const int n = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  // Read next seq (seq will be incremented by the exchange kernel right after!)
  const uint32_t seq = d_seq[0] + 1;
  const uint32_t slot = seq & (HC_SLOTS - 1);
  if (tid == 0 && seq > HC_SLOTS) {
    wait_ge(&peer_ack[slot * FLAG_STRIDE], seq - HC_SLOTS);
  }
  __syncthreads();

  float acc[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

  const uint4* w_row = w_down_half + size_t(n) * 1024;
  // 256 threads * 4 uint4 = 1024 uint4 (= 8192 FP16)
#pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    const int k = tid + iter * 256;
    const uint4 wv = w_row[k];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        acc[m] += dot_fp16_u4(wv, xn[size_t(m) * 1024 + k]);
      }
    }
  }

  // Warp reduce
  __shared__ float smem[8][MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, off);
      }
      if (lane == 0) smem[warp][m] = v;
    }
  }
  __syncthreads();

  if (tid < M) {
    const int m = tid;
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) sum += smem[w][m];

    __half* my_nv = reinterpret_cast<__half*>(reinterpret_cast<uint8_t*>(my_nv_buf_base) + slot * HC_DOWN_SLOT_BYTES);
    if (n < 128) {
      float x = sum * 0.25f; // / HC (= 4)
      float y = x / (1.0f + __expf(-x));
      __half yh = __float2half_rn(y);
      out_lora[m * 256 + half_id * 128 + n] = yh;
      my_nv[m * 132 + n] = yh;
    } else if (has_inj && half_id == 0) {
      int j = n - 128;
      __half ih = __float2half_rn(sum);
      out_inj[m * 4 + j] = ih;
      my_nv[m * 132 + 128 + j] = ih;
    }
  }
}

// Step 1B: 1-block NV6 exchange for hc_down (2 KB!)
__global__ void nv6_hc_down_exchange_kernel(
    __half* __restrict__ out_lora,
    __half* __restrict__ out_inj,
    const uint8_t* __restrict__ peer_nv_buf_base,
    uint32_t* __restrict__ my_flag,
    const uint32_t* __restrict__ peer_flag,
    uint32_t* __restrict__ my_ack,
    uint32_t* __restrict__ d_seq,
    int M, int half_id, int has_inj) {
  const int tid = threadIdx.x;
  __shared__ uint32_t s_seq;
  if (tid == 0) {
    uint32_t seq = d_seq[0] + 1;
    d_seq[0] = seq;
    s_seq = seq;
    __threadfence_system();
    st_rel_sys(&my_flag[(seq & (HC_SLOTS - 1)) * FLAG_STRIDE], seq);
    wait_ge(&peer_flag[(seq & (HC_SLOTS - 1)) * FLAG_STRIDE], seq);
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const uint32_t slot = seq & (HC_SLOTS - 1);
  const __half* peer_nv = reinterpret_cast<const __half*>(peer_nv_buf_base + slot * HC_DOWN_SLOT_BYTES);

  const int peer_col_off = (half_id ^ 1) * 128;
  const int total_lora = M * 128;
  for (int idx = tid; idx < total_lora; idx += blockDim.x) {
    int m = idx >> 7;
    int c = idx & 127;
    out_lora[m * 256 + peer_col_off + c] = peer_nv[m * 132 + c];
  }
  if (has_inj && half_id == 1) {
    for (int idx = tid; idx < M * 4; idx += blockDim.x) {
      int m = idx >> 2;
      int j = idx & 3;
      out_inj[m * 4 + j] = peer_nv[m * 132 + 128 + j];
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_ack[slot * FLAG_STRIDE], seq);
  }
}

// Step 2A: Compute local half of hc_up + fused sigmoid gate_mix (1024 hidden cols per rank!)
// w_up_half layout: [1024, 4, 256] FP16 (contiguous, = [1024, 4, 32 uint4])
// Grid = 128 blocks (8 cols/block), Block = 256 (8 warps, 1 warp per hidden col!)
template <int MAX_M>
__global__ void nv6_hc_up_gatemix_gemm_kernel(
    const __half* __restrict__ lora,       // [M, 256]
    const __half* __restrict__ xn,         // [M, 8192]
    const uint4* __restrict__ w_up_half,   // [1024, 4, 32 uint4]
    __half* __restrict__ out_block,        // [M, 2048]
    uint8_t* __restrict__ my_nv_buf_base,  // HC_SLOTS * HC_UP_SLOT_BYTES
    const uint32_t* __restrict__ peer_ack,
    const uint32_t* __restrict__ d_seq,
    int M, int half_id) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int col = blockIdx.x * 8 + warp;
  const int full_col = half_id * 1024 + col;

  const uint32_t seq = d_seq[0] + 1;
  const uint32_t slot = seq & (HC_SLOTS - 1);
  if (tid == 0 && seq > HC_SLOTS) {
    wait_ge(&peer_ack[slot * FLAG_STRIDE], seq - HC_SLOTS);
  }

  __shared__ uint4 s_lora[MAX_M][32]; // M * 256 FP16 = M * 32 uint4
  const uint4* lora_u4 = reinterpret_cast<const uint4*>(lora);
  for (int idx = tid; idx < M * 32; idx += blockDim.x) {
    s_lora[idx >> 5][idx & 31] = lora_u4[idx];
  }
  __syncthreads();

  float mix[MAX_M];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) mix[m] = 0.0f;

  // 4 HC streams
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint4 wv = w_up_half[(size_t(col) * 4 + c) * 32 + lane];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        float d = dot_fp16_u4(wv, s_lora[m][lane]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          d += __shfl_xor_sync(0xffffffff, d, off);
        }
        if (lane == 0) {
          float g = 1.0f / (1.0f + __expf(-d));
          float xv = __half2float(xn[size_t(m) * 8192 + c * 2048 + full_col]);
          mix[m] = fmaf(g, xv, mix[m]);
        }
      }
    }
  }

  if (lane == 0) {
    __half* my_nv = reinterpret_cast<__half*>(my_nv_buf_base + slot * HC_UP_SLOT_BYTES);
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        __half oh = __float2half_rn(mix[m] * 0.25f);
        out_block[size_t(m) * 2048 + full_col] = oh;
        my_nv[size_t(m) * 1024 + col] = oh;
      }
    }
  }
}

// Step 2B: 1-block NV6 exchange for hc_up (16 KB for M=8!)
__global__ void nv6_hc_up_exchange_kernel(
    __half* __restrict__ out_block,
    const uint8_t* __restrict__ peer_nv_buf_base,
    uint32_t* __restrict__ my_flag,
    const uint32_t* __restrict__ peer_flag,
    uint32_t* __restrict__ my_ack,
    uint32_t* __restrict__ d_seq,
    int M, int half_id) {
  const int tid = threadIdx.x;
  __shared__ uint32_t s_seq;
  if (tid == 0) {
    uint32_t seq = d_seq[0] + 1;
    d_seq[0] = seq;
    s_seq = seq;
    __threadfence_system();
    st_rel_sys(&my_flag[(seq & (HC_SLOTS - 1)) * FLAG_STRIDE], seq);
    wait_ge(&peer_flag[(seq & (HC_SLOTS - 1)) * FLAG_STRIDE], seq);
  }
  __syncthreads();
  const uint32_t seq = s_seq;
  const uint32_t slot = seq & (HC_SLOTS - 1);
  const uint4* peer_nv = reinterpret_cast<const uint4*>(peer_nv_buf_base + slot * HC_UP_SLOT_BYTES);
  uint4* out_u4 = reinterpret_cast<uint4*>(out_block);

  const int peer_col_u4 = (half_id ^ 1) * 128; // 1024 FP16 = 128 uint4
  const int total_u4 = M * 128;
  for (int idx = tid; idx < total_u4; idx += blockDim.x) {
    int m = idx >> 7;
    int c = idx & 127;
    out_u4[m * 256 + peer_col_u4 + c] = peer_nv[idx];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_ack[slot * FLAG_STRIDE], seq);
  }
}

// ======================== PREFILL QSA NV6 HEAD-MERGE & SCATTER ========================
// Split rows [M, 4, 256] -> merged [M/2, 8, 256] across NV6 partner (139 GB/s, 0 cross-QPI!)
// Each row of 4 heads * 256 FP16 = 1024 FP16 = 128 uint4.
__global__ void nv6_qsa_split_heads_kernel(
    const uint4* __restrict__ x_local,   // [M, 128 uint4]
    uint4* __restrict__ x_merged,        // [M/2, 256 uint4]
    int half_M, int half_id,
    uint8_t* __restrict__ my_stage_base,
    const uint8_t* __restrict__ peer_stage_base,
    uint32_t* __restrict__ my_nv_flag,
    const uint32_t* __restrict__ peer_nv_flag,
    uint32_t* __restrict__ my_nv_ack,
    const uint32_t* __restrict__ peer_nv_ack,
    uint32_t nv_seq) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int fidx = b * FLAG_STRIDE;

  const int total_u4 = half_M * 128;
  const int s0 = (int64_t(total_u4) * b) / PF_NV_BLOCKS;
  const int s1 = (int64_t(total_u4) * (b + 1)) / PF_NV_BLOCKS;

  uint4* my_s = reinterpret_cast<uint4*>(my_stage_base);
  const uint4* peer_s = reinterpret_cast<const uint4*>(peer_stage_base);

  if (tid == 0 && nv_seq > 1) {
    wait_ge(&peer_nv_ack[fidx], nv_seq - 1);
  }
  __syncthreads();

  // Even/odd row interleaving for exact causal load balance across NV6 pair!
  // half_id=0 keeps even rows 2*r, sends odd rows 2*r+1; half_id=1 keeps odd rows 2*r+1, sends even rows 2*r.
  const int send_par = half_id ^ 1;
  const int keep_par = half_id;

  for (int i = s0 + tid; i < s1; i += blockDim.x) {
    int r = i >> 7;
    int c = i & 127;
    my_s[i] = x_local[size_t(2 * r + send_par) * 128 + c];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_nv_flag[fidx], nv_seq);
    wait_ge(&peer_nv_flag[fidx], nv_seq);
  }
  __syncthreads();

  // Write merged [half_M, 256 uint4]: heads 0..3 = col 0..127, heads 4..7 = col 128..255
  const int keep_off = (half_id == 0) ? 0 : 128;
  const int peer_off = (half_id == 0) ? 128 : 0;
  for (int i = s0 + tid; i < s1; i += blockDim.x) {
    int r = i >> 7;
    int c = i & 127;
    x_merged[size_t(r) * 256 + keep_off + c] = x_local[size_t(2 * r + keep_par) * 128 + c];
    x_merged[size_t(r) * 256 + peer_off + c] = peer_s[i];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_nv_ack[fidx], nv_seq);
  }
}

// Push Q and gate into the peer's IPC stage. Existing PF kernels pull.
// Pull -> push: this stream finished reading the peer stage before writing it.
// Push -> pull: it finishes reading its own stage before reusing it.
// Push -> push: every stage byte has a fixed CTA owner, independent of M.
// Run every CTA (including empty ones) to advance all flags and acks.
__global__ void nv6_qsa_split_q_gate_kernel(
    const uint4* q, const uint4* gate,
    uint4* __restrict__ qm, uint4* __restrict__ gm,
    int n, int half_id, const uint4* my_stage, uint4* peer_stage,
    uint32_t* my_flag, const uint32_t* peer_flag,
    uint32_t* my_ack, const uint32_t* peer_ack, uint32_t seq) {
  const int tid = threadIdx.x;
  const int fi = blockIdx.x * FLAG_STRIDE;
  const int first = blockIdx.x * blockDim.x + tid;
  const int step = gridDim.x * blockDim.x;
  const int keep = half_id * 128;
  const int send = (half_id ^ 1) * 128;

  if (tid == 0 && seq > 1) wait_ge(peer_ack + fi, seq - 1);
  __syncthreads();
  // Each warp writes [32 uint4 Q, 32 uint4 gate]. n is a multiple of 128,
  // so the last index is exactly 2*n-1 with no padding.
  for (int i = first; i < n; i += step) {
    const int src = (i >> 7) * 256 + send + (i & 127);
    const int j = 2 * i - (i & 31);
    const uint4 qv = q[src], gv = gate[src];
    peer_stage[j] = qv;
    peer_stage[j + 32] = gv;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(my_flag + fi, seq);
  }

  // The kept row parity and output head half coincide. Overlap local
  // copies with peer progress after publishing the ready flag.
  for (int i = first; i < n; i += step) {
    const int idx = (i >> 7) * 256 + keep + (i & 127);
    qm[idx] = q[idx];
    gm[idx] = gate[idx];
  }
  if (tid == 0) wait_ge(peer_flag + fi, seq);
  __syncthreads();
  for (int i = first; i < n; i += step) {
    const int dst = (i >> 7) * 256 + send + (i & 127);
    const int j = 2 * i - (i & 31);
    // Bypass L1 for the peer-written payload after the system acquire.
    qm[dst] = __ldcg(my_stage + j);
    gm[dst] = __ldcg(my_stage + j + 32);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(my_ack + fi, seq);
  }
}

__global__ void nv6_qsa_gather_heads_kernel(
    const uint4* __restrict__ y_merged,  // [M/2, 256 uint4]
    uint4* __restrict__ y_local,         // [M, 128 uint4]
    int half_M, int half_id,
    uint8_t* __restrict__ my_stage_base,
    const uint8_t* __restrict__ peer_stage_base,
    uint32_t* __restrict__ my_nv_flag,
    const uint32_t* __restrict__ peer_nv_flag,
    uint32_t* __restrict__ my_nv_ack,
    const uint32_t* __restrict__ peer_nv_ack,
    uint32_t nv_seq) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int fidx = b * FLAG_STRIDE;

  const int total_u4 = half_M * 128;
  const int s0 = (int64_t(total_u4) * b) / PF_NV_BLOCKS;
  const int s1 = (int64_t(total_u4) * (b + 1)) / PF_NV_BLOCKS;

  uint4* my_s = reinterpret_cast<uint4*>(my_stage_base);
  const uint4* peer_s = reinterpret_cast<const uint4*>(peer_stage_base);

  if (tid == 0 && nv_seq > 1) {
    wait_ge(&peer_nv_ack[fidx], nv_seq - 1);
  }
  __syncthreads();

  const int keep_off = (half_id == 0) ? 0 : 128;
  const int send_off = (half_id == 0) ? 128 : 0;
  const int keep_par = half_id;
  const int recv_par = half_id ^ 1;

  for (int i = s0 + tid; i < s1; i += blockDim.x) {
    int r = i >> 7;
    int c = i & 127;
    y_local[size_t(2 * r + keep_par) * 128 + c] = y_merged[size_t(r) * 256 + keep_off + c];
    my_s[i] = y_merged[size_t(r) * 256 + send_off + c];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_nv_flag[fidx], nv_seq);
    wait_ge(&peer_nv_flag[fidx], nv_seq);
  }
  __syncthreads();

  for (int i = s0 + tid; i < s1; i += blockDim.x) {
    int r = i >> 7;
    int c = i & 127;
    y_local[size_t(2 * r + recv_par) * 128 + c] = peer_s[i];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_nv_ack[fidx], nv_seq);
  }
}

// ======================== PREFILL RS / AG / AR NV6 KERNELS ========================
template <bool SUM2>
__global__ void pf_rs_nv6_kernel(
    const uint4* __restrict__ inp_a, const uint4* __restrict__ inp_b,
    uint4* __restrict__ out, uint4* __restrict__ send_dev,
    uint32_t chunk_vecs, int rank,
    uint8_t* __restrict__ my_stage_base, const uint8_t* __restrict__ peer_stage_base,
    uint32_t* __restrict__ my_nv_flag, const uint32_t* __restrict__ peer_nv_flag,
    uint32_t* __restrict__ my_nv_ack, const uint32_t* __restrict__ peer_nv_ack,
    uint32_t nv_seq, uint32_t start = 0, uint32_t active = 0) {
  const uint32_t len = active ? active : chunk_vecs;
  const int b = blockIdx.x, tid = threadIdx.x, fidx = b * FLAG_STRIDE;
  const uint32_t s0 = start + (uint64_t(len) * b) / PF_NV_BLOCKS;
  const uint32_t s1 = start + (uint64_t(len) * (b + 1)) / PF_NV_BLOCKS;
  const int partner = rank ^ 1, remote = rank ^ 2, partner_remote = rank ^ 3;

  uint4* my_s_p = reinterpret_cast<uint4*>(my_stage_base);
  uint4* my_s_pr = my_s_p + chunk_vecs;
  const uint4* peer_s_me = reinterpret_cast<const uint4*>(peer_stage_base);
  const uint4* peer_s_rem = peer_s_me + chunk_vecs;

  if (tid == 0 && nv_seq > 1) wait_ge(&peer_nv_ack[fidx], nv_seq - 1);
  __syncthreads();

  const uint4* a_p = inp_a + size_t(partner) * chunk_vecs;
  const uint4* a_pr = inp_a + size_t(partner_remote) * chunk_vecs;
  const uint4* b_p = SUM2 ? (inp_b + size_t(partner) * chunk_vecs) : nullptr;
  const uint4* b_pr = SUM2 ? (inp_b + size_t(partner_remote) * chunk_vecs) : nullptr;
  for (uint32_t i = s0 + tid; i < s1; i += blockDim.x) {
    uint4 vp = a_p[i], vpr = a_pr[i];
    if constexpr (SUM2) { vp = add_fp16_u4(vp, b_p[i]); vpr = add_fp16_u4(vpr, b_pr[i]); }
    my_s_p[i] = vp; my_s_pr[i] = vpr;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_nv_flag[fidx], nv_seq);
    wait_ge(&peer_nv_flag[fidx], nv_seq);
  }
  __syncthreads();

  const uint4* a_me = inp_a + size_t(rank) * chunk_vecs;
  const uint4* a_rem = inp_a + size_t(remote) * chunk_vecs;
  const uint4* b_me = SUM2 ? (inp_b + size_t(rank) * chunk_vecs) : nullptr;
  const uint4* b_rem = SUM2 ? (inp_b + size_t(remote) * chunk_vecs) : nullptr;
  for (uint32_t i = s0 + tid; i < s1; i += blockDim.x) {
    uint4 vme = a_me[i], vrem = a_rem[i];
    if constexpr (SUM2) { vme = add_fp16_u4(vme, b_me[i]); vrem = add_fp16_u4(vrem, b_rem[i]); }
    out[i] = add_fp16_u4(vme, peer_s_me[i]);
    send_dev[i] = add_fp16_u4(vrem, peer_s_rem[i]);
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_nv_ack[fidx], nv_seq);
  }
}

__global__ void pf_ar_nv6_half_reduce_kernel(
    const uint4* __restrict__ inp, uint4* __restrict__ out_my_half, uint4* __restrict__ send_dev,
    uint32_t my_start, uint32_t my_len, uint32_t pt_start, uint32_t pt_len,
    uint8_t* __restrict__ my_stage_base, const uint8_t* __restrict__ peer_stage_base,
    uint32_t* __restrict__ my_nv_flag, const uint32_t* __restrict__ peer_nv_flag,
    uint32_t* __restrict__ my_nv_ack, const uint32_t* __restrict__ peer_nv_ack,
    uint32_t nv_seq) {
  const int b = blockIdx.x, tid = threadIdx.x, fidx = b * FLAG_STRIDE;
  const uint32_t my_s0 = (uint64_t(my_len) * b) / PF_NV_BLOCKS;
  const uint32_t my_s1 = (uint64_t(my_len) * (b + 1)) / PF_NV_BLOCKS;
  const uint32_t pt_s0 = (uint64_t(pt_len) * b) / PF_NV_BLOCKS;
  const uint32_t pt_s1 = (uint64_t(pt_len) * (b + 1)) / PF_NV_BLOCKS;
  uint4* my_s = reinterpret_cast<uint4*>(my_stage_base);
  const uint4* peer_s = reinterpret_cast<const uint4*>(peer_stage_base);
  if (tid == 0 && nv_seq > 1) wait_ge(&peer_nv_ack[fidx], nv_seq - 1);
  __syncthreads();
  for (uint32_t i = pt_s0 + tid; i < pt_s1; i += blockDim.x) my_s[i] = inp[pt_start + i];
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_nv_flag[fidx], nv_seq);
    wait_ge(&peer_nv_flag[fidx], nv_seq);
  }
  __syncthreads();
  for (uint32_t i = my_s0 + tid; i < my_s1; i += blockDim.x) {
    uint4 v = add_fp16_u4(inp[my_start + i], peer_s[i]);
    out_my_half[i] = v; send_dev[i] = v;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_nv_ack[fidx], nv_seq);
  }
}

template <bool COPY_SELF>
__global__ void pf_ag_nv6_exchange_kernel(
    const uint4* __restrict__ src_chunk, uint4* __restrict__ dst_self, uint4* __restrict__ dst_partner,
    uint32_t chunk_vecs,
    uint8_t* __restrict__ my_stage_base, const uint8_t* __restrict__ peer_stage_base,
    uint32_t* __restrict__ my_nv_flag, const uint32_t* __restrict__ peer_nv_flag,
    uint32_t* __restrict__ my_nv_ack, const uint32_t* __restrict__ peer_nv_ack,
    uint32_t nv_seq) {
  const int b = blockIdx.x, tid = threadIdx.x, fidx = b * FLAG_STRIDE;
  const uint32_t s0 = (uint64_t(chunk_vecs) * b) / PF_NV_BLOCKS;
  const uint32_t s1 = (uint64_t(chunk_vecs) * (b + 1)) / PF_NV_BLOCKS;
  uint4* my_s = reinterpret_cast<uint4*>(my_stage_base);
  const uint4* peer_s = reinterpret_cast<const uint4*>(peer_stage_base);
  if (tid == 0 && nv_seq > 1) wait_ge(&peer_nv_ack[fidx], nv_seq - 1);
  __syncthreads();
  for (uint32_t i = s0 + tid; i < s1; i += blockDim.x) {
    uint4 v = src_chunk[i];
    my_s[i] = v;
    if constexpr (COPY_SELF) dst_self[i] = v;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_nv_flag[fidx], nv_seq);
    wait_ge(&peer_nv_flag[fidx], nv_seq);
  }
  __syncthreads();
  for (uint32_t i = s0 + tid; i < s1; i += blockDim.x) dst_partner[i] = peer_s[i];
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    st_rel_sys(&my_nv_ack[fidx], nv_seq);
  }
}

// Hardware stream mem ops vs kernel fallback
static inline void stream_wait_ge(Handle2x2* h, cudaStream_t stream, const uint32_t* flag_dev_ptr, uint32_t target) {
  if (h->use_hw_stream_mem_ops) {
    CU_CHECK(cuStreamWaitValue32(
        reinterpret_cast<CUstream>(stream),
        reinterpret_cast<CUdeviceptr>(flag_dev_ptr),
        target,
        CU_STREAM_WAIT_VALUE_GEQ));
  } else {
    wait_sys_flag_kernel<<<1, 1, 0, stream>>>(flag_dev_ptr, target);
  }
}

static inline void stream_signal(Handle2x2* h, cudaStream_t stream, uint32_t* flag_dev_ptr, uint32_t val) {
  if (h->use_hw_stream_mem_ops) {
    CU_CHECK(cuStreamWriteValue32(
        reinterpret_cast<CUstream>(stream),
        reinterpret_cast<CUdeviceptr>(flag_dev_ptr),
        val,
        CU_STREAM_WRITE_VALUE_DEFAULT));
  } else {
    signal_sys_flag_kernel<<<1, 1, 0, stream>>>(flag_dev_ptr, val);
  }
}

static void register_host(int64_t handle_id) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  if (h->host_registered) return;
  CUDA_CHECK(cudaHostRegister(h->host_ptr, h->total_shm_bytes, cudaHostRegisterMapped));
  h->host_registered = true;
  CUDA_CHECK(cudaHostGetDevicePointer(&h->host_dev_ptr, h->host_ptr, 0));
}

static int64_t create_handle_ex(int rank, int64_t max_bytes_i64, const std::string& shm_path,
                                bool remote_numa_write, bool defer_pinning = false,
                                bool peer_prefill_staging = false) {
  if (rank < 0 || rank >= 4) throw std::runtime_error("rank must be 0..3");
  size_t max_bytes = static_cast<size_t>(max_bytes_i64);
  if (max_bytes < SMALL8_MAX_BYTES) max_bytes = SMALL8_MAX_BYTES;
  max_bytes = align256(max_bytes);

  auto* h = new Handle2x2();
  h->rank = rank;
  h->nv_partner = rank ^ 1;
  h->remote_peer = rank ^ 2;
  h->half_id = rank & 1;
  h->remote_numa_write = remote_numa_write;
  h->use_hw_stream_mem_ops = true;
  h->default_small_blocks = 1;
  h->default_pipe_chunks = 4;
  h->max_bytes = max_bytes;
  h->large_half_bytes = align256(max_bytes / 2);
  h->dL = compute_dev_layout(max_bytes);
  h->hL = compute_host_layout(max_bytes);
  h->total_shm_bytes = 4 * h->hL.per_rank_bytes;

  // Check CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V2 (113)
  int dev_id = 0;
  CUDA_CHECK(cudaGetDevice(&dev_id));
  int can_mem_ops = 0;
  if (cuDeviceGetAttribute(&can_mem_ops, static_cast<CUdevice_attribute>(113), dev_id) != CUDA_SUCCESS || !can_mem_ops) {
    h->use_hw_stream_mem_ops = false;
  }

  CUDA_CHECK(cudaMalloc(&h->dev_self, h->dL.total_bytes));
  CUDA_CHECK(cudaMemset(h->dev_self, 0, h->dL.total_bytes));
  CUDA_CHECK(cudaMalloc(&h->d_seq_push, SMALL_PUSH_MAX_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(h->d_seq_push, 0, SMALL_PUSH_MAX_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&h->d_seq_s1, SMALL1_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(h->d_seq_s1, 0, SMALL1_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&h->d_seq_s2, SMALL2_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(h->d_seq_s2, 0, SMALL2_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&h->d_seq_s4, SMALL4_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(h->d_seq_s4, 0, SMALL4_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&h->d_seq_s8, SMALL8_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(h->d_seq_s8, 0, SMALL8_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&h->d_seq_lg, LARGE_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(h->d_seq_lg, 0, LARGE_BLOCKS * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&h->d_seq_sag, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(h->d_seq_sag, 0, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&h->d_seq_hc_down, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(h->d_seq_hc_down, 0, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&h->d_seq_hc_up, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(h->d_seq_hc_up, 0, sizeof(uint32_t)));

  for (int s = 0; s < PF_SLOTS; ++s) {
    CUDA_CHECK(cudaMalloc(&h->pf_send_dev[s], PF_MAX_CHUNK_BYTES));
    CUDA_CHECK(cudaEventCreateWithFlags(&h->ev_d2h[s], cudaEventDisableTiming));
  }
  CUDA_CHECK(cudaMalloc(&h->pf_recv_dev, PF_MAX_CHUNK_BYTES));
  CUDA_CHECK(cudaStreamCreateWithFlags(&h->dma_stream, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&h->ev_p1, cudaEventDisableTiming));

  int flags = O_RDWR | (rank == 0 ? O_CREAT : 0);
  h->shm_fd = open(shm_path.c_str(), flags, 0660);
  if (h->shm_fd < 0) throw std::runtime_error("open shm failed: " + shm_path);
  if (rank == 0) {
    if (ftruncate(h->shm_fd, static_cast<off_t>(h->total_shm_bytes)) != 0) {
      throw std::runtime_error("ftruncate shm failed");
    }
  }
  h->host_ptr = mmap(nullptr, h->total_shm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, h->shm_fd, 0);
  if (h->host_ptr == MAP_FAILED) throw std::runtime_error("mmap shm failed");

  uint8_t* my_slice = static_cast<uint8_t*>(h->host_ptr) + rank * h->hL.per_rank_bytes;
  int my_node = (rank < 2) ? 0 : 1;
  int target_node = remote_numa_write ? (1 - my_node) : my_node;
  unsigned long nodemask = 1UL << target_node;
  if (syscall(__NR_mbind, my_slice, h->hL.per_rank_bytes, 2, &nodemask, 64, 0) < 0 && defer_pinning) {
    std::fprintf(stderr, "[sm70_2x2_ar] rank=%d mbind node=%d: %s\n",
                 rank, target_node, std::strerror(errno));
  }
  if (peer_prefill_staging) {
    // The D2H writer posts across the intersocket link. Its receiver reads
    // its own socket's memory from the PCIe copy engine.
    unsigned long peer_mask = 1UL << (1 - my_node);
    if (syscall(__NR_mbind, my_slice + h->hL.pf_buf_off, PF_SLOTS * PF_MAX_CHUNK_BYTES,
                2, &peer_mask, 64, 0) < 0) {
      std::fprintf(stderr, "[sm70_2x2_ar] rank=%d prefill mbind node=%d: %s\n",
                   rank, 1 - my_node, std::strerror(errno));
    }
  }
  // cudaHostRegister may fault in untouched pages in other ranks' slices.
  // With defer_pinning, the caller synchronizes after every first touch.
  std::memset(my_slice, 0, h->hL.per_rank_bytes);
  if (!defer_pinning) register_host(reinterpret_cast<int64_t>(h));

  return reinterpret_cast<int64_t>(h);
}

static int64_t create_handle(int rank, int64_t max_bytes_i64, const std::string& shm_path) {
  return create_handle_ex(rank, max_bytes_i64, shm_path, false);
}

static void set_tuning(int64_t handle_id, int small_blocks, int pipe_chunks) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  if (small_blocks == 1 || small_blocks == 2 || small_blocks == 4) h->default_small_blocks = small_blocks;
  if (pipe_chunks >= 1 && pipe_chunks <= PF_MAX_PIPE) h->default_pipe_chunks = pipe_chunks;
}

static void set_hw_mem_ops(int64_t handle_id, bool enabled) {
  reinterpret_cast<Handle2x2*>(handle_id)->use_hw_stream_mem_ops = enabled;
}

static void set_prefill_parallel_h2d(int64_t handle_id, bool enabled) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  if (enabled && !h->h2d_stream) {
    CUDA_CHECK(cudaStreamCreateWithFlags(&h->h2d_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&h->ev_h2d, cudaEventDisableTiming));
  }
  h->prefill_parallel_h2d = enabled;
}

static py::bytes get_ipc_handle(int64_t handle_id) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  cudaIpcMemHandle_t ipc;
  CUDA_CHECK(cudaIpcGetMemHandle(&ipc, h->dev_self));
  return py::bytes(reinterpret_cast<const char*>(&ipc), sizeof(ipc));
}

static void connect_peer(int64_t handle_id, const std::string& peer_ipc_bytes) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  if (peer_ipc_bytes.size() != sizeof(cudaIpcMemHandle_t)) throw std::runtime_error("invalid cudaIpcMemHandle size");
  cudaIpcMemHandle_t ipc;
  std::memcpy(&ipc, peer_ipc_bytes.data(), sizeof(ipc));
  CUDA_CHECK(cudaIpcOpenMemHandle(reinterpret_cast<void**>(&h->dev_peer), ipc, cudaIpcMemLazyEnablePeerAccess));
}

template <int N_SLOTS, int N_BLOCKS, int MAX_REG, bool SUM2>
static inline void dispatch_small_ar(
    Handle2x2* h, const SmallDevOffs& dO, const SmallHostOffs& hO, uint32_t* d_seq,
    size_t half_slot_bytes, const uint4* a_ptr, const uint4* b_ptr, uint4* o_ptr,
    uint32_t total_vecs, cudaStream_t stream) {
  uint8_t* my_h = h->host_dev_ptr + h->rank * h->hL.per_rank_bytes;
  uint8_t* rm_h = h->host_dev_ptr + h->remote_peer * h->hL.per_rank_bytes;
  sm70_2x2_ar_small_kernel<N_SLOTS, N_BLOCKS, MAX_REG, SUM2><<<N_BLOCKS, 256, 0, stream>>>(
      a_ptr, b_ptr, o_ptr, total_vecs, h->half_id, half_slot_bytes,
      h->dev_self + dO.in_off, h->dev_peer + dO.in_off,
      h->dev_self + dO.out_off, h->dev_peer + dO.out_off,
      reinterpret_cast<uint32_t*>(h->dev_self + dO.nv_in_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + dO.nv_in_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + dO.nv_in_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + dO.nv_in_ack_off),
      reinterpret_cast<uint32_t*>(h->dev_self + dO.nv_out_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + dO.nv_out_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + dO.nv_out_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + dO.nv_out_ack_off),
      my_h + hO.buf_off, rm_h + hO.buf_off,
      reinterpret_cast<uint32_t*>(my_h + hO.flag_off),
      reinterpret_cast<const uint32_t*>(rm_h + hO.flag_off),
      reinterpret_cast<uint32_t*>(my_h + hO.ack_off),
      reinterpret_cast<const uint32_t*>(rm_h + hO.ack_off),
      d_seq);
}

template <bool SUM2>
static void launch_ar(Handle2x2* h, const torch::Tensor& inp_a, const torch::Tensor* inp_b, torch::Tensor& out, int force_blocks = 0) {
  const size_t nbytes = inp_a.numel() * inp_a.element_size();
  if (nbytes == 0) return;
  if (nbytes > h->max_bytes || (nbytes % 16) != 0) throw std::runtime_error("Unsupported AR nbytes");
  const uint32_t total_vecs = static_cast<uint32_t>(nbytes / 16);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const uint4* a_ptr = reinterpret_cast<const uint4*>(inp_a.data_ptr());
  const uint4* b_ptr = SUM2 ? reinterpret_cast<const uint4*>(inp_b->data_ptr()) : nullptr;
  uint4* o_ptr = reinterpret_cast<uint4*>(out.data_ptr());

  if (nbytes==32768 && !force_blocks && h->tag_path) {
    tagwire::launch<SUM2>(h,a_ptr,b_ptr,o_ptr,stream);
    return;
  }
  if (h->small_push_blocks == 8 && (total_vecs <= 8 * SMALL_PUSH_THREADS ||
      (h->owner_bytes && nbytes >= h->owner_bytes && nbytes <= SMALL_LOW_MAX_BYTES && (total_vecs & 1) == 0)) && force_blocks == 0) {
    launch_small_push<SUM2>(h, a_ptr, b_ptr, o_ptr, total_vecs, stream);
    return;
  }
  if (nbytes <= SMALL_LOW_MAX_BYTES) {
    int nb = (force_blocks > 0) ? force_blocks : h->default_small_blocks;
    if (nb == 1) dispatch_small_ar<SMALL_SLOTS, SMALL1_BLOCKS, 8, SUM2>(h, h->dL.s1, h->hL.s1, h->d_seq_s1, SMALL_LOW_HALF_BYTES, a_ptr, b_ptr, o_ptr, total_vecs, stream);
    else if (nb == 2) dispatch_small_ar<SMALL_SLOTS, SMALL2_BLOCKS, 4, SUM2>(h, h->dL.s2, h->hL.s2, h->d_seq_s2, SMALL_LOW_HALF_BYTES, a_ptr, b_ptr, o_ptr, total_vecs, stream);
    else dispatch_small_ar<SMALL_SLOTS, SMALL4_BLOCKS, 2, SUM2>(h, h->dL.s4, h->hL.s4, h->d_seq_s4, SMALL_LOW_HALF_BYTES, a_ptr, b_ptr, o_ptr, total_vecs, stream);
  } else if (nbytes <= SMALL8_MAX_BYTES) {
    dispatch_small_ar<SMALL_SLOTS, SMALL8_BLOCKS, 4, SUM2>(h, h->dL.s8, h->hL.s8, h->d_seq_s8, SMALL8_HALF_BYTES, a_ptr, b_ptr, o_ptr, total_vecs, stream);
  } else {
    dispatch_small_ar<LARGE_SLOTS, LARGE_BLOCKS, 1, SUM2>(h, h->dL.lg, h->hL.lg, h->d_seq_lg, h->large_half_bytes, a_ptr, b_ptr, o_ptr, total_vecs, stream);
  }
}

static void small_all_gather_out(int64_t handle_id, const torch::Tensor& inp, torch::Tensor& out) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  const size_t chunk_bytes = inp.numel() * inp.element_size();
  if (chunk_bytes == 0) return;
  if (chunk_bytes > SMALL_AG_MAX_CHUNK || (chunk_bytes % 4) != 0) throw std::runtime_error("Unsupported small_ag chunk_bytes");
  const uint32_t chunk_u32s = static_cast<uint32_t>(chunk_bytes / 4);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  uint8_t* my_h = h->host_dev_ptr + h->rank * h->hL.per_rank_bytes;
  uint8_t* rm_h = h->host_dev_ptr + h->remote_peer * h->hL.per_rank_bytes;

  sm70_2x2_small_ag_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(inp.data_ptr()),
      reinterpret_cast<uint32_t*>(out.data_ptr()),
      chunk_u32s, h->rank,
      h->dev_self + h->dL.sag_in_off, h->dev_peer + h->dL.sag_in_off,
      h->dev_self + h->dL.sag_out_off, h->dev_peer + h->dL.sag_out_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.sag_nv1_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.sag_nv1_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.sag_nv1_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.sag_nv1_ack_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.sag_nv2_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.sag_nv2_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.sag_nv2_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.sag_nv2_ack_off),
      my_h + h->hL.sag_buf_off, rm_h + h->hL.sag_buf_off,
      reinterpret_cast<uint32_t*>(my_h + h->hL.sag_flag_off),
      reinterpret_cast<const uint32_t*>(rm_h + h->hL.sag_flag_off),
      reinterpret_cast<uint32_t*>(my_h + h->hL.sag_ack_off),
      reinterpret_cast<const uint32_t*>(rm_h + h->hL.sag_ack_off),
      h->d_seq_sag);
}

static void local_hc_project_out(
    const torch::Tensor& xn,
    const torch::Tensor& w_down,
    const torch::Tensor& w_up,
    torch::Tensor& out_lora,
    torch::Tensor& out_block,
    torch::Tensor& out_inj,
    bool has_inj) {
  const int M = static_cast<int>(xn.size(0));
  if (M <= 0 || M > 16) throw std::runtime_error("local_hc_project_out requires 1 <= M <= 16");
  const int N = static_cast<int>(w_down.size(0));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  __half* inj_ptr = has_inj ? reinterpret_cast<__half*>(out_inj.data_ptr()) : nullptr;
  const int grid_down = (N + 3) / 4;
  if (M <= 8) {
    local_hc_down_silu_kernel<8><<<grid_down, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(xn.data_ptr()),
        reinterpret_cast<const uint4*>(w_down.data_ptr()),
        reinterpret_cast<__half*>(out_lora.data_ptr()),
        inj_ptr, M, N, has_inj ? 1 : 0);
    local_hc_up_gatemix_kernel<8><<<128, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(out_lora.data_ptr()),
        reinterpret_cast<const __half*>(xn.data_ptr()),
        reinterpret_cast<const uint4*>(w_up.data_ptr()),
        reinterpret_cast<__half*>(out_block.data_ptr()), M);
  } else {
    local_hc_down_silu_kernel<16><<<grid_down, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(xn.data_ptr()),
        reinterpret_cast<const uint4*>(w_down.data_ptr()),
        reinterpret_cast<__half*>(out_lora.data_ptr()),
        inj_ptr, M, N, has_inj ? 1 : 0);
    local_hc_up_gatemix_kernel<16><<<128, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(out_lora.data_ptr()),
        reinterpret_cast<const __half*>(xn.data_ptr()),
        reinterpret_cast<const uint4*>(w_up.data_ptr()),
        reinterpret_cast<__half*>(out_block.data_ptr()), M);
  }
}

static void nv6_hc_project_out(
    int64_t handle_id,
    const torch::Tensor& xn,
    const torch::Tensor& w_down_half,
    const torch::Tensor& w_up_half,
    torch::Tensor& out_lora,
    torch::Tensor& out_block,
    torch::Tensor& out_inj,
    bool has_inj) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  const int M = static_cast<int>(xn.size(0));
  if (M <= 0 || M > 16) throw std::runtime_error("nv6_hc_project_out requires 1 <= M <= 16");
  const int n_half = static_cast<int>(w_down_half.size(0));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  __half* inj_ptr = has_inj ? reinterpret_cast<__half*>(out_inj.data_ptr()) : nullptr;
  if (M <= 8) {
    nv6_hc_down_gemm_kernel<8><<<n_half, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(xn.data_ptr()),
        reinterpret_cast<const uint4*>(w_down_half.data_ptr()),
        reinterpret_cast<__half*>(out_lora.data_ptr()),
        inj_ptr,
        reinterpret_cast<__half*>(h->dev_self + h->dL.hc_down_buf_off),
        reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.hc_down_ack_off),
        h->d_seq_hc_down, M, h->half_id, has_inj ? 1 : 0);
  } else {
    nv6_hc_down_gemm_kernel<16><<<n_half, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(xn.data_ptr()),
        reinterpret_cast<const uint4*>(w_down_half.data_ptr()),
        reinterpret_cast<__half*>(out_lora.data_ptr()),
        inj_ptr,
        reinterpret_cast<__half*>(h->dev_self + h->dL.hc_down_buf_off),
        reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.hc_down_ack_off),
        h->d_seq_hc_down, M, h->half_id, has_inj ? 1 : 0);
  }
  nv6_hc_down_exchange_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<__half*>(out_lora.data_ptr()),
      inj_ptr,
      h->dev_peer + h->dL.hc_down_buf_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.hc_down_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.hc_down_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.hc_down_ack_off),
      h->d_seq_hc_down, M, h->half_id, has_inj ? 1 : 0);

  if (M <= 8) {
    nv6_hc_up_gatemix_gemm_kernel<8><<<128, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(out_lora.data_ptr()),
        reinterpret_cast<const __half*>(xn.data_ptr()),
        reinterpret_cast<const uint4*>(w_up_half.data_ptr()),
        reinterpret_cast<__half*>(out_block.data_ptr()),
        h->dev_self + h->dL.hc_up_buf_off,
        reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.hc_up_ack_off),
        h->d_seq_hc_up, M, h->half_id);
  } else {
    nv6_hc_up_gatemix_gemm_kernel<16><<<128, 256, 0, stream>>>(
        reinterpret_cast<const __half*>(out_lora.data_ptr()),
        reinterpret_cast<const __half*>(xn.data_ptr()),
        reinterpret_cast<const uint4*>(w_up_half.data_ptr()),
        reinterpret_cast<__half*>(out_block.data_ptr()),
        h->dev_self + h->dL.hc_up_buf_off,
        reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.hc_up_ack_off),
        h->d_seq_hc_up, M, h->half_id);
  }
  nv6_hc_up_exchange_kernel<<<1, 256, 0, stream>>>(
      reinterpret_cast<__half*>(out_block.data_ptr()),
      h->dev_peer + h->dL.hc_up_buf_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.hc_up_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.hc_up_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.hc_up_ack_off),
      h->d_seq_hc_up, M, h->half_id);
}

static void nv6_qsa_split_heads_out(int64_t handle_id, const torch::Tensor& x_local, torch::Tensor& x_merged) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  const int M = static_cast<int>(x_local.size(0));
  if ((M & 1) != 0 || x_local.size(1) != 4 || x_local.size(2) != 256) {
    throw std::runtime_error("nv6_qsa_split_heads_out requires [even M, 4, 256] fp16");
  }
  const int half_M = M >> 1;
  if (size_t(half_M) * 4 * 256 * 2 > 2 * PF_MAX_CHUNK_BYTES) {
    throw std::runtime_error("nv6_qsa_split_heads_out exceeds stage buffer");
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const uint32_t nv_seq = ++h->pf_nv_seq;
  nv6_qsa_split_heads_kernel<<<PF_NV_BLOCKS, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(x_local.data_ptr()),
      reinterpret_cast<uint4*>(x_merged.data_ptr()),
      half_M, h->half_id,
      h->dev_self + h->dL.pf_nv_stage_off, h->dev_peer + h->dL.pf_nv_stage_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off),
      nv_seq);
}

// True = one fused exchange, false = two legacy splits. Both peers use
// identical M and call order on one ordered stream for this handle.
static bool nv6_qsa_split_q_gate_out(
    int64_t handle_id, const torch::Tensor& q, const torch::Tensor& gate,
    torch::Tensor& qm, torch::Tensor& gm) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  TORCH_CHECK(h && h->dev_self && h->dev_peer, "QSA Q+gate needs a connected handle");
  TORCH_CHECK(q.dim() == 3, "QSA Q+gate requires 3D Q");
  const int64_t M = q.size(0);
  constexpr size_t stage_bytes = 2 * PF_MAX_CHUNK_BYTES;
  constexpr size_t row_bytes = 4 * 256 * sizeof(__half);
  TORCH_CHECK(M > 0 && !(M & 1) && size_t(M / 2) <= stage_bytes / row_bytes,
              "QSA Q+gate needs positive even M fitting one legacy split");
  const auto current = at::cuda::getCurrentCUDAStream();
  const auto check = [&](const torch::Tensor& x, int64_t rows, int heads) {
    TORCH_CHECK(x.is_cuda() && x.get_device() == current.device_index() &&
                x.scalar_type() == torch::kFloat16 && x.is_contiguous() &&
                x.dim() == 3 && x.size(0) == rows && x.size(1) == heads &&
                x.size(2) == 256 && (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0,
                "QSA Q+gate requires aligned contiguous fp16 [M,4,256] inputs "
                "and [M/2,8,256] outputs on the current CUDA device");
  };
  check(q, M, 4);
  check(gate, M, 4);
  check(qm, M / 2, 8);
  check(gm, M / 2, 8);
  const size_t bytes = size_t(M) * row_bytes;
  const auto overlaps = [bytes](const torch::Tensor& a, const torch::Tensor& b) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a.data_ptr());
    const uintptr_t y = reinterpret_cast<uintptr_t>(b.data_ptr());
    return (x > y ? x - y : y - x) < bytes;
  };
  TORCH_CHECK(!overlaps(qm, gm) && !overlaps(qm, q) && !overlaps(qm, gate) &&
              !overlaps(gm, q) && !overlaps(gm, gate), "QSA outputs must be disjoint");
  cudaStreamCaptureStatus capture;
  CUDA_CHECK(cudaStreamIsCapturing(current.stream(), &capture));
  TORCH_CHECK(capture == cudaStreamCaptureStatusNone, "QSA Q+gate requires eager execution");

  // Each input contributes M/2 rows. Decide before consuming any sequence.
  const size_t one = bytes / 2;
  if (one > stage_bytes / 2) {
    nv6_qsa_split_heads_out(handle_id, q, qm);
    nv6_qsa_split_heads_out(handle_id, gate, gm);
    return false;
  }
  const uint32_t seq = ++h->pf_nv_seq;
  nv6_qsa_split_q_gate_kernel<<<PF_NV_BLOCKS, 256, 0, current.stream()>>>(
      reinterpret_cast<const uint4*>(q.data_ptr()), reinterpret_cast<const uint4*>(gate.data_ptr()),
      reinterpret_cast<uint4*>(qm.data_ptr()), reinterpret_cast<uint4*>(gm.data_ptr()),
      static_cast<int>(one / sizeof(uint4)), h->half_id,
      reinterpret_cast<const uint4*>(h->dev_self + h->dL.pf_nv_stage_off),
      reinterpret_cast<uint4*>(h->dev_peer + h->dL.pf_nv_stage_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off), seq);
  CUDA_CHECK(cudaGetLastError());
  return true;
}

static void nv6_qsa_gather_heads_out(int64_t handle_id, const torch::Tensor& y_merged, torch::Tensor& y_local) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  const int half_M = static_cast<int>(y_merged.size(0));
  if (y_merged.size(1) != 8 || y_merged.size(2) != 256) {
    throw std::runtime_error("nv6_qsa_gather_heads_out requires [M/2, 8, 256] fp16");
  }
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
  const uint32_t nv_seq = ++h->pf_nv_seq;
  nv6_qsa_gather_heads_kernel<<<PF_NV_BLOCKS, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(y_merged.data_ptr()),
      reinterpret_cast<uint4*>(y_local.data_ptr()),
      half_M, h->half_id,
      h->dev_self + h->dL.pf_nv_stage_off, h->dev_peer + h->dL.pf_nv_stage_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off),
      nv_seq);
}

static void pipelined_qpi_exchange(
    Handle2x2* h, cudaStream_t main_stream,
    const void* send_dev, void* recv_dev,
    size_t wire_bytes, int pipe_chunks,
    uint32_t hseq, uint32_t slot, bool wait_ev_p1_already_done) {
  int P = (wire_bytes >= 512 * 1024) ? pipe_chunks : 1;
  if (P < 1) P = 1;
  if (P > PF_MAX_PIPE) P = PF_MAX_PIPE;

  uint8_t* my_h = h->host_dev_ptr + h->rank * h->hL.per_rank_bytes;
  uint8_t* rm_h = h->host_dev_ptr + h->remote_peer * h->hL.per_rank_bytes;
  uint8_t* my_h_cpu = static_cast<uint8_t*>(h->host_ptr) + h->rank * h->hL.per_rank_bytes;
  uint8_t* rm_h_cpu = static_cast<uint8_t*>(h->host_ptr) + h->remote_peer * h->hL.per_rank_bytes;

  uint8_t* my_host_slot = my_h_cpu + h->hL.pf_buf_off + slot * PF_MAX_CHUNK_BYTES;
  uint8_t* rm_host_slot = rm_h_cpu + h->hL.pf_buf_off + slot * PF_MAX_CHUNK_BYTES;
  uint32_t* my_flags = reinterpret_cast<uint32_t*>(my_h + h->hL.pf_flag_off) + (slot * PF_MAX_PIPE) * FLAG_STRIDE;
  const uint32_t* rm_flags = reinterpret_cast<const uint32_t*>(rm_h + h->hL.pf_flag_off) + (slot * PF_MAX_PIPE) * FLAG_STRIDE;
  uint32_t* my_ack = reinterpret_cast<uint32_t*>(my_h + h->hL.pf_ack_off) + slot * FLAG_STRIDE;
  const uint32_t* rm_ack = reinterpret_cast<const uint32_t*>(rm_h + h->hL.pf_ack_off) + slot * FLAG_STRIDE;

  size_t offs[PF_MAX_PIPE], lens[PF_MAX_PIPE];
  size_t base_slice = align256((wire_bytes + P - 1) / P);
  int actual_P = 0;
  for (size_t pos = 0; actual_P < P && pos < wire_bytes; ) {
    size_t len = std::min(base_slice, wire_bytes - pos);
    offs[actual_P] = pos; lens[actual_P] = len; pos += len; ++actual_P;
  }

  if (!wait_ev_p1_already_done) CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream, h->ev_p1, 0));
  if (hseq > PF_SLOTS) stream_wait_ge(h, h->dma_stream, rm_ack, hseq - PF_SLOTS);
  for (int p = 0; p < actual_P; ++p) {
    CUDA_CHECK(cudaMemcpyAsync(
        my_host_slot + offs[p], static_cast<const uint8_t*>(send_dev) + offs[p],
        lens[p], cudaMemcpyDeviceToHost, h->dma_stream));
    stream_signal(h, h->dma_stream, my_flags + p * FLAG_STRIDE, hseq);
  }
  CUDA_CHECK(cudaEventRecord(h->ev_d2h[slot], h->dma_stream));
  h->ev_d2h_recorded[slot] = true;

  for (int p = 0; p < actual_P; ++p) {
    stream_wait_ge(h, main_stream, rm_flags + p * FLAG_STRIDE, hseq);
    CUDA_CHECK(cudaMemcpyAsync(
        static_cast<uint8_t*>(recv_dev) + offs[p], rm_host_slot + offs[p],
        lens[p], cudaMemcpyHostToDevice, main_stream));
  }
  stream_signal(h, main_stream, my_ack, hseq);
}

#include "wave.cuh"
#include "hc_tiles.cpp"
#include "tile_link.cuh"
#include "mirror.cuh"
#include "hc_bridge.cuh"

template <bool SUM2>
static void launch_rs_dim0(Handle2x2* h, const torch::Tensor& inp_a, const torch::Tensor* inp_b, torch::Tensor& out, bool use_int8, int pipe_override = 0) {
  const size_t nbytes = inp_a.numel() * inp_a.element_size();
  if (nbytes == 0) return;
  if ((nbytes % 64) != 0) throw std::runtime_error("RS nbytes must be multiple of 64");
  const size_t chunk_bytes = nbytes / 4;
  if (chunk_bytes > PF_MAX_CHUNK_BYTES) throw std::runtime_error("RS chunk_bytes exceeds PF_MAX_CHUNK_BYTES");
  if (!use_int8 && h->wave_parts && chunk_bytes >= (2u<<20) && chunk_bytes % (16*h->wave_parts) == 0) {
    wave_rs<SUM2>(h, at::cuda::getCurrentCUDAStream().stream(),
        static_cast<const uint4*>(inp_a.data_ptr()),
        SUM2 ? static_cast<const uint4*>(inp_b->data_ptr()) : nullptr,
        static_cast<uint4*>(out.data_ptr()), chunk_bytes/16);
    return;
  }

  const uint32_t chunk_vecs = static_cast<uint32_t>(chunk_bytes / 16);
  const size_t chunk_elems = chunk_bytes / 2;
  if (use_int8 && (chunk_elems % 128) != 0) use_int8 = false;
  const uint32_t num_groups = static_cast<uint32_t>(chunk_elems / 128);
  const size_t wire_bytes = use_int8 ? int8_g128_wire_bytes(chunk_bytes) : chunk_bytes;
  int P = (pipe_override > 0) ? pipe_override : h->default_pipe_chunks;

  cudaStream_t main_stream = at::cuda::getCurrentCUDAStream().stream();
  const uint32_t hseq = ++h->pf_host_seq;
  const uint32_t slot = hseq & (PF_SLOTS - 1);
  const uint32_t nv_seq = ++h->pf_nv_seq;

  if (h->ev_d2h_recorded[slot]) CUDA_CHECK(cudaStreamWaitEvent(main_stream, h->ev_d2h[slot], 0));

  uint4* tmp_send = reinterpret_cast<uint4*>(use_int8 ? h->pf_recv_dev : h->pf_send_dev[slot]);
  pf_rs_nv6_kernel<SUM2><<<PF_NV_BLOCKS, 256, 0, main_stream>>>(
      reinterpret_cast<const uint4*>(inp_a.data_ptr()),
      SUM2 ? reinterpret_cast<const uint4*>(inp_b->data_ptr()) : nullptr,
      reinterpret_cast<uint4*>(out.data_ptr()), tmp_send, chunk_vecs, h->rank,
      h->dev_self + h->dL.pf_nv_stage_off, h->dev_peer + h->dL.pf_nv_stage_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off),
      nv_seq);

  if (use_int8) {
    size_t q_bytes = (chunk_elems + 15) & ~size_t(15);
    quantize_fp16_to_int8_g128_kernel<<<(num_groups + 7) / 8, 256, 0, main_stream>>>(
        reinterpret_cast<const __half*>(h->pf_recv_dev),
        reinterpret_cast<int8_t*>(h->pf_send_dev[slot]),
        reinterpret_cast<__half*>(h->pf_send_dev[slot] + q_bytes), num_groups);
  }
  CUDA_CHECK(cudaEventRecord(h->ev_p1, main_stream));

  pipelined_qpi_exchange(h, main_stream, h->pf_send_dev[slot], h->pf_recv_dev, wire_bytes, P, hseq, slot, false);

  if (use_int8) {
    size_t q_bytes = (chunk_elems + 15) & ~size_t(15);
    dequant_int8_g128_to_fp16_kernel<true><<<(num_groups + 7) / 8, 256, 0, main_stream>>>(
        reinterpret_cast<const int8_t*>(h->pf_recv_dev),
        reinterpret_cast<const __half*>(h->pf_recv_dev + q_bytes),
        reinterpret_cast<__half*>(out.data_ptr()), num_groups);
  } else {
    int blocks = std::min<int>(128, (chunk_vecs + 255) / 256);
    add_fp16_inplace_kernel<<<blocks, 256, 0, main_stream>>>(
        reinterpret_cast<uint4*>(out.data_ptr()),
        reinterpret_cast<const uint4*>(h->pf_recv_dev), chunk_vecs);
  }
}

static void launch_ag_slice(
    Handle2x2* h, cudaStream_t main_stream,
    const uint8_t* inp_ptr, uint8_t* out_r0, uint8_t* out_r1, uint8_t* out_r2, uint8_t* out_r3,
    size_t chunk_bytes, bool use_int8, int P) {
  if (!use_int8 && h->wave_parts && chunk_bytes >= (2u<<20) && chunk_bytes % (16*h->wave_parts) == 0) {
    uint8_t* outputs[] = {out_r0, out_r1, out_r2, out_r3};
    wave_ag(h, main_stream, inp_ptr, outputs, chunk_bytes/16);
    return;
  }
  const uint32_t chunk_vecs = static_cast<uint32_t>(chunk_bytes / 16);
  const size_t chunk_elems = chunk_bytes / 2;
  if (use_int8 && (chunk_elems % 128) != 0) use_int8 = false;
  const uint32_t num_groups = static_cast<uint32_t>(chunk_elems / 128);
  const size_t wire_bytes = use_int8 ? int8_g128_wire_bytes(chunk_bytes) : chunk_bytes;

  const uint32_t hseq = ++h->pf_host_seq;
  const uint32_t slot = hseq & (PF_SLOTS - 1);

  CUDA_CHECK(cudaEventRecord(h->ev_p1, main_stream));
  CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream, h->ev_p1, 0));

  const void* d2h_src = inp_ptr;
  if (use_int8) {
    size_t q_bytes = (chunk_elems + 15) & ~size_t(15);
    quantize_fp16_to_int8_g128_kernel<<<(num_groups + 7) / 8, 256, 0, h->dma_stream>>>(
        reinterpret_cast<const __half*>(inp_ptr),
        reinterpret_cast<int8_t*>(h->pf_send_dev[slot]),
        reinterpret_cast<__half*>(h->pf_send_dev[slot] + q_bytes), num_groups);
    d2h_src = h->pf_send_dev[slot];
  }

  int actual_P = (wire_bytes >= 512 * 1024) ? P : 1;
  if (actual_P < 1) actual_P = 1;
  if (actual_P > PF_MAX_PIPE) actual_P = PF_MAX_PIPE;
  size_t offs[PF_MAX_PIPE], lens[PF_MAX_PIPE];
  size_t base_slice = align256((wire_bytes + actual_P - 1) / actual_P);
  int cnt_P = 0;
  for (size_t pos = 0; cnt_P < actual_P && pos < wire_bytes; ) {
    size_t len = std::min(base_slice, wire_bytes - pos);
    offs[cnt_P] = pos; lens[cnt_P] = len; pos += len; ++cnt_P;
  }

  uint8_t* my_h = h->host_dev_ptr + h->rank * h->hL.per_rank_bytes;
  uint8_t* rm_h = h->host_dev_ptr + h->remote_peer * h->hL.per_rank_bytes;
  uint8_t* my_h_cpu = static_cast<uint8_t*>(h->host_ptr) + h->rank * h->hL.per_rank_bytes;
  uint8_t* rm_h_cpu = static_cast<uint8_t*>(h->host_ptr) + h->remote_peer * h->hL.per_rank_bytes;
  uint8_t* my_host_slot = my_h_cpu + h->hL.pf_buf_off + slot * PF_MAX_CHUNK_BYTES;
  uint8_t* rm_host_slot = rm_h_cpu + h->hL.pf_buf_off + slot * PF_MAX_CHUNK_BYTES;
  uint32_t* my_flags = reinterpret_cast<uint32_t*>(my_h + h->hL.pf_flag_off) + (slot * PF_MAX_PIPE) * FLAG_STRIDE;
  const uint32_t* rm_flags = reinterpret_cast<const uint32_t*>(rm_h + h->hL.pf_flag_off) + (slot * PF_MAX_PIPE) * FLAG_STRIDE;
  uint32_t* my_ack = reinterpret_cast<uint32_t*>(my_h + h->hL.pf_ack_off) + slot * FLAG_STRIDE;
  const uint32_t* rm_ack = reinterpret_cast<const uint32_t*>(rm_h + h->hL.pf_ack_off) + slot * FLAG_STRIDE;

  if (hseq > PF_SLOTS) stream_wait_ge(h, h->dma_stream, rm_ack, hseq - PF_SLOTS);
  for (int p = 0; p < cnt_P; ++p) {
    CUDA_CHECK(cudaMemcpyAsync(my_host_slot + offs[p], static_cast<const uint8_t*>(d2h_src) + offs[p], lens[p], cudaMemcpyDeviceToHost, h->dma_stream));
    stream_signal(h, h->dma_stream, my_flags + p * FLAG_STRIDE, hseq);
  }
  CUDA_CHECK(cudaEventRecord(h->ev_d2h[slot], h->dma_stream));
  h->ev_d2h_recorded[slot] = true;

  uint8_t* outs[4] = {out_r0, out_r1, out_r2, out_r3};
  auto submit_receive = [&](cudaStream_t receive_stream) {
    uint8_t* h2d_dst = use_int8 ? h->pf_recv_dev : outs[h->remote_peer];
    for (int p = 0; p < cnt_P; ++p) {
      stream_wait_ge(h, receive_stream, rm_flags + p * FLAG_STRIDE, hseq);
      CUDA_CHECK(cudaMemcpyAsync(h2d_dst + offs[p], rm_host_slot + offs[p], lens[p], cudaMemcpyHostToDevice, receive_stream));
    }
    stream_signal(h, receive_stream, my_ack, hseq);
  };
  const bool parallel_receive = h->prefill_parallel_h2d;
  if (parallel_receive) {
    CUDA_CHECK(cudaStreamWaitEvent(h->h2d_stream, h->ev_p1, 0));
    submit_receive(h->h2d_stream);
    CUDA_CHECK(cudaEventRecord(h->ev_h2d, h->h2d_stream));
  }

  const uint32_t nv_seq1 = ++h->pf_nv_seq;
  pf_ag_nv6_exchange_kernel<true><<<PF_NV_BLOCKS, 256, 0, main_stream>>>(
      reinterpret_cast<const uint4*>(inp_ptr),
      reinterpret_cast<uint4*>(outs[h->rank]),
      reinterpret_cast<uint4*>(outs[h->nv_partner]),
      chunk_vecs,
      h->dev_self + h->dL.pf_nv_stage_off, h->dev_peer + h->dL.pf_nv_stage_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off),
      nv_seq1);

  if (parallel_receive) CUDA_CHECK(cudaStreamWaitEvent(main_stream, h->ev_h2d, 0));
  else submit_receive(main_stream);

  if (use_int8) {
    size_t q_bytes = (chunk_elems + 15) & ~size_t(15);
    dequant_int8_g128_to_fp16_kernel<false><<<(num_groups + 7) / 8, 256, 0, main_stream>>>(
        reinterpret_cast<const int8_t*>(h->pf_recv_dev),
        reinterpret_cast<const __half*>(h->pf_recv_dev + q_bytes),
        reinterpret_cast<__half*>(outs[h->remote_peer]), num_groups);
  }

  const uint32_t nv_seq2 = ++h->pf_nv_seq;
  pf_ag_nv6_exchange_kernel<false><<<PF_NV_BLOCKS, 256, 0, main_stream>>>(
      reinterpret_cast<const uint4*>(outs[h->remote_peer]), nullptr,
      reinterpret_cast<uint4*>(outs[h->rank ^ 3]), chunk_vecs,
      h->dev_self + h->dL.pf_nv_stage_off, h->dev_peer + h->dL.pf_nv_stage_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off),
      nv_seq2);

  CUDA_CHECK(cudaStreamWaitEvent(main_stream, h->ev_d2h[slot], 0));
}

static void launch_ag_dim0(Handle2x2* h, const torch::Tensor& inp, torch::Tensor& out, bool use_int8, int pipe_override = 0) {
  const size_t chunk_bytes = inp.numel() * inp.element_size();
  if (chunk_bytes == 0) return;
  if ((chunk_bytes % 16) != 0) throw std::runtime_error("AG chunk_bytes must be multiple of 16");
  if (use_int8 && inp.dtype() != torch::kFloat16) use_int8 = false;
  int P = (pipe_override > 0) ? pipe_override : h->default_pipe_chunks;
  cudaStream_t main_stream = at::cuda::getCurrentCUDAStream().stream();

  const uint8_t* inp_base = static_cast<const uint8_t*>(inp.data_ptr());
  uint8_t* out_base = static_cast<uint8_t*>(out.data_ptr());
  for (size_t off = 0; off < chunk_bytes; off += PF_MAX_CHUNK_BYTES) {
    size_t len = std::min(PF_MAX_CHUNK_BYTES, chunk_bytes - off);
    launch_ag_slice(
        h, main_stream, inp_base + off,
        out_base + 0 * chunk_bytes + off, out_base + 1 * chunk_bytes + off,
        out_base + 2 * chunk_bytes + off, out_base + 3 * chunk_bytes + off,
        len, use_int8, P);
  }
}

static void launch_ar_dma(Handle2x2* h, const torch::Tensor& inp, torch::Tensor& out, bool use_int8, int pipe_override = 0) {
  const size_t nbytes = inp.numel() * inp.element_size();
  if (nbytes == 0) return;
  if ((nbytes % 32) != 0) throw std::runtime_error("AR DMA nbytes must be multiple of 32");
  const uint32_t total_vecs = static_cast<uint32_t>(nbytes / 16);
  const uint32_t half0_vecs = total_vecs / 2;
  const uint32_t half1_vecs = total_vecs - half0_vecs;
  const uint32_t my_start = (h->half_id == 0) ? 0 : half0_vecs;
  const uint32_t my_len = (h->half_id == 0) ? half0_vecs : half1_vecs;
  const uint32_t pt_start = (h->half_id == 0) ? half0_vecs : 0;
  const uint32_t pt_len = (h->half_id == 0) ? half1_vecs : half0_vecs;
  const size_t my_bytes = size_t(my_len) * 16;
  if (my_bytes > PF_MAX_CHUNK_BYTES) { launch_ar<false>(h, inp, nullptr, out, 0); return; }

  const size_t my_elems = my_bytes / 2;
  if (use_int8 && (my_elems % 128) != 0) use_int8 = false;
  const uint32_t num_groups = static_cast<uint32_t>(my_elems / 128);
  const size_t wire_bytes = use_int8 ? int8_g128_wire_bytes(my_bytes) : my_bytes;
  int P = (pipe_override > 0) ? pipe_override : h->default_pipe_chunks;

  cudaStream_t main_stream = at::cuda::getCurrentCUDAStream().stream();
  const uint32_t hseq = ++h->pf_host_seq;
  const uint32_t slot = hseq & (PF_SLOTS - 1);
  const uint32_t nv_seq1 = ++h->pf_nv_seq;

  if (h->ev_d2h_recorded[slot]) CUDA_CHECK(cudaStreamWaitEvent(main_stream, h->ev_d2h[slot], 0));

  uint4* out_base = reinterpret_cast<uint4*>(out.data_ptr());
  uint4* out_my = out_base + my_start;
  uint4* tmp_send = reinterpret_cast<uint4*>(use_int8 ? h->pf_recv_dev : h->pf_send_dev[slot]);

  pf_ar_nv6_half_reduce_kernel<<<PF_NV_BLOCKS, 256, 0, main_stream>>>(
      reinterpret_cast<const uint4*>(inp.data_ptr()), out_my, tmp_send,
      my_start, my_len, pt_start, pt_len,
      h->dev_self + h->dL.pf_nv_stage_off, h->dev_peer + h->dL.pf_nv_stage_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off),
      nv_seq1);

  if (use_int8) {
    size_t q_bytes = (my_elems + 15) & ~size_t(15);
    quantize_fp16_to_int8_g128_kernel<<<(num_groups + 7) / 8, 256, 0, main_stream>>>(
        reinterpret_cast<const __half*>(h->pf_recv_dev),
        reinterpret_cast<int8_t*>(h->pf_send_dev[slot]),
        reinterpret_cast<__half*>(h->pf_send_dev[slot] + q_bytes), num_groups);
  }
  CUDA_CHECK(cudaEventRecord(h->ev_p1, main_stream));

  pipelined_qpi_exchange(h, main_stream, h->pf_send_dev[slot], h->pf_recv_dev, wire_bytes, P, hseq, slot, false);

  if (use_int8) {
    size_t q_bytes = (my_elems + 15) & ~size_t(15);
    dequant_int8_g128_to_fp16_kernel<true><<<(num_groups + 7) / 8, 256, 0, main_stream>>>(
        reinterpret_cast<const int8_t*>(h->pf_recv_dev),
        reinterpret_cast<const __half*>(h->pf_recv_dev + q_bytes),
        reinterpret_cast<__half*>(out_my), num_groups);
  } else {
    int blocks = std::min<int>(128, (my_len + 255) / 256);
    add_fp16_inplace_kernel<<<blocks, 256, 0, main_stream>>>(
        out_my, reinterpret_cast<const uint4*>(h->pf_recv_dev), my_len);
  }

  const uint32_t nv_seq2 = ++h->pf_nv_seq;
  pf_ag_nv6_exchange_kernel<false><<<PF_NV_BLOCKS, 256, 0, main_stream>>>(
      out_my, nullptr, out_base + pt_start, my_len,
      h->dev_self + h->dL.pf_nv_stage_off, h->dev_peer + h->dL.pf_nv_stage_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off),
      nv_seq2);
}

static void all_reduce_out(int64_t handle_id, const torch::Tensor& inp, torch::Tensor& out) { launch_ar<false>(reinterpret_cast<Handle2x2*>(handle_id), inp, nullptr, out, 0); }
static void all_reduce_out_blocks(int64_t handle_id, const torch::Tensor& inp, torch::Tensor& out, int fb) { launch_ar<false>(reinterpret_cast<Handle2x2*>(handle_id), inp, nullptr, out, fb); }
static void all_reduce_sum2_out(int64_t handle_id, const torch::Tensor& a, const torch::Tensor& b, torch::Tensor& out) { launch_ar<true>(reinterpret_cast<Handle2x2*>(handle_id), a, &b, out, 0); }
static void all_reduce_dma_out(int64_t handle_id, const torch::Tensor& inp, torch::Tensor& out, bool use_int8) { launch_ar_dma(reinterpret_cast<Handle2x2*>(handle_id), inp, out, use_int8, 0); }
static void reduce_scatter_dim0_out(int64_t handle_id, const torch::Tensor& inp, torch::Tensor& out, bool use_int8) { launch_rs_dim0<false>(reinterpret_cast<Handle2x2*>(handle_id), inp, nullptr, out, use_int8, 0); }
static void reduce_scatter_dim0_out_pipe(int64_t handle_id, const torch::Tensor& inp, torch::Tensor& out, bool use_int8, int p) { launch_rs_dim0<false>(reinterpret_cast<Handle2x2*>(handle_id), inp, nullptr, out, use_int8, p); }
static void reduce_scatter_sum2_dim0_out(int64_t handle_id, const torch::Tensor& a, const torch::Tensor& b, torch::Tensor& out, bool use_int8) { launch_rs_dim0<true>(reinterpret_cast<Handle2x2*>(handle_id), a, &b, out, use_int8, 0); }
static void all_gather_dim0_out(int64_t handle_id, const torch::Tensor& inp, torch::Tensor& out, bool use_int8) { launch_ag_dim0(reinterpret_cast<Handle2x2*>(handle_id), inp, out, use_int8, 0); }
static void all_gather_dim0_out_pipe(int64_t handle_id, const torch::Tensor& inp, torch::Tensor& out, bool use_int8, int p) { launch_ag_dim0(reinterpret_cast<Handle2x2*>(handle_id), inp, out, use_int8, p); }

static void destroy_handle(int64_t handle_id) {
  auto* h = reinterpret_cast<Handle2x2*>(handle_id);
  if (!h) return;
  if (h->ev_p1) cudaEventDestroy(h->ev_p1);
  for (int s = 0; s < PF_SLOTS; ++s) {
    if (h->ev_d2h[s]) cudaEventDestroy(h->ev_d2h[s]);
    if (h->pf_send_dev[s]) cudaFree(h->pf_send_dev[s]);
  }
  if (h->pf_recv_dev) cudaFree(h->pf_recv_dev);
  if (h->ev_h2d) cudaEventDestroy(h->ev_h2d);
  if (h->h2d_stream) cudaStreamDestroy(h->h2d_stream);
  if (h->dma_stream) cudaStreamDestroy(h->dma_stream);
  if (h->host_registered) cudaHostUnregister(h->host_ptr);
  if (h->host_ptr && h->host_ptr != MAP_FAILED) munmap(h->host_ptr, h->total_shm_bytes);
  if (h->shm_fd >= 0) close(h->shm_fd);
  if (h->dev_peer) cudaIpcCloseMemHandle(h->dev_peer);
  if (h->dev_self) cudaFree(h->dev_self);
  if (h->d_seq_push) cudaFree(h->d_seq_push);
  if (h->d_seq_s1) cudaFree(h->d_seq_s1);
  if (h->d_seq_s2) cudaFree(h->d_seq_s2);
  if (h->d_seq_s4) cudaFree(h->d_seq_s4);
  if (h->d_seq_s8) cudaFree(h->d_seq_s8);
  if (h->d_seq_lg) cudaFree(h->d_seq_lg);
  if (h->d_seq_sag) cudaFree(h->d_seq_sag);
  if (h->d_seq_hc_down) cudaFree(h->d_seq_hc_down);
  if (h->d_seq_hc_up) cudaFree(h->d_seq_hc_up);
  delete h;
}

#include "wire.cuh"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("neon_selector_out", &neon::selector_out);
  m.def("neon_gather_out", &neon::gather_out);
  m.def("neon_sizes", [](){ return py::make_tuple(sizeof(neon::Device),sizeof(neon::Host)); });
  m.def("set_tag_path",[](int64_t id,int path){reinterpret_cast<Handle2x2*>(id)->tag_path=path;});
  m.def("tag_sizes",[](){return py::make_tuple(sizeof(tagwire::Dev),sizeof(tagwire::Host));});
  m.def("set_link", [](int64_t id,int mode,int parts) {
    auto* h=reinterpret_cast<Handle2x2*>(id);
    h->link_mode=mode; h->link_parts=parts;
  });
  m.def("hc_begin", &hc_bridge::begin);
  m.def("mirror_tail",&mirror::tail);
  m.def("mirror_prefix",&mirror::prefix);
  m.def("mirror_gather",&mirror::gather);
  m.def("mirror_reduce",&mirror::reduce);
  m.def("hc_midpoint", &hc_bridge::midpoint);
  m.def("hc_finish", &hc_bridge::finish);
  m.def("hc_mm", &hc_bridge::project);
  m.def("create_handle", &create_handle);
  m.def("create_handle_ex", &create_handle_ex, py::arg("rank"), py::arg("max_bytes"),
        py::arg("shm_path"), py::arg("remote_numa_write"), py::arg("defer_pinning") = false,
        py::arg("peer_prefill_staging") = false);
  m.def("register_host", &register_host);
  m.def("set_tuning", &set_tuning);
  m.def("set_small_push_blocks", &set_small_push_blocks);
  m.def("set_pipeline", [](int64_t id, uint32_t owner_bytes, int parts) {
    auto* h = reinterpret_cast<Handle2x2*>(id);
    h->owner_bytes = owner_bytes;
    h->wave_parts = parts;
    set_prefill_parallel_h2d(id, parts != 0);
  });
  m.def("set_small_push_register", [](int64_t handle, bool enable) {
    reinterpret_cast<Handle2x2*>(handle)->small_push_register = enable;
  });
  m.def("set_hw_mem_ops", &set_hw_mem_ops);
  m.def("set_prefill_parallel_h2d", &set_prefill_parallel_h2d);
  m.def("get_ipc_handle", &get_ipc_handle);
  m.def("connect_peer", &connect_peer);
  m.def("all_reduce_out", &all_reduce_out);
  m.def("all_reduce_out_blocks", &all_reduce_out_blocks);
  m.def("all_reduce_sum2_out", &all_reduce_sum2_out);
  m.def("all_reduce_dma_out", &all_reduce_dma_out);
  m.def("small_all_gather_out", &small_all_gather_out);
  m.def("local_hc_project_out", &local_hc_project_out);
  m.def("nv6_hc_project_out", &nv6_hc_project_out);
  m.def("nv6_qsa_split_heads_out", &nv6_qsa_split_heads_out);
  m.def("nv6_qsa_split_q_gate_out", &nv6_qsa_split_q_gate_out);
  m.def("nv6_qsa_gather_heads_out", &nv6_qsa_gather_heads_out);
  m.def("reduce_scatter_dim0_out", &reduce_scatter_dim0_out);
  m.def("reduce_scatter_dim0_out_pipe", &reduce_scatter_dim0_out_pipe);
  m.def("reduce_scatter_sum2_dim0_out", &reduce_scatter_sum2_dim0_out);
  m.def("all_gather_dim0_out", &all_gather_dim0_out);
  m.def("all_gather_dim0_out_pipe", &all_gather_dim0_out_pipe);
  m.def("destroy_handle", &destroy_handle);
}
