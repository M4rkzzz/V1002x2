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


__device__ __forceinline__ uint4 small_push_load(const uint4* ptr) {
  uint4 value;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(ptr) : "memory");
  return value;
}

__device__ __forceinline__ void small_push_store(uint4* ptr, const uint4 value) {
  asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w)
               : "memory");
}


// Local to one GPU. The ordered stream's next invocation cannot overwrite
// any word until every CTA from this invocation has retired. The high word
// distinguishes it from the immediately preceding invocation, even on wrap.
using Packet=unsigned long long;
__device__ Packet values[4][2048];
__device__ __forceinline__ void local_send(int i,uint4 data,unsigned token){
#pragma unroll
  for(int k=0;k<4;k++){
    Packet v=(Packet(token)<<32)|reinterpret_cast<unsigned*>(&data)[k];
    asm volatile("st.relaxed.gpu.global.u64 [%0],%1;"::"l"(&values[k][i]),"l"(v):"memory");
  }
}
__device__ __forceinline__ uint4 local_recv(int i,unsigned token){
  Packet p[4];
  unsigned mismatch;
  do{
    mismatch=0;
#pragma unroll
    for(int k=0;k<4;k++){
      asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(p[k]):"l"(&values[k][i]):"memory");
      mismatch|=unsigned(p[k]>>32)^token;
    }
  }while(mismatch);
  return make_uint4(unsigned(p[0]),unsigned(p[1]),unsigned(p[2]),unsigned(p[3]));
}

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

// Dedicated mailbox: 31 data lanes + mask lane in every aligned 256 B
// transaction. No sparse 2-lane stores or broadcasts from mapped host RAM.
// The two sign vectors travel inside the same two planes as their data.
// Device-local progress per 62-vector stripe. Never read another
// device's signal and never infer packet or data visibility from it.
__device__ unsigned doors[2][16];
template<int P> __device__ __forceinline__ void ring(unsigned token,int t,int c){
  if(!t && c<16)
    asm volatile("st.relaxed.gpu.global.u32 [%0],%1;"::"l"(&doors[P-1][c]),"r"(token):"memory");
}
template<int P> __device__ __forceinline__ void start(unsigned token,int b,int half){
  if constexpr(P!=0){
    if constexpr(P==4)if(!(b&1))return;
    int index=P==4?(b>>1)&15:b&15;
    if(!threadIdx.x){
      if constexpr(P==3){
        const auto* p=&values[0][half*Width+62*index];
        Packet v=0;
        do{
          asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(v):"l"(p+(unsigned(v)&31)):"memory");
        }while(unsigned(v>>32)!=token);
      }else{
        const auto* p=&doors[P==2?1:0][index];
        unsigned v;
        do{
          asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];":"=r"(v):"l"(p):"memory");
        }while(v!=token);
      }
    }
    __syncthreads();
  }
}

template<int D,int U,int Probe,int Policy=0>
__device__ __forceinline__ void stripe(unsigned token,const uint4* a,uint4* out,Endpoints m){
  int t=threadIdx.x,lane=t&31,c=blockIdx.x,warp=2*c+(t>>5);
  int i=31*warp+lane,wire=32*warp+lane;
  bool active=lane<31 && i<Width;
  int own=m.half*Width+i,other=(1-m.half)*Width+i;
  // All 246 stamps increment exactly once per invocation, including graph
  // replays. Channel 3 starts zeroed and is private to this kernel family.
  uint4 x={},y={};
  if(active){x=a[own];y=a[other];}
  unsigned seq=token,slot=seq&1,tag=(seq+0xff00u)&65535u;
  uint4 part={};
  if(active){
    publish(m.pair->take[slot]+i,y,tag);
    if constexpr(D==1 || D==4 || U==1)ring<1>(token,t,c);
    part=add_fp16_u4(x,arrive(m.self->take[slot]+i,tag));
  }
  const U64 sign=U64(1)<<63,phase=U64(((seq+1u)>>1)&1)<<63;
  unsigned sy=__ballot_sync(0xffffffffu,part.y>>31);
  unsigned sw=__ballot_sync(0xffffffffu,part.w>>31);
  U64 lo=(U64(part.y&0x7fffffffu)<<32)|part.x;
  U64 hi=(U64(part.w&0x7fffffffu)<<32)|part.z;
  if(lane==31){lo=sy;hi=sw;}
  U64* tx=m.there->data[slot]+wire;
  const U64* rx=m.here->data[slot]+wire;
  put(tx,phase|lo);
  put(tx+1088,phase|hi);
  if constexpr(D==2 || U==2)ring<2>(token,t,c);
  U64 u,v;
  if constexpr(Policy&2){
    bool bad;
    do{
      u=get(rx);bad=(u&sign)!=phase;
      if constexpr(Policy&1)bad=__any_sync(0xffffffffu,bad);
    }while(bad);
    do{
      v=get(rx+1088);bad=(v&sign)!=phase;
      if constexpr(Policy&1)bad=__any_sync(0xffffffffu,bad);
    }while(bad);
  }else{
    bool bad;
    do{
      u=get(rx);v=get(rx+1088);
      bad=(((u^phase)|(v^phase))&sign)!=0;
      if constexpr(Policy&1)bad=__any_sync(0xffffffffu,bad);
    }while(bad);
  }
  unsigned my=__shfl_sync(0xffffffffu,unsigned(u),31);
  unsigned mw=__shfl_sync(0xffffffffu,unsigned(v),31);
  if(active){
    uint4 remote=make_uint4(unsigned(u),(unsigned(u>>32)&0x7fffffffu)|((my>>lane)<<31),
                            unsigned(v),(unsigned(v>>32)&0x7fffffffu)|((mw>>lane)<<31));
    uint4 sum=add_fp16_u4(part,remote);
    publish(m.pair->give[slot]+i,sum,tag);
    local_send(own,sum,token);
    out[own]=sum;
    if constexpr(!Probe){
    uint4 next=arrive(m.self->give[slot]+i,tag);
    local_send(other,next,token);
    out[other]=next;
    }
  }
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


__device__ __forceinline__ float injection(half h) {
  float x=__half2float(h), y;
  asm("{ .reg .f32 z; div.full.f32 z,%1,0f40800000; sub.f32 z,0f00000000,z;"
      "mul.f32 z,z,0f3FB8AA3B; ex2.approx.f32 z,z; add.f32 z,z,0f3F800000;"
      "div.full.f32 z,0f3F800000,z; add.f32 %0,z,z; }" : "=f"(y) : "f"(x));
  return y;
}


// The captured Triton PTX seeds each 8-value reduction with element 1,
// then FMA 0,2,3,4,5,6,7. Only the first half2 is high-first.
// Each CTA normalizes 2048 values. The existing implementation checked four
// vectors serially. One lead probe per warp relieves L2 while the data travel
// over the CPU sockets. Correctness still rests on all 16 in-band checks.
template<bool Scout>
__device__ __forceinline__ void receive(int i,unsigned token,uint4 (&out)[4]){
  if constexpr(Scout){
    if(!(threadIdx.x&31)){
      Packet first=0;
      do{
        asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(first):"l"(&values[0][i+64*(unsigned(first)&3)]):"memory");
      }while(unsigned(first>>32)!=token);
    }
    __syncwarp();
  }
  unsigned bad;
  do{
    Packet p[4][4];
#pragma unroll
    for(int j=0;j<4;j++){
#pragma unroll
      for(int k=0;k<4;k++)
        asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(p[j][k]):"l"(&values[k][i+j*64]):"memory");
    }
    bad=0;
#pragma unroll
    for(int j=0;j<4;j++){
#pragma unroll
      for(int k=0;k<4;k++){
        bad|=unsigned(p[j][k]>>32)^token;
        reinterpret_cast<unsigned*>(&out[j])[k]=unsigned(p[j][k]);
      }
    }
  }while(bad);
}

// NV6 partner writes into this GPU's receive buffer. Do not round-trip the
// second half through a transport warp before the RMS warps can use it.
// Each of the four HC groups consumes its own copy from the same slot.
// No later sender can reuse this slot before we send iteration s+1; that
// send is ordered after completion of ALL local consumers of iteration s.
namespace tagwire {
template<int Probe>
__device__ __forceinline__ void peer_rows(Endpoints m,int i,unsigned token,uint4 (&out)[4]){
  const U64* p=m.self->give[token&1]+i;
  const unsigned tag=(token+0xff00u)&65535u;
  int lane=threadIdx.x&31;
  if constexpr(Probe==1){
    if(!lane){
      U64 v=0;
      do{v=get(p+64*(unsigned(v)&3));}while((v>>48)!=tag);
    }
    __syncwarp();
  }
  if constexpr(Probe==2){
    if(lane<4){
      U64 v=0;
      do{v=get(p+lane*63+4*(unsigned(v)&7));}while((v>>48)!=tag);
    }
    __syncwarp();
  }
  if constexpr(Probe==3){
    // Only a pacing hint: the partner can still be behind us.
    if(!lane){
      const Packet* progress=&values[0][i+Width*m.half];
      Packet word=0;
      do{
        asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(word):"l"(progress+64*(unsigned(word)&3)):"memory");
      }while(unsigned(word>>32)!=token);
    }
    __syncwarp();
  }
  U64 words[3][4];
  unsigned mismatch;
  do{
#pragma unroll
    for(int k=0;k<3;k++){
#pragma unroll
      for(int j=0;j<4;j++)words[k][j]=get(p+k*Width+64*j);
    }
    mismatch=0;
#pragma unroll
    for(int k=0;k<3;k++){
#pragma unroll
      for(int j=0;j<4;j++)mismatch|=unsigned(words[k][j]>>48)^tag;
    }
  }while(mismatch);
#pragma unroll
  for(int j=0;j<4;j++){
    U64 u=words[0][j],v=words[1][j];
    out[j]=make_uint4(unsigned(u),(unsigned(u>>32)&65535)|(unsigned(v>>32)<<16),
                      unsigned(v),unsigned(words[2][j]));
  }
}
}

template<int Probe, bool Transpose>
__device__ __forceinline__ void combine(const Args& p,int id,uint4 (&w)[8],float gate,unsigned token,tagwire::Endpoints m) {
  int t=threadIdx.x, warp=t>>5;
  int pos=id*256+t, row=id>>2;
  __shared__ float total[8];
  float v[4][8];
  uint4 raw[4];
  bool remote=(row>>2)!=m.half;
  if(Probe && remote){
    tagwire::peer_rows<Probe>(m,(row&3)*256+t,token,raw);
    // Keep the complete reduced plane for the seven-plane bitwise contract.
    if(!(id&3)){
#pragma unroll
      for(int k=0;k<4;k++)p.tmp->reduced[row*256+t+64*k]=raw[k];
    }
  }else receive<true>(row*256+t,token,raw);
#pragma unroll
  for(int i=0;i<4;++i) {
    uint4 b=raw[i];
    uint4 packed;
    float s=0.f;
#pragma unroll
    for(int j=0;j<8;++j) {
      int k=j<2 ? (j^1) : j;
      float y=__fmaf_rn(gate,__half2float(reinterpret_cast<half*>(&b)[k]),
                        __half2float(reinterpret_cast<half*>(&w[i])[k]));
      half h=__float2half_rn(fminf(65504.f,fmaxf(-65504.f,y)));
      reinterpret_cast<half*>(&packed)[k]=h;
      v[i][k]=__half2float(h);
      s=__fmaf_rn(v[i][k],v[i][k],s);
    }
    p.hidden[pos+i*64]=packed;
#pragma unroll
    for(int j=16;j;j>>=1)s=__fadd_rn(s,__shfl_xor_sync(0xffffffff,s,j));
    if(!(t&31))total[i*2+warp]=s;
  }
  __syncthreads();
  float a=__fadd_rn(__fadd_rn(total[0],total[1]),__fadd_rn(total[4],total[5]));
  float b=__fadd_rn(__fadd_rn(total[2],total[3]),__fadd_rn(total[6],total[7]));
  float rms;
  asm("{ .reg .f32 z; div.full.f32 z,%1,0f45000000; add.f32 z,z,0f358637BD;"
      "rsqrt.approx.ftz.f32 %0,z; }" : "=f"(rms) : "f"(__fadd_rn(a,b)));
#pragma unroll
  for(int i=0;i<4;++i) {
    uint4 result;
#pragma unroll
    for(int j=0;j<8;++j) {
      float y=__fmul_rn(rms,v[i][j]);
      float weight=__half2float(reinterpret_cast<half*>(&w[4+i])[j]);
      reinterpret_cast<half*>(&result)[j]=__float2half_rn(__fmaf_rn(y,weight,y));
    }
    int vpos=Transpose ? ((pos+i*64)%1024)*8+row : pos+i*64;
    p.tmp->normalized[vpos]=result;
  }
}


__device__ __forceinline__ void step(float (&d)[8],uint4 a,uint4 b) {
  mma8(d,a.x,a.y,b.x,b.y);
  mma8(d,a.z,a.w,b.z,b.w);
}

// One aligned word per HMMA lane: 32-bit iteration and two payload halves.
// The four Volta quad pairs share A, but own distinct columns of B. Let each
// load one quarter of A, then broadcast those halves entirely in registers.
__device__ __align__(256) Packet low_cells[32][32];
__device__ __forceinline__ void pack_low(int tile,half h,unsigned token){
  int t=threadIdx.x;
  unsigned a=__half_as_ushort(h), b=__shfl_xor_sync(0xffffffffu,a,1);
  if(!(t&1)){
    int lane=((t&32)>>1)|((t&6)<<1)|((t>>3)&3);
    Packet p=(Packet(token)<<32)|(b<<16)|a;
    asm volatile("st.relaxed.gpu.global.u64 [%0],%1;"::"l"(&low_cells[tile][lane]),"l"(p):"memory");
  }
}
__device__ __forceinline__ uint4 expand_low(unsigned x,int lane){
  int r=lane&19;
  return make_uint4(__shfl_sync(0xffffffffu,x,r),__shfl_sync(0xffffffffu,x,r+4),
                    __shfl_sync(0xffffffffu,x,r+8),__shfl_sync(0xffffffffu,x,r+12));
}
template<int N>
__device__ __forceinline__ void burst(float (&d)[8],uint4 (&u)[32],unsigned token,int lane){
#pragma unroll
  for(int k=0;k<32;k+=N){
    Packet data[N];
    unsigned bad;
    do{
#pragma unroll
      for(int i=0;i<N;i++){
        asm volatile("ld.relaxed.gpu.global.u64 %0,[%1];":"=l"(data[i]):"l"(&low_cells[k+i][lane]):"memory");
      }
      bad=0;
#pragma unroll
      for(int i=0;i<N;i++)bad|=unsigned(data[i]>>32)^token;
    }while(bad);
#pragma unroll
    for(int i=0;i<N;i++)step(d,expand_low(unsigned(data[i]),lane),u[k+i]);
  }
}

template<bool Publish>
__device__ __forceinline__ void finish(Workspace* tmp,half* inj,int idx,unsigned token) {
  float v=tmp->partial[idx];
#pragma unroll
  for(int i=1;i<22;i++)v=__fadd_rn(v,tmp->partial[i*2176+idx]);
  int col=idx%272,row=idx/272;
  if(col<256){
    half h=activate(v);
    reinterpret_cast<half*>(tmp->low)[(col/8)*64+row*8+(col&7)]=h;
    if constexpr(Publish)pack_low(col>>3,h,token);
  }
  else if(col<260)inj[row*4+col-256]=__float2half_rn(v);
}

