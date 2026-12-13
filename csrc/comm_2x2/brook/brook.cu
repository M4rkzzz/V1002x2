#include <cuda.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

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



#define CUDA_CHECK(op) do {int rc=int(op);if(rc)throw rc;} while(0)
#define CU_CHECK(op) do {int rc=int(op);if(rc)throw 10000+rc;} while(0)
// Hardware stream mem ops vs kernel fallback
static inline void stream_wait_ge(Handle2x2* h, cudaStream_t stream, const uint32_t* flag_dev_ptr, uint32_t target) {
    CU_CHECK(cuStreamWaitValue32(
        reinterpret_cast<CUstream>(stream),
        reinterpret_cast<CUdeviceptr>(flag_dev_ptr),
        target,
        CU_STREAM_WAIT_VALUE_GEQ));
}

static inline void stream_signal(Handle2x2* h, cudaStream_t stream, uint32_t* flag_dev_ptr, uint32_t val) {
    CU_CHECK(cuStreamWriteValue32(
        reinterpret_cast<CUstream>(stream),
        reinterpret_cast<CUdeviceptr>(flag_dev_ptr),
        val,
        CU_STREAM_WRITE_VALUE_DEFAULT));
}

// FP16 row-owner wavefront. Each transfer is issued by one of two independent
// copy engines. For RS, the next NVLink tile can be reduced while the previous
// tile crosses sockets. For AG, each incoming tile can be forwarded to the
// NVLink partner without waiting for the tail of the whole transfer.
// A single-shot gather and a tiled gather map the same scratch words to
// different CTAs. Drain the entire old partition before changing that map.
__global__ void wave_drain(const uint32_t* ack, uint32_t nv_seq) {
  wait_ge(ack + threadIdx.x*FLAG_STRIDE, nv_seq);
}
static void drain_nv(Handle2x2* h, cudaStream_t stream) {
  wave_drain<<<1, PF_NV_BLOCKS, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off), h->pf_nv_seq);
}
struct Wave {
  Handle2x2* h;
  cudaStream_t compute;
  uint32_t seq, slot;
  size_t step;
  uint8_t *local_buf, *remote_buf;
  uint32_t *send, *recv, *consumed, *reusable;
  Wave(Handle2x2* state, cudaStream_t stream, size_t step_bytes, bool resume=false)
      : h(state), compute(stream), seq(resume ? h->pf_host_seq : ++h->pf_host_seq), slot(seq & (PF_SLOTS-1)), step(step_bytes) {
    auto buf = [&](int r) {
      return static_cast<uint8_t*>(h->host_ptr) + r*h->hL.per_rank_bytes
             + h->hL.pf_buf_off + slot*PF_MAX_CHUNK_BYTES;
    };
    auto flag = [&](int r, size_t off) {
      return reinterpret_cast<uint32_t*>(h->host_dev_ptr + r*h->hL.per_rank_bytes + off);
    };
    local_buf = buf(h->rank);
    remote_buf = buf(h->remote_peer);
    const int f = slot*PF_MAX_PIPE*FLAG_STRIDE;
    send = flag(h->rank, h->hL.pf_flag_off) + f;
    recv = flag(h->remote_peer, h->hL.pf_flag_off) + f;
    consumed = flag(h->rank, h->hL.pf_ack_off) + slot*FLAG_STRIDE;
    reusable = flag(h->remote_peer, h->hL.pf_ack_off) + slot*FLAG_STRIDE;
    if (resume) return;  // The prefix already acquired this slot and emitted the initial producer fence.
    drain_nv(h, compute);
    if (h->ev_d2h_recorded[slot]) CUDA_CHECK(cudaStreamWaitEvent(compute, h->ev_d2h[slot], 0));
    CUDA_CHECK(cudaEventRecord(h->ev_p1, compute));
    CUDA_CHECK(cudaStreamWaitEvent(h->h2d_stream, h->ev_p1, 0));
    CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream, h->ev_p1, 0));
    if (seq > PF_SLOTS) stream_wait_ge(h, h->dma_stream, reusable, seq - PF_SLOTS);
  }
  void submit(int p, const uint8_t* src, uint8_t* dst) {
    push(p,src);
    pull(p,dst);
  }
  void push(int p, const uint8_t* src) {
    const size_t pos = p*step;
    CUDA_CHECK(cudaMemcpyAsync(local_buf+pos, src+pos, step, cudaMemcpyDeviceToHost, h->dma_stream));
    stream_signal(h, h->dma_stream, send + p*FLAG_STRIDE, seq);
  }
  void pull(int p, uint8_t* dst) {
    const size_t pos = p*step;
    stream_wait_ge(h, h->h2d_stream, recv + p*FLAG_STRIDE, seq);
    CUDA_CHECK(cudaMemcpyAsync(dst+pos, remote_buf+pos, step, cudaMemcpyHostToDevice, h->h2d_stream));
  }
  void post() {
    drain_nv(h, compute);
    stream_signal(h, h->h2d_stream, consumed, seq);
    CUDA_CHECK(cudaEventRecord(h->ev_d2h[slot], h->dma_stream));
    h->ev_d2h_recorded[slot] = true;
    CUDA_CHECK(cudaEventRecord(h->ev_h2d, h->h2d_stream));
  }
  void join() {
    post();
    CUDA_CHECK(cudaStreamWaitEvent(compute, h->ev_h2d, 0));
    CUDA_CHECK(cudaStreamWaitEvent(compute, h->ev_d2h[slot], 0));
  }
};

// Exact 8192-row bridge. Give each tile disjoint scratch on the *receiving*
// GPU; push each value once over NV6. The existing producer/consumer ACKs
// still fence transitions to ordinary AG/RS and QSA on the same handle.
namespace tile_link {
constexpr int Vecs = 2048*2048/8;
struct Mail {
  uint4* local;
  uint4* peer;
  uint32_t* ready;
  uint32_t* signal;
  uint32_t* consumed;
  const uint32_t* peer_consumed;
  uint32_t seq;

  __device__ void acquire() const {
    if (threadIdx.x == 0 && seq>1) wait_ge(peer_consumed + blockIdx.x*FLAG_STRIDE,seq-1);
    __syncthreads();
  }
  __device__ void exchange() const {
    __syncthreads();
    if (threadIdx.x==0) {
      st_rel_sys(signal+blockIdx.x*FLAG_STRIDE,seq);
      wait_ge(ready+blockIdx.x*FLAG_STRIDE,seq);
    }
    __syncthreads();
  }
  __device__ void ack() const {
    __syncthreads();
    if (threadIdx.x==0) st_rel_sys(consumed+blockIdx.x*FLAG_STRIDE,seq);
  }
};
static Mail mail(Handle2x2* h) {
  auto* a=h->dev_self;
  auto* b=h->dev_peer;
  return {reinterpret_cast<uint4*>(a+h->dL.pf_nv_stage_off),reinterpret_cast<uint4*>(b+h->dL.pf_nv_stage_off),
          reinterpret_cast<uint32_t*>(a+h->dL.pf_nv_flag_off),reinterpret_cast<uint32_t*>(b+h->dL.pf_nv_flag_off),
          reinterpret_cast<uint32_t*>(a+h->dL.pf_nv_ack_off),reinterpret_cast<uint32_t*>(b+h->dL.pf_nv_ack_off),
          ++h->pf_nv_seq};
}

template<bool Self>
__global__ void exchange(const uint4* in,uint4* self,uint4* other,Mail buf,int start,int len) {
  const int lo=start+len*blockIdx.x/PF_NV_BLOCKS, hi=lo+len/PF_NV_BLOCKS;
  // The first 8 MiB serves the local pair, the next 8 MiB the remote pair.
  const int off=Self ? 0 : Vecs;
  buf.acquire();
  for (int i=lo+threadIdx.x;i<hi;i+=blockDim.x) {
    uint4 v=in[i];
    small_push_store(buf.peer+off+i,v);
    if constexpr (Self) self[i]=v;
  }
  buf.exchange();
  for (int i=lo+threadIdx.x;i<hi;i+=blockDim.x) other[i]=small_push_load(buf.local+off+i);
  buf.ack();
}

}
// The existing mirror_prefix reserved the AG slot and queued D2H tiles 0,1.
// Move their matching H2D to the independent half of the MLP. No extra copy.
namespace brook {
using namespace tile_link;
static void early(Handle2x2* h,uint4* full,cudaStream_t s){
  Wave w(h,s,Vecs*4,true);
  auto* remote=full+(h->rank^2)*Vecs;
  w.pull(0,reinterpret_cast<uint8_t*>(remote));
  w.pull(1,reinterpret_cast<uint8_t*>(remote));
  CUDA_CHECK(cudaEventRecord(h->ev_h2d,h->h2d_stream));
}
static void finish(Handle2x2* h,const uint4* x,uint4* full,cudaStream_t s){
  Wave w(h,s,Vecs*4,true);
  CUDA_CHECK(cudaEventRecord(h->ev_p1,s));
  CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream,h->ev_p1,0));
  int r=h->rank;
  auto* remote=full+(r^2)*Vecs;
  auto* other=full+(r^3)*Vecs;
  exchange<true><<<PF_NV_BLOCKS,256,0,s>>>(x,full+r*Vecs,full+(r^1)*Vecs,mail(h),0,Vecs);
  // The old mapping has drained. Prefix and suffix touch disjoint ranges in
  // the second NV6 plane. Snapshot this event before re-recording it below.
  CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_h2d,0));
  exchange<false><<<PF_NV_BLOCKS,256,0,s>>>(remote,nullptr,other,mail(h),0,Vecs/2);
  for(int i=2;i<4;i++){
    w.submit(i,reinterpret_cast<const uint8_t*>(x),reinterpret_cast<uint8_t*>(remote));
    CUDA_CHECK(cudaEventRecord(h->ev_h2d,h->h2d_stream));
    CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_h2d,0));
    exchange<false><<<PF_NV_BLOCKS,256,0,s>>>(remote,nullptr,other,mail(h),i*Vecs/4,Vecs/4);
  }
  w.join();
}
}
extern "C" int brook_stage(Handle2x2* h,const uint4* x,uint4* full,cudaStream_t stream){
  try {
    if(x)brook::finish(h,x,full,stream);
    else brook::early(h,full,stream);
    return int(cudaGetLastError());
  }catch(int rc){return rc;}
}
