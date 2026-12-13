#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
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
// One ordered TP4 stream per handle. The two rings are AFTER the existing six
// tagwire channels. Neither the handle ABI nor the Loom/Twin offsets change.
namespace neon {
using tagwire::U64;
constexpr int Threads = 64;
constexpr int Width = 224 * 256 / 8 / 2;  // uint4 per owner, 56 full CTAs
constexpr int Words = 8192 / 4;           // graph small AG, 32 CTAs at most
struct alignas(256) Device {
  U64 take[2][3*Width], give[2][3*Width];
  U64 local[2][Words], forwarded[2][Words];
  unsigned ar_epoch[Width/Threads], ag_epoch[Words/Threads];
};
struct alignas(256) Host {
  U64 data[2][2*Width + 2*(Width/32)];
  U64 direct[2][Words];
};
static_assert(Width == 56*Threads && Words == 32*Threads);
} // namespace neon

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

}
namespace tagwire {
static Endpoints endpoints(Handle2x2* h,int i) {
  auto* host=h->host_dev_ptr+h->hL.tw;
  Endpoints m{reinterpret_cast<Dev*>(h->dev_self+h->dL.tw)+i,
              reinterpret_cast<Dev*>(h->dev_peer+h->dL.tw)+i,
              reinterpret_cast<Host*>(host+h->rank*h->hL.per_rank_bytes)+i,
              reinterpret_cast<Host*>(host+h->remote_peer*h->hL.per_rank_bytes)+i,h->half_id};
  return m;
}
}
