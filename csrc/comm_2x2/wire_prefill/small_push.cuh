// This header is included after Handle2x2 and the system-scope flag helpers.
static constexpr int SMALL_PUSH_THREADS = 256;

struct SmallPushBuffers {
  const uint4* local_input;
  uint4* peer_input;
  const uint4* local_host;
  uint4* remote_host;
  const uint32_t* local_nv_ready;
  uint32_t* peer_nv_ready;
  const uint32_t* local_nv_ack;
  uint32_t* peer_nv_ack;
  const uint32_t* local_host_ready;
  uint32_t* remote_host_ready;
  const uint32_t* local_host_ack;
  uint32_t* remote_host_ack;
  uint32_t* sequence;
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

#include "symmetric_push.cuh"
#include "owner_push.cuh"

template <int Blocks, bool Sum2>
static void dispatch_small_push(
    Handle2x2* h, const uint4* a, const uint4* b, uint4* out, uint32_t count,
    cudaStream_t stream) {
  const auto& nv = h->dL.push;
  const auto& host = h->hL.push;
  auto* mine = h->host_dev_ptr + h->rank * h->hL.per_rank_bytes;
  auto* remote = h->host_dev_ptr + h->remote_peer * h->hL.per_rank_bytes;
  SmallPushBuffers buf{
      reinterpret_cast<uint4*>(h->dev_self + nv.in_off),
      reinterpret_cast<uint4*>(h->dev_peer + nv.in_off),
      reinterpret_cast<uint4*>(mine + host.buf_off),
      reinterpret_cast<uint4*>(remote + host.buf_off),
      reinterpret_cast<uint32_t*>(h->dev_self + nv.nv_in_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_peer + nv.nv_in_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + nv.nv_in_ack_off),
      reinterpret_cast<uint32_t*>(h->dev_peer + nv.nv_in_ack_off),
      reinterpret_cast<uint32_t*>(mine + host.flag_off),
      reinterpret_cast<uint32_t*>(remote + host.flag_off),
      reinterpret_cast<uint32_t*>(mine + host.ack_off),
      reinterpret_cast<uint32_t*>(remote + host.ack_off),
      h->d_seq_push,
  };
  if (h->owner_bytes && count * 16 >= h->owner_bytes && (count & 1) == 0) {
    owner_push_reduce<Blocks, Sum2><<<Blocks, SMALL_PUSH_THREADS, 0, stream>>>(
        a, b, out, count, h->half_id, buf);
    return;
  }
  symmetric_push_reduce<Blocks, Sum2><<<Blocks, SMALL_PUSH_THREADS, 0, stream>>>(
      a, b, out, count, h->half_id, buf);
}

template <bool Sum2>
static void launch_small_push(
    Handle2x2* h, const uint4* a, const uint4* b, uint4* out, uint32_t count,
    cudaStream_t stream) {
  switch (h->small_push_blocks) {
    case 1: dispatch_small_push<1, Sum2>(h, a, b, out, count, stream); break;
    case 2: dispatch_small_push<2, Sum2>(h, a, b, out, count, stream); break;
    case 4: dispatch_small_push<4, Sum2>(h, a, b, out, count, stream); break;
    case 8: dispatch_small_push<8, Sum2>(h, a, b, out, count, stream); break;
    default: throw std::runtime_error("invalid small-push block count");
  }
}

static void set_small_push_blocks(int64_t handle, int blocks) {
  auto* h = reinterpret_cast<Handle2x2*>(handle);
  if (blocks != 0 && blocks != 1 && blocks != 2 && blocks != 4 && blocks != 8) {
    throw std::runtime_error("small-push blocks must be 0, 1, 2, 4 or 8");
  }
  // Preserve CTA-to-sequence mapping for the lifetime of each captured graph.
  if (blocks != 0) {
    if (h->configured_push_blocks != 0 && h->configured_push_blocks != blocks) {
      throw std::runtime_error("small-push block count is fixed per handle");
    }
    h->configured_push_blocks = blocks;
  }
  h->small_push_blocks = blocks;
}
