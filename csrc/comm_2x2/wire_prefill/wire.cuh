namespace neon {
using tagwire::get;
using tagwire::put;
struct Endpoints { Device *self, *pair; Host *here, *there; int half; };
// Exact pack, poll and carry-mask routines extracted from frozen Loom-v3.
#include "neon_ops.cuh"

static Endpoints endpoints(int64_t id) {
  auto* h = reinterpret_cast<Handle2x2*>(id);
  size_t dev = h->dL.tw + 6*sizeof(tagwire::Dev);
  auto* host = h->host_dev_ptr + h->hL.tw + 6*sizeof(tagwire::Host);
  return {reinterpret_cast<Device*>(h->dev_self + dev),
          reinterpret_cast<Device*>(h->dev_peer + dev),
          reinterpret_cast<Host*>(host + h->rank*h->hL.per_rank_bytes),
          reinterpret_cast<Host*>(host + h->remote_peer*h->hL.per_rank_bytes), h->half_id};
}

__global__ void selector224(const uint4* x, uint4* out, Endpoints m) {
  int b = blockIdx.x, t = threadIdx.x, i = b*Threads + t;
  int own = m.half*Width + i, other = (1-m.half)*Width + i;
  __shared__ unsigned epoch;
  if (t == 0) epoch = ++m.self->ar_epoch[b];
  uint4 a = x[own], y = x[other];
  __syncthreads();
  unsigned s = epoch, slot = s & 1, tag = s & 65535u;
  publish(m.pair->take[slot]+i, y, tag);
  // Same owner and same two FP32-add -> FP16-RN boundaries as small_ar<4,8,4,false>.
  uint4 part = add_fp16_u4(a, arrive(m.self->take[slot]+i, tag));
  uint4 remote = narrow(m, i, s, part);
  uint4 sum = add_fp16_u4(part, remote);
  publish(m.pair->give[slot]+i, sum, tag);
  out[own] = sum;
  out[other] = arrive(m.self->give[slot]+i, tag);
}

__device__ __forceinline__ U64 receive(const U64* p, unsigned s) {
  U64 msg;
  do { msg = get(p); } while (unsigned(msg >> 32) != s);
  return msg;
}

__global__ void gather32(const unsigned* x, unsigned* out, unsigned n, int rank, Endpoints m) {
  int b = blockIdx.x, t = threadIdx.x, i = b*Threads + t;
  __shared__ unsigned epoch;
  if (t == 0) epoch = ++m.self->ag_epoch[b];
  // Variable sizes: absent CTAs don't advance their counters. The last active
  // CTA exchanges *all* 64 words, padding on the wire only, even at tag wrap.
  unsigned value = i < n ? x[i] : 0u;
  __syncthreads();
  unsigned s = epoch, slot = s & 1;
  U64 msg = (U64(s) << 32) | value;
  put(m.there->direct[slot]+i, msg);      // XOR 2, once across NUMA
  put(m.pair->local[slot]+i, msg);        // XOR 1
  U64 remote = receive(m.here->direct[slot]+i, s);
  put(m.pair->forwarded[slot]+i, remote); // XOR 2 then XOR 1
  U64 peer = receive(m.self->local[slot]+i, s);
  U64 diagonal = receive(m.self->forwarded[slot]+i, s);
  if (i < n) {
    out[rank*n+i] = value;
    out[(rank^1)*n+i] = unsigned(peer);
    out[(rank^2)*n+i] = unsigned(remote);
    out[(rank^3)*n+i] = unsigned(diagonal);
  }
}

static void selector_out(int64_t id, const torch::Tensor& x, torch::Tensor& out) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  selector224<<<Width/Threads, Threads, 0, stream>>>(
      reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<uint4*>(out.data_ptr()), endpoints(id));
}
static void gather_out(int64_t id, const torch::Tensor& x, torch::Tensor& out) {
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  unsigned n = x.numel()*x.element_size()/4;
  gather32<<<(n+Threads-1)/Threads, Threads, 0, stream>>>(
      reinterpret_cast<const unsigned*>(x.data_ptr()), reinterpret_cast<unsigned*>(out.data_ptr()),
      n, reinterpret_cast<Handle2x2*>(id)->rank, endpoints(id));
}
} // namespace neon
