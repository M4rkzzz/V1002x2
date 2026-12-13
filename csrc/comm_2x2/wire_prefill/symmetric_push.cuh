// Single ordered stream per communicator, fixed CTA count. For each peer edge,
// finishing exchange t requires observing its release t. The peer could not
// have released t until it completed every read in t-1. Thus before writing
// t+1, both sides have consumed t-1. The four-slot ring only needs two slots.
// This implication holds independently for NVLink and host-staged exchange.
// No explicit consumption ACK, and no overflow-sensitive less-than test.
template <int Blocks, bool Sum2>
__global__ void symmetric_push_reduce(
    const uint4* __restrict__ a, const uint4* __restrict__ b,
    uint4* __restrict__ out, uint32_t count, int half_id, SmallPushBuffers buf) {
  static_assert(SMALL_SLOTS >= 2 && (SMALL_SLOTS & (SMALL_SLOTS - 1)) == 0);
  const int block = blockIdx.x;
  const int lane = threadIdx.x;
  const uint32_t i = count * block / Blocks + lane;
  const bool valid = i < count * (block + 1) / Blocks;
  __shared__ uint32_t sequence;
  if (lane == 0) {
    const uint32_t next = buf.sequence[block] + 1;
    buf.sequence[block] = next;
    sequence = next;
  }
  uint4 value;
  if (valid) {
    value = a[i];
    if constexpr (Sum2) value = add_fp16_u4(value, b[i]);
  }
  __syncthreads();
  const uint32_t seq = sequence;
  const uint32_t slot = seq & (SMALL_SLOTS - 1);
  const int flag = (slot * SMALL_PUSH_MAX_BLOCKS + block) * FLAG_STRIDE;
  const int offset = slot * (SMALL_LOW_MAX_BYTES / sizeof(uint4)) + i;
  if (valid) small_push_store(buf.peer_input + offset, value);
  __syncthreads();
  if (lane == 0) {
    st_rel_sys(buf.peer_nv_ready + flag, seq);
    while (ld_acq_sys(buf.local_nv_ready + flag) != seq) {}
  }
  __syncthreads();
  uint4 pair;
  if (valid) {
    const uint4 peer = small_push_load(buf.local_input + offset);
    const bool owner = (i >= count / 2) == (half_id != 0);
    pair = owner ? add_fp16_u4(value, peer) : add_fp16_u4(peer, value);
    small_push_store(buf.remote_host + offset, pair);
  }
  __syncthreads();
  if (lane == 0) {
    st_rel_sys(buf.remote_host_ready + flag, seq);
    while (ld_acq_sys(buf.local_host_ready + flag) != seq) {}
  }
  __syncthreads();
  if (valid) out[i] = add_fp16_u4(pair, small_push_load(buf.local_host + offset));
}
