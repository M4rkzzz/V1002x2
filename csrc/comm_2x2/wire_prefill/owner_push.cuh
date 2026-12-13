// One owner per half within each NVLink island. The pair exchanges two
// disjoint halves over NVLink; only one copy of each FP16 half crosses QPI.
// The second NVLink publication distributes the finished sum. All 3 phases
// use the same four-slot sequence, including transitions to full push.
template<int Blocks, bool Sum2>
__global__ void owner_push_reduce(const uint4* __restrict__ a,
                                  const uint4* __restrict__ b,
                                  uint4* __restrict__ out, uint32_t count,
                                  int half_id, SmallPushBuffers buf) {
  const int block = blockIdx.x, t = threadIdx.x;
  const int half_len = count >> 1;
  const int i = half_len * block / Blocks + t;
  const int own = half_id * half_len + i;
  const int other = (1 - half_id) * half_len + i;
  const bool valid = i < half_len * (block + 1) / Blocks;
  __shared__ uint32_t sequence;
  if (t == 0) {
    sequence = ++buf.sequence[block];
  }
  uint4 local, forward;
  if (valid) {
    local = a[own];
    forward = a[other];
    if constexpr (Sum2) {
      local = add_fp16_u4(local, b[own]);
      forward = add_fp16_u4(forward, b[other]);
    }
  }
  __syncthreads();
  const uint32_t seq = sequence, slot = seq & (SMALL_SLOTS - 1);
  const int flag = (slot * SMALL_PUSH_MAX_BLOCKS + block) * FLAG_STRIDE;
  const int offset = slot * (SMALL_LOW_MAX_BYTES / sizeof(uint4)) + i;
  const int returned = offset + SMALL_LOW_HALF_BYTES / sizeof(uint4);
  if (valid) small_push_store(buf.peer_input + offset, forward);
  __syncthreads();
  if (t == 0) {
    st_rel_sys(buf.peer_nv_ready + flag, seq);
    while (ld_acq_sys(buf.local_nv_ready + flag) != seq) {}
  }
  __syncthreads();
  uint4 partial;
  if (valid) {
    partial = add_fp16_u4(local, small_push_load(buf.local_input + offset));
    small_push_store(buf.remote_host + offset, partial);
  }
  __syncthreads();
  if (t == 0) {
    st_rel_sys(buf.remote_host_ready + flag, seq);
    while (ld_acq_sys(buf.local_host_ready + flag) != seq) {}
  }
  __syncthreads();
  if (valid) {
    const uint4 sum = add_fp16_u4(partial, small_push_load(buf.local_host + offset));
    small_push_store(buf.peer_input + returned, sum);
    out[own] = sum;
  }
  __syncthreads();
  if (t == 0) {
    // Dedicated second mailbox, not a consumption acknowledgment.
    st_rel_sys(buf.peer_nv_ack + flag, seq);
    while (ld_acq_sys(buf.local_nv_ack + flag) != seq) {}
  }
  __syncthreads();
  if (valid) out[other] = small_push_load(buf.local_input + returned);
}
