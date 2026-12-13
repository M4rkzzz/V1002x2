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

// Exact same physical rank ownership and order of FP16 additions as the
// single-shot NV6 reference. Only the per-CTA index range is segmented.
template <bool Sum2, bool Early=false>
static void wave_rs(Handle2x2* h, cudaStream_t stream, const uint4* a,
                    const uint4* b, uint4* out, uint32_t vecs) {
  const int parts = h->wave_parts;
  const uint32_t tile = vecs/parts;
  Wave w(h, stream, tile*16);
  auto* send = h->pf_send_dev[w.slot];
  for (int p = 0; p < parts; ++p) {
    pf_rs_nv6_kernel<Sum2><<<PF_NV_BLOCKS, 256, 0, stream>>>(
        a, b, out, reinterpret_cast<uint4*>(send), vecs, h->rank,
        h->dev_self + h->dL.pf_nv_stage_off, h->dev_peer + h->dL.pf_nv_stage_off,
        reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
        reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
        reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
        reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off),
        ++h->pf_nv_seq, p*tile, tile);
    CUDA_CHECK(cudaEventRecord(h->ev_p1, stream));
    CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream, h->ev_p1, 0));
    w.submit(p, send, h->pf_recv_dev);
    if constexpr (Early) {
      if (p+1==parts/2) CUDA_CHECK(cudaEventRecord(h->ev_h2d,h->h2d_stream));
    }
  }
  if constexpr (Early) {
    // This wait snapshots the first record. post() records the tail on the
    // same event only after the prefix wait has been enqueued.
    CUDA_CHECK(cudaStreamWaitEvent(stream,h->ev_h2d,0));
    w.post();
    add_fp16_inplace_kernel<<<128,256,0,stream>>>(out,reinterpret_cast<uint4*>(h->pf_recv_dev),vecs/2);
    return;
  }
  w.join();
  add_fp16_inplace_kernel<<<128, 256, 0, stream>>>(out, reinterpret_cast<uint4*>(h->pf_recv_dev), vecs);
}

template <bool PrefixSent=false>
static void wave_ag(Handle2x2* h, cudaStream_t stream, const uint8_t* inp,
                    uint8_t* const (&outs)[4], uint32_t vecs) {
  const int parts = h->wave_parts;
  const uint32_t tile = vecs/parts;
  Wave w(h, stream, tile*16, PrefixSent);
  if constexpr (PrefixSent) {
    CUDA_CHECK(cudaEventRecord(h->ev_p1,stream));
    CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream,h->ev_p1,0));
  }
  auto* remote = outs[h->remote_peer];
  pf_ag_nv6_exchange_kernel<true><<<PF_NV_BLOCKS, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(inp), reinterpret_cast<uint4*>(outs[h->rank]),
      reinterpret_cast<uint4*>(outs[h->nv_partner]), vecs,
      h->dev_self + h->dL.pf_nv_stage_off, h->dev_peer + h->dL.pf_nv_stage_off,
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
      reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
      reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off),
      ++h->pf_nv_seq);
  drain_nv(h, stream);
  for (int p = 0; p < parts; ++p) {
    if (!PrefixSent || p>=parts/2) w.push(p,inp);
    w.pull(p,remote);
    CUDA_CHECK(cudaEventRecord(h->ev_h2d, h->h2d_stream));
    CUDA_CHECK(cudaStreamWaitEvent(stream, h->ev_h2d, 0));
    pf_ag_nv6_exchange_kernel<false><<<PF_NV_BLOCKS, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(remote) + p*tile, nullptr,
        reinterpret_cast<uint4*>(outs[h->rank ^ 3]) + p*tile, tile,
        h->dev_self + h->dL.pf_nv_stage_off, h->dev_peer + h->dL.pf_nv_stage_off,
        reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_flag_off),
        reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_flag_off),
        reinterpret_cast<uint32_t*>(h->dev_self + h->dL.pf_nv_ack_off),
        reinterpret_cast<const uint32_t*>(h->dev_peer + h->dL.pf_nv_ack_off),
        ++h->pf_nv_seq);
  }
  w.join();
}
