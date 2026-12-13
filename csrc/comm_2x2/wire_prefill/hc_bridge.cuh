// Contract: TP4 8192-row owner cycle, FP16 H=2048, 8 transfers of 1 MiB.
// The three calls are consecutive on this handle; no other collective occurs
// between them. Only the two 1024-row local HC calculations are interleaved.
namespace hc_bridge {
constexpr int Vecs=2048*2048/8;
static void begin(int64_t id, const torch::Tensor& a, const torch::Tensor& b,
                  torch::Tensor& out, bool sum2) {
  auto* h=reinterpret_cast<Handle2x2*>(id);
  cudaStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  auto* x=static_cast<const uint4*>(a.data_ptr());
  auto* y=static_cast<uint4*>(out.data_ptr());
  if (h->link_mode) {
    if (sum2) return tile_link::begin<true>(h,stream,x,static_cast<const uint4*>(b.data_ptr()),y);
    return tile_link::begin<false>(h,stream,x,nullptr,y);
  }
  if (sum2) wave_rs<true,true>(h,stream,x,static_cast<const uint4*>(b.data_ptr()),y,Vecs);
  else wave_rs<false,true>(h,stream,x,nullptr,y,Vecs);
}

static void midpoint(int64_t id, torch::Tensor& reduced, const torch::Tensor& local) {
  auto* h=reinterpret_cast<Handle2x2*>(id);
  cudaStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  const uint32_t rs_slot=h->pf_host_seq & (PF_SLOTS-1);
  // The prefix is ready. Publish only it to the next AG slot. The two DMA
  // streams retain the RS tail in front of the AG transfers in FIFO order.
  if (h->link_mode) tile_link::prefix(h,stream,static_cast<const uint8_t*>(local.data_ptr()));
  else {
    Wave ag(h,stream,Vecs*16/h->wave_parts);
    for (int p=0; p<h->wave_parts/2; ++p) ag.push(p,static_cast<const uint8_t*>(local.data_ptr()));
  }
  CUDA_CHECK(cudaStreamWaitEvent(stream,h->ev_h2d,0));
  CUDA_CHECK(cudaStreamWaitEvent(stream,h->ev_d2h[rs_slot],0));
  add_fp16_inplace_kernel<<<128,256,0,stream>>>(static_cast<uint4*>(reduced.data_ptr())+Vecs/2,
      reinterpret_cast<const uint4*>(h->pf_recv_dev)+Vecs/2,Vecs/2);
}

static void finish(int64_t id, const torch::Tensor& local, torch::Tensor& full) {
  auto* h=reinterpret_cast<Handle2x2*>(id);
  cudaStream_t stream=at::cuda::getCurrentCUDAStream().stream();
  if (h->link_mode) return tile_link::finish(h,stream,static_cast<const uint4*>(local.data_ptr()),
                                             static_cast<uint4*>(full.data_ptr()));
  auto* base=static_cast<uint8_t*>(full.data_ptr());
  uint8_t* outputs[]={base,base+Vecs*16,base+Vecs*32,base+Vecs*48};
  wave_ag<true>(h,stream,static_cast<const uint8_t*>(local.data_ptr()),outputs,Vecs);
}

static void project(const torch::Tensor& x, const torch::Tensor& w,
                    torch::Tensor& y, torch::Tensor& workspace) {
  // One worker thread per GPU. Retain the full shape's split scheme as well
  // as its tile, not just a matching output dtype.
  thread_local hc_tile::Projection whole(2048), tile(1024);
  tile.apply(static_cast<const half*>(x.data_ptr()),static_cast<const half*>(w.data_ptr()),
             static_cast<half*>(y.data_ptr()),workspace.data_ptr(),
             at::cuda::getCurrentCUDAStream().stream(),whole.pick.algo);
}
} // namespace hc_bridge
