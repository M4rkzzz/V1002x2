// 35B TP4. Each GPU holds its own expert shard and an exact copy of r^2.
// The primary and mirror are evaluated independently, never as a wider GEMM.
// No host flags / buffers are needed for the two inner collectives.
namespace mirror {
using namespace tile_link;
static void tail(int64_t id, torch::Tensor& reduced) {
  auto* h=reinterpret_cast<Handle2x2*>(id);
  auto s=at::cuda::getCurrentCUDAStream().stream();
  CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_h2d,0));
  CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_d2h[h->pf_host_seq&(PF_SLOTS-1)],0));
  add_fp16_inplace_kernel<<<128,256,0,s>>>(static_cast<uint4*>(reduced.data_ptr())+Vecs/2,
        reinterpret_cast<const uint4*>(h->pf_recv_dev)+Vecs/2,Vecs/2);
}
static void prefix(int64_t id, const torch::Tensor& x) {
  auto* h=reinterpret_cast<Handle2x2*>(id);
  tile_link::prefix(h,at::cuda::getCurrentCUDAStream().stream(),static_cast<const uint8_t*>(x.data_ptr()));
}
static void gather(int64_t id, const torch::Tensor& local, torch::Tensor& pair) {
  auto* h=reinterpret_cast<Handle2x2*>(id);
  auto s=at::cuda::getCurrentCUDAStream().stream();
  const int n=local.numel()/8,r=h->rank&1;
  auto* p=static_cast<uint4*>(pair.data_ptr());
  drain_nv(h,s);
  exchange<true><<<PF_NV_BLOCKS,256,0,s>>>(static_cast<const uint4*>(local.data_ptr()),p+r*n,p+(1-r)*n,mail(h),0,n);
}

struct Two {
  const uint4* routed;
  const uint4* shared;
  __device__ __forceinline__ uint4 read(int i) const {return add_fp16_u4(routed[i],shared[i]);}
};
__global__ void reduce_two(Two own,Two copy,uint4* output,int rank,int n,Mail buf) {
  const int lo=n*blockIdx.x/PF_NV_BLOCKS,hi=lo+n/PF_NV_BLOCKS;
  buf.acquire();
  for(int i=lo+threadIdx.x;i<hi;i+=blockDim.x) {
    const int j=i+(1-rank)*n;
    small_push_store(buf.peer+i,own.read(j));
    small_push_store(buf.peer+n+i,copy.read(j));
  }
  buf.exchange();
  for(int i=lo+threadIdx.x;i<hi;i+=blockDim.x) {
    const int j=i+rank*n;
    // Preserve the TP4 FP16 reduction tree, including both intermediate roundings.
    const uint4 local=add_fp16_u4(own.read(j),small_push_load(buf.local+i));
    const uint4 remote=add_fp16_u4(copy.read(j),small_push_load(buf.local+n+i));
    output[i]=add_fp16_u4(local,remote);
  }
  buf.ack();
}
static void reduce(int64_t id,const torch::Tensor& a,const torch::Tensor& b,
                   const torch::Tensor& c,const torch::Tensor& d,torch::Tensor& y) {
  auto* h=reinterpret_cast<Handle2x2*>(id);
  auto s=at::cuda::getCurrentCUDAStream().stream();
  auto planes=[](const torch::Tensor& x,const torch::Tensor& z){
    return Two{static_cast<const uint4*>(x.data_ptr()),static_cast<const uint4*>(z.data_ptr())};
  };
  reduce_two<<<PF_NV_BLOCKS,256,0,s>>>(planes(a,b),planes(c,d),static_cast<uint4*>(y.data_ptr()),h->rank&1,y.numel()/8,mail(h));
  drain_nv(h,s);
}
} // namespace mirror
