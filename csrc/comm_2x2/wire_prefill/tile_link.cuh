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

template<bool Sum2>
__device__ __forceinline__ uint4 plane(const uint4* a, const uint4* b, int r, int i) {
  const int at=r*Vecs+i;
  if constexpr (Sum2) return add_fp16_u4(a[at],b[at]);
  return a[at];
}

template<bool Sum2>
__global__ void reduce(const uint4* a,const uint4* b,uint4* local,uint4* send,
                       int rank,Mail buf,int start,int len) {
  const int lo=start+len*blockIdx.x/PF_NV_BLOCKS, hi=lo+len/PF_NV_BLOCKS;
  buf.acquire();
  for (int i=lo+threadIdx.x;i<hi;i+=blockDim.x) {
    small_push_store(buf.peer+i,plane<Sum2>(a,b,rank^1,i));
    small_push_store(buf.peer+Vecs+i,plane<Sum2>(a,b,rank^3,i));
  }
  buf.exchange();
  for (int i=lo+threadIdx.x;i<hi;i+=blockDim.x) {
    local[i]=add_fp16_u4(plane<Sum2>(a,b,rank,i),small_push_load(buf.local+i));
    send[i]=add_fp16_u4(plane<Sum2>(a,b,rank^2,i),small_push_load(buf.local+Vecs+i));
  }
  buf.ack();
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

// Optional mapped transfers use the original streams, flags and barriers.
// All waits on host flags are hardware stream operations, never spinning CTAs.
template<bool Store>
__global__ void mapped(const uint4* src,uint4* dst,int count) {
  for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=gridDim.x*blockDim.x) {
    if constexpr (Store) small_push_store(dst+i,src[i]);
    else dst[i]=small_push_load(src+i);
  }
}
struct Transfer : Wave {
  int n,tile;
  Transfer(Handle2x2* h,cudaStream_t stream,bool resume=false):
      Wave(h,stream,Vecs*16/h->link_parts,resume),n(h->link_parts),tile(Vecs/n) {}
  void issue(int p,const uint8_t* input) {
    if (!(h->link_mode&2)) return push(p,input);
    auto* dst=h->host_dev_ptr+(local_buf-static_cast<uint8_t*>(h->host_ptr));
    mapped<true><<<32,256,0,h->dma_stream>>>(reinterpret_cast<const uint4*>(input)+p*tile,
                                              reinterpret_cast<uint4*>(dst)+p*tile,tile);
    stream_signal(h,h->dma_stream,send+p*FLAG_STRIDE,seq);
  }
  void receive(int p,uint8_t* result) {
    if (!(h->link_mode&4)) return pull(p,result);
    auto* src=h->host_dev_ptr+(remote_buf-static_cast<uint8_t*>(h->host_ptr));
    stream_wait_ge(h,h->h2d_stream,recv+p*FLAG_STRIDE,seq);
    mapped<false><<<32,256,0,h->h2d_stream>>>(reinterpret_cast<const uint4*>(src)+p*tile,
                                               reinterpret_cast<uint4*>(result)+p*tile,tile);
  }
};

template<bool Sum2>
static void begin(Handle2x2* h,cudaStream_t s,const uint4* a,const uint4* b,uint4* out) {
  Transfer w(h,s);
  auto* tmp=h->pf_send_dev[w.slot];
  for (int p=0;p<w.n;++p) {
    reduce<Sum2><<<PF_NV_BLOCKS,256,0,s>>>(a,b,out,reinterpret_cast<uint4*>(tmp),h->rank,mail(h),p*w.tile,w.tile);
    CUDA_CHECK(cudaEventRecord(h->ev_p1,s));
    CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream,h->ev_p1,0));
    w.issue(p,tmp);
    w.receive(p,h->pf_recv_dev);
    if (p+1==w.n/2) CUDA_CHECK(cudaEventRecord(h->ev_h2d,h->h2d_stream));
  }
  CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_h2d,0));
  w.post();
  add_fp16_inplace_kernel<<<128,256,0,s>>>(out,reinterpret_cast<uint4*>(h->pf_recv_dev),Vecs/2);
}

static void prefix(Handle2x2* h,cudaStream_t s,const uint8_t* inp) {
  Transfer w(h,s);
  for (int p=0;p<w.n/2;++p) w.issue(p,inp);
}

static void finish(Handle2x2* h,cudaStream_t s,const uint4* x,uint4* full) {
  Transfer w(h,s,true);
  CUDA_CHECK(cudaEventRecord(h->ev_p1,s));
  CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream,h->ev_p1,0));
  const int rank=h->rank;
  auto* remote=full+(rank^2)*Vecs;
  exchange<true><<<PF_NV_BLOCKS,256,0,s>>>(x,full+rank*Vecs,full+(rank^1)*Vecs,mail(h),0,Vecs);
  // 9:4 = [2,2 | 2,1,1]; 17:4 = [2,2 | 3,1]. Keep prefix and RS intact.
  if (w.n==4 && (h->link_mode==9 || h->link_mode==17)) {
    constexpr int Mi=1<<20;
    constexpr int off5[]={0,2,4,6,7,8},off4[]={0,2,4,7,8};
    const bool five=h->link_mode==9;
    const int* off=five?off5:off4;
    for(int p=0;p<(five?5:4);++p){
      const int pos=off[p]*Mi,len=(off[p+1]-off[p])*Mi;
      if(p>=2){
        CUDA_CHECK(cudaMemcpyAsync(w.local_buf+pos,reinterpret_cast<const uint8_t*>(x)+pos,len,cudaMemcpyDeviceToHost,h->dma_stream));
        stream_signal(h,h->dma_stream,w.send+p*FLAG_STRIDE,w.seq);
      }
      stream_wait_ge(h,h->h2d_stream,w.recv+p*FLAG_STRIDE,w.seq);
      CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(remote)+pos,w.remote_buf+pos,len,cudaMemcpyHostToDevice,h->h2d_stream));
      // Combine the first two incoming pieces for NV6 in mode 9. Exactly
      // four exchange tickets in both modes, with one ACK per host slot.
      if(five && p==0)continue;
      const int lo=(five && p==1)?0:pos;
      CUDA_CHECK(cudaEventRecord(h->ev_h2d,h->h2d_stream));
      CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_h2d,0));
      exchange<false><<<PF_NV_BLOCKS,256,0,s>>>(remote,nullptr,full+(rank^3)*Vecs,mail(h),lo/16,(pos+len-lo)/16);
    }
    w.join();
    return;
  }
  for (int p=0;p<w.n;++p) {
    if (p>=w.n/2) w.issue(p,reinterpret_cast<const uint8_t*>(x));
    w.receive(p,reinterpret_cast<uint8_t*>(remote));
    CUDA_CHECK(cudaEventRecord(h->ev_h2d,h->h2d_stream));
    CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_h2d,0));
    exchange<false><<<PF_NV_BLOCKS,256,0,s>>>(remote,nullptr,full+(rank^3)*Vecs,mail(h),p*w.tile,w.tile);
  }
  w.join();
}
} // namespace tile_link
