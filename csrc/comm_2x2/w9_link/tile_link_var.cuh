// Included after the unmodified W7 tile_link and hc_bridge. No new handle fields.
namespace w9 {
using tile_link::mail;
using tile_link::exchange;
using T=torch::Tensor;
static cudaStream_t stream(){return at::cuda::getCurrentCUDAStream().stream();}
static uint4* ptr(const T& x){return static_cast<uint4*>(x.data_ptr());}
static int edge(int n,int i){return (n*i/4)*256;}
static void add(Handle2x2*h,const T& y,int a,int b){
 add_fp16_inplace_kernel<<<128,256,0,stream()>>>(ptr(y)+a,reinterpret_cast<uint4*>(h->pf_recv_dev)+a,b-a);
}
static void tx(Wave&w,int p,const uint4*x,int lo,int hi){
 auto*h=w.h;
 CUDA_CHECK(cudaMemcpyAsync(w.local_buf+lo*16,x+lo,(hi-lo)*16,cudaMemcpyDeviceToHost,h->dma_stream));
 stream_signal(h,h->dma_stream,w.send+p*FLAG_STRIDE,w.seq);
}
static void rx(Wave&w,int p,uint4*x,int lo,int hi){
 auto*h=w.h;
 stream_wait_ge(h,h->h2d_stream,w.recv+p*FLAG_STRIDE,w.seq);
 CUDA_CHECK(cudaMemcpyAsync(x+lo,w.remote_buf+lo*16,(hi-lo)*16,cudaMemcpyHostToDevice,h->h2d_stream));
}
// Dynamic stride version of the W7 push kernel; mailbox planes keep fixed offsets.
template<bool Two> __device__ __forceinline__ uint4 load(const uint4*a,const uint4*b,int i){
 if constexpr(Two)return add_fp16_u4(a[i],b[i]);
 return a[i];
}
template<bool Two> __global__ void rs(const uint4*a,const uint4*b,uint4*out,uint4*send,int r,
 tile_link::Mail buf,int n,int start,int len){
 const int lo=start+len*blockIdx.x/PF_NV_BLOCKS,hi=lo+len/PF_NV_BLOCKS;
 buf.acquire();
 for(int i=lo+threadIdx.x;i<hi;i+=blockDim.x){
  small_push_store(buf.peer+i,load<Two>(a,b,(r^1)*n+i));
  small_push_store(buf.peer+tile_link::Vecs+i,load<Two>(a,b,(r^3)*n+i));
 }
 buf.exchange();
 for(int i=lo+threadIdx.x;i<hi;i+=blockDim.x){
  out[i]=add_fp16_u4(load<Two>(a,b,r*n+i),small_push_load(buf.local+i));
  send[i]=add_fp16_u4(load<Two>(a,b,(r^2)*n+i),small_push_load(buf.local+tile_link::Vecs+i));
 }
 buf.ack();
}
static void begin(int64_t id,const T&a,const T&b,const T&y,bool two,bool early){
 auto*h=reinterpret_cast<Handle2x2*>(id);auto s=stream();int n=y.size(0);
 Wave w(h,s,0);auto*send=reinterpret_cast<uint4*>(h->pf_send_dev[w.slot]);
 for(int p=0;p<4;p++){
  int l=edge(n,p),u=edge(n,p+1);auto m=mail(h);
  if(two)rs<true><<<PF_NV_BLOCKS,256,0,s>>>(ptr(a),ptr(b),ptr(y),send,h->rank,m,n*256,l,u-l);
  else rs<false><<<PF_NV_BLOCKS,256,0,s>>>(ptr(a),nullptr,ptr(y),send,h->rank,m,n*256,l,u-l);
  CUDA_CHECK(cudaEventRecord(h->ev_p1,s));
  CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream,h->ev_p1,0));
  tx(w,p,send,l,u);
 }
 // All producer waits now captured their records. Reuse p1 for the half boundary.
 for(int p=0;p<4;p++){
  rx(w,p,reinterpret_cast<uint4*>(h->pf_recv_dev),edge(n,p),edge(n,p+1));
  if(p==(early?0:1))CUDA_CHECK(cudaEventRecord(h->ev_h2d,h->h2d_stream));
  if(early && p==1)CUDA_CHECK(cudaEventRecord(h->ev_p1,h->h2d_stream));
 }
 CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_h2d,0));w.post();add(h,y,0,edge(n,early?1:2));
}
static void next(int64_t id,const T&y,bool quarter,bool ag_open){
 auto*h=reinterpret_cast<Handle2x2*>(id);auto s=stream();int n=y.size(0);
 if(quarter){
  CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_p1,0));add(h,y,edge(n,1),edge(n,2));
 }else{
  CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_h2d,0));
  CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_d2h[(h->pf_host_seq-int(ag_open))&(PF_SLOTS-1)],0));
  add(h,y,edge(n,2),edge(n,4));
 }
}
// AG head both directions submitted before the last projection. No alias with RS.
static void prefix(int64_t id,const T&x,const T&full,int phase){
 auto*h=reinterpret_cast<Handle2x2*>(id);int n=x.size(0);Wave w(h,stream(),0,phase==2);
 if(phase==2){
  CUDA_CHECK(cudaEventRecord(h->ev_p1,stream()));
  CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream,h->ev_p1,0));
 }
 auto*remote=ptr(full)+(h->rank^2)*n*256;
 for(int p=(phase==2);p<(phase==1?1:2);p++){
  tx(w,p,ptr(x),edge(n,p),edge(n,p+1));rx(w,p,remote,edge(n,p),edge(n,p+1));
 }
}
static void finish(int64_t id,const T&x,const T&full){
 auto*h=reinterpret_cast<Handle2x2*>(id);int n=x.size(0),v=n*256,r=h->rank;auto s=stream();
 Wave w(h,s,0,true);auto*remote=ptr(full)+(r^2)*v;
 CUDA_CHECK(cudaEventRecord(h->ev_p1,s));CUDA_CHECK(cudaStreamWaitEvent(h->dma_stream,h->ev_p1,0));
 exchange<true><<<PF_NV_BLOCKS,256,0,s>>>(ptr(x),ptr(full)+r*v,ptr(full)+(r^1)*v,mail(h),0,v);
 int off[]={0,edge(n,1),edge(n,2),edge(n,3),n*7/8*256,v};
 for(int p=1;p<5;p++){
  int l=p==1?0:off[p],u=off[p+1];
  if(p>=2){tx(w,p,ptr(x),l,u);rx(w,p,remote,l,u);}
  CUDA_CHECK(cudaEventRecord(h->ev_h2d,h->h2d_stream));CUDA_CHECK(cudaStreamWaitEvent(s,h->ev_h2d,0));
  exchange<false><<<PF_NV_BLOCKS,256,0,s>>>(remote,nullptr,ptr(full)+(r^3)*v,mail(h),l,u-l);
 }
 w.join();
}
static void mm512(const T&x,const T&w,const T&y,const T&tmp){
 thread_local hc_tile::Projection whole(2048),part(512);
 part.apply((const half*)x.data_ptr(),(const half*)w.data_ptr(),(half*)y.data_ptr(),tmp.data_ptr(),stream(),whole.pick.algo);
}
}
