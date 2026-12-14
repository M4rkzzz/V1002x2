#include "hc.cuh"
#include <cooperative_groups.h>
namespace tagwire {
__device__ __forceinline__ uint4 row(const int*ids,const uint4*w,int first,int vec){
 int local=ids[vec>>8]-first;
 return unsigned(local)<62080?__ldg(w+local*256+(vec&255)):uint4{};
}
__global__ void embed(const int*ids,const uint4*w,int first,uint4*out,Endpoints m){
 int c=blockIdx.x,t=threadIdx.x,i=c*64+t,own=m.half*Width+i,other=(1-m.half)*Width+i;
 __shared__ unsigned seq;
 if(!t)seq=++m.self->epoch[c];
 uint4 x=row(ids,w,first,own),y=row(ids,w,first,other);
 __syncthreads();unsigned s=seq,slot=s&1,tag=(s+0xff00u)&65535u;
 publish(m.pair->take[slot]+i,y,tag);
 uint4 part=add_fp16_u4(x,arrive(m.self->take[slot]+i,tag));
 publish(m.there->data[slot]+i,part,tag);
 uint4 sum=add_fp16_u4(part,arrive(m.here->data[slot]+i,tag));
 publish(m.pair->give[slot]+i,sum,tag);out[own]=sum;out[other]=arrive(m.self->give[slot]+i,tag);
}}
extern "C" int gather(Handle2x2*h,int*ids,uint4*w,int first,uint4*out,cudaStream_t s){
 tagwire::embed<<<16,64,0,s>>>(ids,w,first,out,tagwire::endpoints(h,4));return cudaGetLastError();}
// Low was written by Fold in THIS launch. Use coherent .cg, not .nc.
template<int Steps, int Window>
__device__ __forceinline__ void pipe_low(float (&d)[8], const uint4* a, const uint4* b) {
  static_assert(Window <= Steps);
  uint4 ax[Window], bw[Window];
#pragma unroll
  for (int k=0; k<Window; ++k) {
    bw[k]=read4(b+k);
    ax[k]=small_push_load(a+k);
  }
  // A real loop-carried dependency keeps PTXAS from collapsing a fully
  // unrolled preload back into a two-register ping-pong (verified in SASS).
  constexpr int Refill = (Steps-Window)/Window;
#pragma unroll 1
  for (int tile=0; tile<Refill; ++tile) {
#pragma unroll
    for (int j=0; j<Window; ++j) {
      const uint4 va=ax[j], vb=bw[j];
      bw[j]=read4(b+(tile+1)*Window+j);
      ax[j]=small_push_load(a+(tile+1)*Window+j);
      mma8(d,va.x,va.y,vb.x,vb.y);
      mma8(d,va.z,va.w,vb.z,vb.w);
    }
  }
#pragma unroll
  for (int j=0; j<Window; ++j) {
    const uint4 va=ax[j], vb=bw[j];
    mma8(d,va.x,va.y,vb.x,vb.y);
    mma8(d,va.z,va.w,vb.z,vb.w);
  }
#pragma unroll
  for (int k=(Refill+1)*Window; k<Steps; ++k) {
    const uint4 va=small_push_load(a+k), vb=read4(b+k);
    mma8(d,va.x,va.y,vb.x,vb.y);
    mma8(d,va.z,va.w,vb.z,vb.w);
  }
}

struct H{uint4*x,*down,*up;float*tmp;half*low,*inj,*y;};
template<int N,int W> __global__ void baseline(H h){down_pipe<N,W>(h.x,h.down,h.tmp);}
template<int N,int W> __global__ void hc_chain(H h){
 auto grid=cooperative_groups::this_grid();int b=blockIdx.x,l=threadIdx.x;
 if(b<(N==272?198:152))down_flat<N,W>(h.x,h.down,h.tmp);
 grid.sync();if(b<N/4)fold<N,false>(h.tmp,h.low,h.inj);grid.sync();
 int r=(l&3)|((l&16)>>2);float d[8]={};
 pipe_low<32,4>(d,(const uint4*)h.low+r*32,h.up+(b*8+((l>>2)&3)*2048+r)*32);
 mix(d,(const half*)h.x,h.y,b);
}
template<int N,int W> int go(H h,int fused,cudaStream_t s){
 if(fused){void* arg[]={&h};return cudaLaunchCooperativeKernel((const void*)hc_chain<N,W>,256,32,arg,0,s);}
 baseline<N,W><<<dim3(N==272?22:19,(N+31)/32),32,0,s>>>(h);
 finish_down<N,false><<<N/4,32,0,s>>>(h.tmp,h.low,h.inj);
 hc_up_m8<false,true,4><<<256,32,0,s>>>((uint4*)h.low,h.up,(half*)h.x,h.y);return cudaGetLastError();}
extern "C" int hc(H h,int n,int fused,cudaStream_t s){return n==272?go<272,8>(h,fused,s):go<256,12>(h,fused,s);}
