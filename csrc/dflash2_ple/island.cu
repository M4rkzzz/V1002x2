#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <stdint.h>
struct Pair {const uint4 *s,*p;};
extern "C" int share(void *p,cudaIpcMemHandle_t* h,size_t *off){
 CUdeviceptr base; auto rc=cuMemGetAddressRange(&base,nullptr,(CUdeviceptr)p);if(rc)return rc;
 *off=(size_t)p-base;return cudaIpcGetMemHandle(h,(void*)base);
}
extern "C" int bind_peer(cudaIpcMemHandle_t* h,void **p){return cudaIpcOpenMemHandle(p,*h,cudaIpcMemLazyEnablePeerAccess);}
// Tables are immutable. 1 warp = one row = 32 contiguous 16-byte loads.
__global__ void island(Pair lo,Pair hi,const int64_t* ids,const int64_t* anchor,uint4 *out,int n){
 int t=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x&31;
 if(t>=2*n)return;
 int j=t>=n?t-n:t;int id=int(t<n?ids[j]:(j%112<16?anchor[j/112]:ids[j-16]));
 id=max(0,min(id,248319));Pair owner=id<124160?lo:hi;
 const uint4 *src=t<n?owner.s:owner.p;
 uint4 v=src[(id-(id>=124160?124160:0))*32+l];
 half2 *p=(half2*)&v;
 #pragma unroll
 for(int k=0;k<4;k++)p[k]=__hadd2(p[k],__float2half2_rn(0.f));
 out[t*32+l]=v;
}
extern "C" int gather(const uint4 *s0,const uint4 *p0,const uint4 *s1,const uint4 *p1,const int64_t* ids,const int64_t* anchor,uint4 *out,int b,cudaStream_t st){
 island<<<b*112,64,0,st>>>({s0,p0},{s1,p1},ids,anchor,out,112*b);return cudaGetLastError();
}
