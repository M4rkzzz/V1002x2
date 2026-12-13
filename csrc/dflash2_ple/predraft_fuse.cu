#include <cuda_fp16.h>
#include <stdint.h>
using I=int64_t;
using S=cudaStream_t;
namespace h4 {
// 8 rows, 256 contiguous half8 packs. No in-place cross-row compaction.
__device__ __forceinline__ float bf(float x){
 unsigned u=__float_as_uint(x);return __uint_as_float((u+0x7fff+((u>>16)&1))&0xffff0000u);
}
__device__ __forceinline__ float butterfly(float x,int d){
 float y;asm("shfl.sync.bfly.b32 %0,%1,%2,31,0xffffffff;":"=f"(y):"f"(x),"r"(d));return __fadd_rn(x,y);
}
template<bool Context> __global__ void rows(const uint4* src,const int* path,const int* count,const uint4* weight,uint4* live,uint4* norm,float scale,float eps){
 int t=threadIdx.x,r=blockIdx.x,i=r*256+t,j=i;
 if constexpr(Context){int u=r<*count?path[r]:r;j=((t/64)*8+u)*64+t%64;}
 uint4 x=__ldg(src+j),w=__ldg(weight+t),o;
 float sum=0;
 #pragma unroll
 for(int k=0;k<8;k++){
  half &a=((half*)&x)[k];
  if constexpr(!Context)a=__float2half_rn(__fmul_rn(float(a),scale));
  sum=__fmaf_rn(float(a),float(a),sum);
 }
 live[i]=x;
 #pragma unroll
 for(int k=16;k;k>>=1)sum=butterfly(sum,k);
 __shared__ float z[8];if(!(t&31))z[t/32]=sum;__syncthreads();
 float acc=z[0];
 #pragma unroll
 for(int k=1;k<8;k++)acc=__fadd_rn(acc,z[k]);
 float inv=rsqrtf(__fadd_rn(__fmul_rn(acc,1.f/2048),eps));
 #pragma unroll
 for(int k=0;k<8;k++){
  float a=__fmul_rn(float(((half*)&x)[k]),inv),b=bf(float(((half*)&w)[k]));
  ((half*)&o)[k]=__float2half_rn(bf(__fmul_rn(a,b)));
 }
 norm[i]=o;
}
#define HD __device__ __forceinline__
#define SYNC8() __syncwarp(255)
#define READ128(x) __ldg(x)
#include "lanes.h"
template<bool C> __global__ void prepare(Feed a,Params b){update_lane<C>(a,b,threadIdx.x,blockIdx.x);}
__global__ void metadata_embedding(Meta a,int cols,int pitch,int first){embed_lane(a,cols,pitch,first,threadIdx.x,blockIdx.x);}
extern "C" int context(const uint4* raw,const int* path,const int* n,const uint4* w,uint4* h,uint4* y,float eps,S s){
 rows<true><<<8,256,0,s>>>(raw,path,n,w,h,y,1,eps);return cudaGetLastError();}
extern "C" int entry(const uint4* reduced,const uint4* w,uint4* res,uint4* y,float scale,float eps,S s){
 rows<false><<<8,256,0,s>>>(reduced,nullptr,nullptr,w,res,y,scale,eps);return cudaGetLastError();}
extern "C" int update(const Feed* a,const Params* b,int commit,S s){
 int blocks=1+(b->tokens-8+127)/128;
 if(commit)prepare<true><<<blocks,128,0,s>>>(*a,*b);else prepare<false><<<blocks,128,0,s>>>(*a,*b);
 return cudaGetLastError();}
extern "C" int embed(const Meta* a,int cols,int pitch,int first,S s){
 metadata_embedding<<<16+(cols+127)/128,128,0,s>>>(*a,cols,pitch,first);return cudaGetLastError();}
}
