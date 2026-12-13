#include <cuda_fp16.h>
#include <cooperative_groups.h>
using U=unsigned;using L=long long;
__device__ __forceinline__ U key(U v,int i){
 U a=v&32767;if(!a)v=0;
 U k=a>31744?65535:(v^((v&32768)?65535:32768));return (k<<16)|(65535-i);
}
// Unique 32-bit radix key. MSD descent: all 4 bytes, including tie index.
template<int N> __device__ __forceinline__ void reduce64(U (&z)[N],U *hist,U *sel){
 int t=threadIdx.x;U prefix=0,mask=0;int kth=64;
 #pragma unroll 1
 for(int shift=24;shift>=0;shift-=8){
  hist[t]=0;__syncthreads();
  #pragma unroll
  for(int j=0;j<N;j++)if((z[j]&mask)==prefix)atomicAdd(hist+((z[j]>>shift)&255),1u);
  __syncthreads();U count=hist[255-t],val=count;
  #pragma unroll
  for(int k=1;k<32;k*=2){U b=__shfl_up_sync(~0u,val,k);if((t&31)>=k)val+=b;}
  if(t%32==31)sel[t/32]=val;__syncthreads();
  #pragma unroll
  for(int k=0;k<7;k++)if(t/32>k)val+=sel[k];
  if(val>=kth&&val-count<kth){sel[8]=255-t;sel[9]=kth-(val-count);}
  __syncthreads();prefix|=sel[8]<<shift;kth=sel[9];mask|=255u<<shift;__syncthreads();
 }
 if(!t)hist[0]=0;__syncthreads();
 #pragma unroll
 for(int j=0;j<N;j++)if(z[j]>=prefix)sel[atomicAdd(hist,1u)]=z[j];
 __syncthreads();
}
__global__ void compact(const ushort* src,U*scratch,L*ids){
 __shared__ U hist[256],sel[64];int t=threadIdx.x,b=blockIdx.x,r=b/16,seg=b%16;
 U v[16];
 #pragma unroll
 for(int j=0;j<2;j++){
  int i=(j*256+t)*8;uint4 x={};if(i<3880)x=__ldg((const uint4*)(src+r*62080+seg*3880+i));
  #pragma unroll
  for(int k=0;k<8;k++)v[j*8+k]=i<3880?key(((ushort*)&x)[k],seg*3880+i+k):0;
 }
 reduce64(v,hist,sel);if(t<64)scratch[b*64+t]=sel[t];
 cooperative_groups::this_grid().sync();if(seg)return;
 U z[4];
 #pragma unroll
 for(int j=0;j<4;j++)z[j]=scratch[r*1024+j*256+t];
 reduce64(z,hist,sel);
 if(t<64){U a=sel[t];int rank=0;
  #pragma unroll 8
  for(int j=0;j<64;j++)rank+=sel[j]>a;
  ids[r*64+rank]=65535-(a&65535);}
}
__device__ __forceinline__ U fkey(U x){return (x&0x7fffffff)>0x7f800000?0u:x^((x>>31)?~0u:0x80000000u);}
// Sort two keys per lane by FP32 total key then input slot, never by token id.
template<bool Local> __device__ __forceinline__ void rank16(const volatile float* score,const L*ids,const uint2*recv,int r,int start,uint2*wire,L*out,float*val){
 int l=threadIdx.x%32;U raw[2],k[2];
 #pragma unroll
 for(int j=0;j<2;j++){int pos=32*j+l,i=Local?r*64+pos:(pos/16*7+r)*16+pos%16;raw[j]=Local?__float_as_uint(score[i]):recv[i].x;k[j]=fkey(raw[j]);}
 int rank[2]={};
 #pragma unroll 4
 for(int i=0;i<64;i++){
  U q=__shfl_sync(~0u,i<32?k[0]:k[1],i%32);
  #pragma unroll
  for(int j=0;j<2;j++)rank[j]+=(q>k[j])||(q==k[j]&&i<l+32*j);
 }
 #pragma unroll
 for(int j=0;j<2;j++)if(rank[j]<16){int pos=r*16+rank[j],slot=l+j*32,i=Local?r*64+slot:(slot/16*7+r)*16+slot%16;
  if constexpr(Local)wire[pos]=make_uint2(raw[j],U(ids[i])+start);
  else{out[pos]=recv[i].y;val[pos]=__uint_as_float(raw[j]);}}
}
__global__ void refine(const uint4*x,const uint4*w,const L*ids,float*s,U*cnt,uint2*wire,int start){
 int b=blockIdx.x,t=threadIdx.x,r=b/64;uint4 a=__ldg(x+r*256+t),d=__ldg(w+ids[b]*256+t);
 float p[4];
 #pragma unroll
 for(int j=0;j<4;j++){
  const half* u=(half*)&a+2*j;const half* v=(half*)&d+2*j;
  p[j]=__fmaf_rn(float(u[0]),float(v[0]),__fmul_rn(float(u[1]),float(v[1])));
 }
 float q=(p[0]+p[1])+(p[2]+p[3]);
 #pragma unroll
 for(int k=16;k;k/=2)q=__fadd_rn(q,__shfl_xor_sync(~0u,q,k));
 __shared__ float z[8];if(!(t&31))z[t/32]=q;__syncthreads();
 if(t<32){int win=0;if(!t){((volatile float*)s)[b]=((z[0]+z[1])+(z[2]+z[3]))+((z[4]+z[5])+(z[6]+z[7]));
   __threadfence();win=atomicInc(cnt+r,63)==63;}
  if(__shfl_sync(~0u,win,0)){__threadfence();rank16<true>(s,ids,nullptr,r,start,wire,nullptr,nullptr);}}
}
__global__ void finish(const uint2*recv,L*out,float*v){rank16<false>(nullptr,nullptr,recv,blockIdx.x,0,nullptr,out,v);}
extern "C" int compact64(ushort*x,U*scratch,L*ids,cudaStream_t st){void*p[]={&x,&scratch,&ids};return cudaLaunchCooperativeKernel((void*)compact,112,256,p,0,st);}
extern "C" int local16(uint4*x,uint4*w,L*ids,float*s,U*cnt,uint2*wire,int start,cudaStream_t st){refine<<<448,256,0,st>>>(x,w,ids,s,cnt,wire,start);return cudaGetLastError();}
extern "C" int global16(uint2*recv,L*out,float*v,cudaStream_t st){finish<<<7,32,0,st>>>(recv,out,v);return cudaGetLastError();}

__global__ void finish_anchor(const uint2*recv,L*out,float*v,const int*input,int*anchor){
 if(!blockIdx.x&&!threadIdx.x)*anchor=*input;
 rank16<false>(nullptr,nullptr,recv,blockIdx.x,0,nullptr,out,v);
}
extern "C" int global_anchor(uint2*recv,L*out,float*v,int*input,int*anchor,cudaStream_t st){finish_anchor<<<7,32,0,st>>>(recv,out,v,input,anchor);return cudaGetLastError();}

