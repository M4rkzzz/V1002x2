#include <cuda_fp16.h>
using U=unsigned;
namespace b6 {
__global__ void norms(const uint4*x,float2*out){
 int r=blockIdx.x,t=threadIdx.x;uint4 v=__ldg(x+r*256+t);half *h=(half*)&v;float a=0,b=0;int bad=0;
 #pragma unroll
 for(int i=0;i<8;i+=2){float p=float(h[i]),q=float(h[i+1]);a=__fadd_rn(a,__fmaf_rn(p,p,__fmul_rn(q,q)));
  if(fabsf(p)<0x1p-14f)b=__fmaf_rn(p,p,b);if(fabsf(q)<0x1p-14f)b=__fmaf_rn(q,q,b);bad|=!isfinite(p)||!isfinite(q);}
 #pragma unroll
 for(int k=16;k;k/=2){a=__fadd_rn(a,__shfl_xor_sync(~0u,a,k));b=__fadd_rn(b,__shfl_xor_sync(~0u,b,k));bad|=__shfl_xor_sync(~0u,bad,k);}
 __shared__ float aa[8],bb[8];__shared__ int zz[8];if(!(t&31)){aa[t/32]=a;bb[t/32]=b;zz[t/32]=bad;}__syncthreads();
 if(!t){a=b=0;bad=0;
 #pragma unroll
 for(int i=0;i<8;i++){a=__fadd_rn(a,aa[i]);b=__fadd_rn(b,bb[i]);bad|=zz[i];}
 out[r]=bad?make_float2(INFINITY,INFINITY):make_float2(__fsqrt_rn(a)*1.0009765625f,__fsqrt_rn(b)*1.0009765625f);}
}
__device__ __forceinline__ U key(float c,float2 f,float2 n,int id){
 float e=__fmaf_rn(n.x,f.x,__fmul_rn(n.y,f.y));e=__fmaf_rn(fabsf(c),0x1p-10f,e);
 e=__fmul_rn(__fadd_rn(e,0x1p-24f),1.000003814697265625f);
 U h=__half_as_ushort(__float2half_rn(__fadd_rn(c,e)));
 if(!isfinite(c)||!isfinite(e))h=0x7c00;
 else if(!(h&32767))h=1;else if(h!=0x7c00)h=(h&32768)?h-1:h+1;
 if(!(h&32767))h=0;
 return ((h^((h&32768)?65535u:32768u))<<16)|(65535-id);
}
// 31 slices of 2048. Unique low 16 bits preserve the original tie order.
template<bool Merge> __global__ void select32(const uint4*coarse,const float2*cf,const float2*n,U*tmp,int*ids){
 constexpr int N=Merge?4:8;int t=threadIdx.x,r=blockIdx.y,b=blockIdx.x;U z[N];
 if constexpr(Merge){
 #pragma unroll
 for(int j=0;j<4;j++){int k=j*256+t;z[j]=k<992?tmp[r*992+k]:0;}
 }else{int i=b*2048+t*8;uint4 v={};if(i<62080)v=__ldg(coarse+r*7760+i/8);float2 norm=n[r];
 #pragma unroll
 for(int j=0;j<8;j++)z[j]=i<62080?key(float(((half*)&v)[j]),__ldg(cf+i+j),norm,i+j):0;}
 __shared__ U hist[256],sel[32];U mask=0,prefix=0;int need=32;
 #pragma unroll 1
 for(int sh=24;sh>=0;sh-=8){hist[t]=0;__syncthreads();
 #pragma unroll
 for(int j=0;j<N;j++){
  U d=(z[j]>>sh)&255,active=__ballot_sync(~0u,(z[j]&mask)==prefix);
  if(active&(1u<<(t&31))){U eq=__match_any_sync(active,d);if((t&31)==__ffs(eq)-1)atomicAdd(hist+d,__popc(eq));}}
 __syncthreads();U c=hist[255-t],v=c;
 #pragma unroll
 for(int i=1;i<32;i*=2){U p=__shfl_up_sync(~0u,v,i);if((t&31)>=i)v+=p;}
 if(t%32==31)sel[t/32]=v;__syncthreads();
 #pragma unroll
 for(int i=0;i<7;i++)if(t/32>i)v+=sel[i];
 if(v>=need&&v-c<need){sel[8]=255-t;sel[9]=need-(v-c);}__syncthreads();
 prefix|=sel[8]<<sh;need=sel[9];mask|=255u<<sh;__syncthreads();}
 if(!t)hist[0]=0;__syncthreads();
 #pragma unroll
 for(int j=0;j<N;j++)if(z[j]>=prefix)sel[atomicAdd(hist,1u)]=z[j];__syncthreads();
 if(t<32){U a=sel[t];if constexpr(Merge){int k=0;
 #pragma unroll
 for(int j=0;j<32;j++)k+=sel[j]>a;ids[r*32+k]=65535-(a&65535);}
 else tmp[(r*31+b)*32+t]=a;}
}
// One independent score per warp/CTA. Never add partial-K scores.
__device__ __forceinline__ void mma(float*d,U x,U y,U a,U b){
 asm("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
 :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]):"r"(x),"r"(y),"r"(a),"r"(b));}
__global__ void scores(const uint4*x,const uint4*w,const int*ids,half*out){
 int t=threadIdx.x,i=blockIdx.x,r=i/32,id=ids[i];__shared__ uint4 sx[256],sw[256];
 #pragma unroll
 for(int j=0;j<256;j+=32){sx[j+t]=__ldg(x+r*256+j+t);sw[j+t]=__ldcs(w+id*256+j+t);}__syncwarp();float d[8]={};
 #pragma unroll 8
 for(int j=0;j<256;j++){uint4 a=sx[j],b=sw[j];mma(d,a.x,a.y,b.x,b.y);mma(d,a.z,a.w,b.z,b.w);}
 if(!t)out[i]=__float2half_rn(d[0]);
}
extern "C" int upper32(uint4*x,uint4*c,float2*f,float2*n,U*tmp,int*ids,cudaStream_t s){norms<<<8,256,0,s>>>(x,n);select32<false><<<dim3(31,8),256,0,s>>>(c,f,n,tmp,ids);select32<true><<<dim3(1,8),256,0,s>>>(c,f,n,tmp,ids);return cudaGetLastError();}
extern "C" int score32(uint4*x,uint4*w,int*ids,half*y,cudaStream_t s){scores<<<256,32,0,s>>>(x,w,ids,y);return cudaGetLastError();}
}
