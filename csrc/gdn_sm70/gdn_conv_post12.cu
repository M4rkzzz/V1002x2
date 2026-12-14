// SPDX-License-Identifier: Apache-2.0
// Production Volta sm_70 fused causal_conv1d + post_conv_prep (T=16, width=4, no bias, SiLU).
// Bit-exact against 1Cat-vLLM Triton _causal_conv1d_fwd_kernel + _fused_post_conv_kernel.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <string.h>
namespace conv12 {
#define D __device__ __forceinline__
D float mul(float a,float b){float y;asm("mul.rn.f32 %0,%1,%2;":"=f"(y):"f"(a),"f"(b));return y;}
D float add(float a,float b){return __fadd_rn(a,b);}
D float ex(float x){float y;float z=mul(x,0x1.715476p+0f);asm("ex2.approx.f32 %0,%1;":"=f"(y):"f"(z));return y;}
D float root(float x){float y;asm("sqrt.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
D float divf(float a,float b){float y;asm("div.full.f32 %0,%1,%2;":"=f"(y):"f"(a),"f"(b));return y;}
D float prod(half a,half b){return __half2float(__hmul_rn(a,b));}
struct __align__(16) Vec {half h[8];};
D Vec load(const half *p){
 uint4 u;asm("ld.global.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(u.x),"=r"(u.y),"=r"(u.z),"=r"(u.w):"l"(p));
 Vec z;memcpy(&z,&u,16);return z;
}
D void put(half *p,Vec v){
 uint4 u;memcpy(&u,&v,16);
 asm volatile("st.global.v4.u32 [%0],{%1,%2,%3,%4};"::"l"(p),"r"(u.x),"r"(u.y),"r"(u.z),"r"(u.w):"memory");
}
struct Args {
 const half *x,*w,*a,*b;const float *alog;const half *bias;
 half *state,*q,*k,*v;float *g,*beta;
 const int *slot;const bool *initial;
 int n,sx,sa,sb,ss,sc,st;float eps;
 half *trace;
};
template<bool QK> D void strip(Args p,int head){
 int lane=threadIdx.x&15, t0=blockIdx.x*128+(threadIdx.x>>4)*16;
 int ch=head*128+lane*8;
 const half *x=p.x+ch;
 Vec h0,h1,h2,weight[4];
 #pragma unroll
 for(int j=0;j<8;j++){
  #pragma unroll
  for(int i=0;i<4;i++)weight[i].h[j]=p.w[4*(ch+j)+i];
 }
 if(t0){h0=load(x+(t0-3)*p.sx);h1=load(x+(t0-2)*p.sx);h2=load(x+(t0-1)*p.sx);}
 else {
  int sl=*p.slot;
  bool init=(sl>=0)&&(*p.initial);
  half *st=(sl>=0)?(p.state+sl*p.ss+ch*p.sc):nullptr;
  #pragma unroll
  for(int j=0;j<8;j++){
   half *z=st?(st+j*p.sc):nullptr;
   h0.h[j]=init?z[0]:__float2half(0.f);
   h1.h[j]=init?z[p.st]:__float2half(0.f);
   h2.h[j]=init?z[2*p.st]:__float2half(0.f);
   if(z){
    #pragma unroll
    for(int i=0;i<3;i++)z[i*p.st]=x[(p.n-3+i)*p.sx+j];
   }
  }
 }
 half *dst=QK?(head<4?p.q:p.k):p.v;
 int stride=QK?512:1024, off=QK?ch%512:ch-1024;
 #pragma unroll 1
 for(int dt=0;dt<16;dt++){
  int t=t0+dt;Vec h3=load(x+t*p.sx),v;
  #pragma unroll
  for(int j=0;j<8;j++){
   float r=add(0.f,prod(h0.h[j],weight[0].h[j]));
   r=add(r,prod(h1.h[j],weight[1].h[j]));r=add(r,prod(h2.h[j],weight[2].h[j]));r=add(r,prod(h3.h[j],weight[3].h[j]));
   float den=add(1.f,ex(-r));
   v.h[j]=__float2half_rn(divf(r,den));
  }
  h0=h1;h1=h2;h2=h3;
  if(p.trace)put(p.trace+t*2048+ch,v);
  if constexpr(QK){
   float vf[8];
   #pragma unroll
   for(int j=0;j<8;j++)vf[j]=__half2float(v.h[j]);
   float s=mul(vf[1],vf[1]);
   s=__fmaf_rn(vf[0],vf[0],s);
   #pragma unroll
   for(int j=2;j<8;j++)s=__fmaf_rn(vf[j],vf[j],s);
   #pragma unroll
   for(int d=8;d;d>>=1)s=add(s,__shfl_xor_sync(0xffffffffu,s,d,16));
   float inv=divf(1.f,root(add(s,p.eps)));
   #pragma unroll
   for(int j=0;j<8;j++)v.h[j]=__float2half_rn(mul(inv,vf[j]));
  }
  put(dst+t*stride+off,v);
 }
 if constexpr(!QK){
  int t=t0+lane,h=head-8;
  float dt=add(__half2float(p.bias[h]),__half2float(p.a[t*p.sa+h]));
  float sp=dt>20.f?dt:(dt>0.f?add(dt,logf(add(1.f,ex(-dt)))):logf(add(1.f,ex(dt))));
  p.g[t*8+h]=mul(-ex(p.alog[h]),sp);
  p.beta[t*8+h]=divf(1.f,add(1.f,ex(-__half2float(p.b[t*p.sb+h]))));
 }
}
__global__ void t16(Args p){int h=blockIdx.y;if(h<8)strip<true>(p,h);else strip<false>(p,h);}
extern "C" int gdn12(const Args *p,cudaStream_t stream){
 t16<<<dim3(p->n/128,16),128,0,stream>>>(*p);return cudaGetLastError();
}
}
