// SPDX-License-Identifier: Apache-2.0
#include "frag.cuh"
namespace w12 {
using U=unsigned;
using B=unsigned char;
#define DEV __device__ __forceinline__
DEV half raw(U s){return __ushort_as_half(((s&127)<<7)|((s&128)<<8));}
DEV half2 dup(half x){return __halves2half2(x,x);}
DEV void product(float *c,uint4 a,const half2 *b){
 const U *p=(const U*)b;
 SKINNY_MMA_8N8K4(c,a.x,a.y,p[0],p[1]);
 SKINNY_MMA_8N8K4(c,a.z,a.w,p[2],p[3]);
}
DEV float silu(float g,float u,float lim){
 if(lim>0){g=fminf(g,lim);u=fmaxf(-lim,fminf(u,lim));}
 float z=__fmul_rn(g,-1.4426950216293334961f),v;
 asm("ex2.approx.f32 %0,%1;":"=f"(v):"f"(z));
 return __fmul_rn(__fdiv_rn(g,__fadd_rn(1.f,v)),u);
}
// One warp per 32 output columns. A and epilogue alias only after a CTA barrier.
template<int M,bool Gate>
DEV void store(half *sm,half *out,int n,int stride,int col,float (&c)[M/8][Gate?2:1][8],float lim){
 int t=threadIdx.x,l=t%32,w=t/32;
 __syncthreads();
 #pragma unroll
 for(int i=0;i<M/8;i++){
  #pragma unroll
  for(int j=0;j<8;j+=2){
   int r=i*8+(l&1)+(l>>4)*4+(j&2),d=w*32+((l>>2)&3)*8+(l&2)+(j&4);
   float a=c[i][0][j],b=c[i][0][j+1];
   if constexpr(Gate){a=silu(a,c[i][1][j],lim);b=silu(b,c[i][1][j+1],lim);}
   *(half2*)(sm+r*136+d)=__floats2half2_rn(a,b);
  }
 }
 __syncthreads();
 #pragma unroll
 for(int i=0;i<M;i+=8){int r=i+t/16,d=t%16*8;
  if(r<n)*(uint4*)(out+r*stride+col+d)=*(uint4*)(sm+r*136+d);
 }
}
#define META const int *ex,const int *start,const int *cnt,const int *nt
#ifdef GATE12
// Same 32-row x K32 staging layout even for R=16; never instantiate W3 M16/K64.
template<int R>
DEV void gate_body(const uint4 *q,const U *s,const float *g,int gs,const half *x,
                   half *out,const int *tok,int base,int n,int e,float lim,uint4 *buf){
 constexpr int M=32;
 int t=threadIdx.x,l=t%32,w=t/32;
 int bn=e*4+w,ar=(l&3)+(l>>4)*4;

 constexpr int V=128/M, G=V/2;
 int r=t/V, k=t%V;
 int token=r<n?tok[base+r]:0;
 int ix=token*256+k;
 half2 gm=__floats2half2_rn(g[e*gs]*16384.f,g[e*gs+gs-1]*16384.f);
 float c[R/8][2][8]={};
 static_assert(M*(M==16?18:17)>=2*M*(V+1));
 uint4 next=r<n?__ldg((const uint4*)x+ix):make_uint4(0,0,0,0);
 // Ping-pong stages. Next write uses a different stage until all warps crossed the barrier.
 #pragma unroll 1
 for(int b=0;b<128/G;b++){
  uint4 *a=buf+(b&1)*M*(V+1);
  a[r*(V+1)+k]=next;
  if(r<n && b+1<128/G){ int ai; asm volatile("add.s32 %0,%1,%2;":"=r"(ai):"r"(ix),"r"((b+1)*V)); next=__ldg((const uint4*)x+ai); }
  __syncthreads();
  #pragma unroll
  for(int j=0;j<G;j++){
   int h=b*G+j;
   uint4 z=__ldg(q+(bn*128+h)*32+l);
   U sc=__ldg(s+(bn*64+h/2)*32+l)>>((j&1)*16);
   half2 pair=__hmul2(__hmul2(__halves2half2(raw(sc),raw(sc>>8)),dup(__float2half(256.f))),gm);
   #pragma unroll
   for(int m=0;m<2;m++){
    half2 bg[4],bu[4];
    dequant8_tm(m?z.y:z.x,dup(__low2half(pair)),bg);
    dequant8_tm(m?z.w:z.z,dup(__high2half(pair)),bu);
    #pragma unroll
    for(int i=0;i<R/8;i++){
     uint4 av=a[(ar+i*8)*(V+1)+j*2+m];
     product(c[i][0],av,bg);product(c[i][1],av,bu);
    }
   }
  }
 }
 store<R,true>((half*)buf,out+base*128,n,128,0,c,lim);
}

template<bool Band>
__global__ void gate32(const uint4 *q,const U *s,const float *g,int gs,const half *x,half *out,const int *tok,META,float lim){
 // Permute within eight 64-row tiles, retaining expert neighbourhood.
 int ix=blockIdx.x;
 if constexpr(Band) ix=(ix&~15)+((ix&7)*2)+((ix>>3)&1);
 int tile=ix>>1,off=(ix&1)*32;
 if(tile>=*nt)return;
 int n=min(32,cnt[tile]-off);if(n<=0)return;
 __shared__ uint4 buf[544];
 int base=start[tile]+off,e=ex[tile];
 if(n<=16)gate_body<16>(q,s,g,gs,x,out,tok,base,n,e,lim,buf);
 else gate_body<32>(q,s,g,gs,x,out,tok,base,n,e,lim,buf);
}
extern "C" int gate12(int mode,int tiles,const uint4*q,const U*s,const float*g,int gs,const half*x,half*out,const int*tok,META,float lim,cudaStream_t stream){
 if(mode==1)gate32<false><<<tiles*2,128,0,stream>>>(q,s,g,gs,x,out,tok,ex,start,cnt,nt,lim);
 else gate32<true><<<((tiles+7)/8)*16,128,0,stream>>>(q,s,g,gs,x,out,tok,ex,start,cnt,nt,lim);
 return cudaGetLastError();
}
#else
template<int R>
DEV void down_body(const uint2 *q,const B *s,const float *g,const half *x,half *out,
                   int e,int base,int n,int slice,int width,int panel,uint4 *buf){
 int t=threadIdx.x,l=t&31,w=t>>5,ar=(l&3)+(l>>4)*4;
 int bn=e*64+(slice+panel)*4+w;
 #pragma unroll
 for(int i=0;i<R;i+=8){
  int r=i+t/16;buf[r*17+t%16]=r<n?__ldg((const uint4*)(x+(base+r)*128)+t%16):make_uint4(0,0,0,0);
 }
 half2 gm=dup(__float2half_rn(g[e]*16384.f));float acc[R/8][1][8]={};
 __syncthreads();
 #pragma unroll 2
 for(int h=0;h<8;h++){
  int id=(bn*8+h)*32+l;
  uint2 z=__ldg(q+id);
  half2 sc=__hmul2(__hmul2(dup(raw(__ldg(s+id))),dup(__float2half(256.f))),gm);
  #pragma unroll
  for(int m=0;m<2;m++){
   half2 b[4];dequant8_tm(m?z.y:z.x,sc,b);
   #pragma unroll
   for(int i=0;i<R/8;i++)product(acc[i][0],buf[(ar+i*8)*17+h*2+m],b);
  }
 }
 store<R,false>((half*)buf,out+base*width,n,width,panel*128,acc,0);
}
template<int Band> __global__ void band(const uint2 *q,const B *s,const float *g,const half *x,half *out,META,int slice,int width){
 int ix=blockIdx.y*Band+blockIdx.x%Band,panel=blockIdx.x/Band;
 int tile=ix/2,off=(ix&1)*32;
 if(tile>=*nt)return;
 int n=min(32,cnt[tile]-off);if(n<=0)return;
 __shared__ uint4 buf[544];
 int base=start[tile]+off,e=ex[tile];
 if(n<=16)down_body<16>(q,s,g,x,out,e,base,n,slice,width,panel,buf);
 else down_body<32>(q,s,g,x,out,e,base,n,slice,width,panel,buf);
}

extern "C" int down12(int band_size,int tiles,const uint2*q,const B*s,const float*g,const half*x,half*out,META,int slice,int width,cudaStream_t stream){
 #define GO(N) case N: band<N><<<dim3(N*(width/128),(tiles*2+N-1)/N),128,0,stream>>>(q,s,g,x,out,ex,start,cnt,nt,slice,width);break
 switch(band_size){GO(16);GO(24);GO(32);GO(48);GO(64);default:return cudaErrorInvalidValue;}
 #undef GO
 return cudaGetLastError();
}
#endif
} // namespace w12
