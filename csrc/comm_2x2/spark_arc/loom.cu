// Full-precision HC step. One stream, one invocation at a time per V100.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
struct alignas(16) Workspace {
  uint4 reduced[8*256],normalized[8*1024];
  float partial[22*8*272];
  uint4 low[8*32];
};
struct Args {
  const uint4 *a,*residual;
  const half *inj;
  const uint4 *scale,*down,*up;
  uint4 *hidden;
  half *block,*next_inj;
  Workspace *tmp;
  int scale_stride,inj_stride;
};
#include "pinned.cuh"
namespace twin {
using namespace tagwire;
// AR2X2_HC_FUSE=0. These bytes are reserved by the handle for HC-only
// transport. A single ordered stream per handle. No epoch shared with AR.
struct alignas(256) Inbox {
  U64 down[2][512],up[2][Plane];
  unsigned seq[160];
};
static_assert(sizeof(Inbox)<=HC_SLOTS*HC_UP_SLOT_BYTES);
struct Peers {Inbox *mine,*theirs; int side;};
struct Work {float sums[22][8][272]; uint4 low[8][32];};
struct Args {
  const uint4 *x,*down,*up;
  half *y,*gate;
  Workspace *work;
  Peers p;
};
__device__ __forceinline__ unsigned ticket(Inbox* mail,int channel) {
  unsigned seq=0;
  if(!(threadIdx.x&31))seq=++mail->seq[channel];
  return __shfl_sync(0xffffffffu,seq,0);
}

// The original gate combines the 4 streams in strictly ascending order.
// Only the final quad pair owns valid output, eight halves per owner lane.
template<bool Transpose>
__device__ __forceinline__ uint4 mix(float (&d)[8],const half *x,int col) {
  int lane=threadIdx.x;
  uint4 v;
#pragma unroll
  for(int e=0;e<8;e+=2){
    int row=(e&2)|((lane&16)>>2)|(lane&1);
    unsigned bits;
    asm volatile("ld.global.cg.u32 %0,[%1];":"=r"(bits):"l"(x+(Transpose ? col*8+8*row : 8192*row+col)+(lane&2)+(e&4)):"memory");
    const float2 h=__half22float2(*reinterpret_cast<half2*>(&bits));
    float s0=sigmoid_h(d[e]),s1=sigmoid_h(d[e+1]);
    float t0=0.f,t1=0.f;
#pragma unroll
    for(int g=0;g<4;g++){
      if(g){t0=__shfl_up_sync(0xffffffffu,t0,4);t1=__shfl_up_sync(0xffffffffu,t1,4);}
      t0=__fmaf_rn(s0,h.x,t0);t1=__fmaf_rn(s1,h.y,t1);
    }
    reinterpret_cast<half2*>(&v)[e/2]=__floats2half2_rn(.25f*t0,.25f*t1);
  }
  return v;
}
__device__ __forceinline__ void save(half* y,int col,uint4 data){
  int lane=threadIdx.x;
#pragma unroll
  for(int k=0;k<4;k++){
    int row=((k&1)*2)|((lane&16)>>2)|(lane&1);
    int c=col+(lane&2)+((k&2)*2);
    *reinterpret_cast<unsigned*>(y+2048*row+c)=reinterpret_cast<unsigned*>(&data)[k];
  }
}

template<bool Transpose>
__device__ __forceinline__ void exchange(Args a,float (&d)[8],int id,int lane,
      int group,int r,int start,int col,unsigned slot,unsigned tag){
  uint4 packet=mix<Transpose>(d,(const half*)a.x,col);
  if(group==3) {
    int i=id*8+r;
    publish(a.p.theirs->up[slot]+i,packet,tag);
    save(a.y,start,packet);
    save(a.y,start^1024,arrive(a.p.mine->up[slot]+i,tag));
  }
}

}
namespace spark {
constexpr int Norm=17, Down=Norm+32, Fold=Down+99, Up=Fold+34, End=Up+128;
__device__ unsigned stamp[Up+64];
__device__ __forceinline__ unsigned peek(const unsigned* p){
  unsigned v;
  asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];":"=r"(v):"l"(p):"memory");
  return v;
}
template<bool Acquire>
__device__ __forceinline__ void wait(const unsigned *p,int n,unsigned value){
  // All consumers use the same barrier for both warps. Readiness is
  // transferred by one acquire fence per matching lane, then via the CTA.
  int i=threadIdx.x;
  if(i<n){
    if constexpr(Acquire){
      unsigned v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0,[%1];":"=r"(v):"l"(p+i):"memory");
      }while(v!=value);
    }else{
      while(peek(p+i)!=value){}
      asm volatile("fence.acq_rel.gpu;":::"memory");
    }
  }
  __syncthreads();
}
__device__ __forceinline__ void send(int c,unsigned token){
  __syncthreads();
  if(threadIdx.x==0)asm volatile("st.release.gpu.global.u32 [%0],%1;"::"l"(stamp+c),"r"(token):"memory");
}
template<int Probe,bool Transpose>
__device__ __forceinline__ void rms(const Args& a,int index,unsigned token,tagwire::Endpoints m){
  int row=index%8,g=index/8,t=threadIdx.x;
  uint4 w[8];
#pragma unroll
  for(int i=0;i<4;i++){
    w[i]=read4(a.residual+(row*4+g)*256+t+64*i);
    w[4+i]=read4(a.scale+g*a.scale_stride+t+64*i);
  }
  combine<Probe,Transpose>(a,row*4+g,w,injection(a.inj[row*a.inj_stride+g]),token,m);
}

// Double buffer fragments of the dynamic input *after* the producer has
// published the RMS groups. The complete W panel was fetched during AR.
template<int Base,int Len,int Pad,int Pipe,int Stride>
__device__ __forceinline__ void panel(float (&d)[8],const uint4* x,uint4 (*head)[64],uint4 (&w)[48]){
  uint4 v[Pipe];
#pragma unroll
  for(int i=0;i<Pipe;i++)v[i]=small_push_load(x+(Base+i)*Stride);
#pragma unroll
  for(int i=0;i<Len;i++){
    uint4 a=v[i%Pipe];
    if(i+Pipe<Len)v[i%Pipe]=small_push_load(x+(Base+i+Pipe)*Stride);
    uint4 b=(Base+i<Pad)?head[Base+i][threadIdx.x]:w[Base+i];
    step(d,a,b);
  }
}

template<int Pad,int Pipe,bool Transpose,int Mask>
__device__ __forceinline__ void project(const Args& a,int id,unsigned token,uint4 (*head)[64]){
  int t=threadIdx.x,lane=t&31,g=(lane>>2)&3,r=(lane&3)|((lane&16)>>2);
  int z0=(id%11)*2,z=z0+(t>>5),n=(id/11)*32+g*8;
  const uint4* b=a.down+((n<272?n:0)+r)*1024+z*48;
  uint4 w[48];
#pragma unroll
  for(int i=0;i<16;i++){
    if(i<Pad)head[i][t]=read4(b+i);
    else w[i]=read4(b+i);
  }
  if(z!=21){
#pragma unroll
    for(int i=16;i<48;i++){
      if(i<Pad)head[i][t]=read4(b+i);
      else w[i]=read4(b+i);
    }
  }
  int first=z0*48/256,last=min(3,((z0+2)*48-1)/256);
  wait<(Mask&1)!=0>(stamp+Norm+first*8,(1+last-first)*8,token);
  const uint4* x=a.tmp->normalized+(Transpose ? z*48*8+r : r*1024+z*48);
  float d[8]={};
  panel<0,16,Pad,Pipe,Transpose?8:1>(d,x,head,w);
  if(z!=21)panel<16,32,Pad,Pipe,Transpose?8:1>(d,x,head,w);
  if(n<272){
#pragma unroll
    for(int e=0;e<8;e+=2){
      int row=(e&2)|((lane&16)>>2)|(lane&1),col=n+(lane&2)+(e&4);
      *reinterpret_cast<float2*>(a.tmp->partial+(z*8+row)*272+col)=make_float2(d[e],d[e+1]);
    }
  }
}

template<int Delay,bool Transpose,int Depth,int Mask,int N>
__device__ __forceinline__ void paired_up(const Args& a,twin::Peers peers,int tile,unsigned token){
  int lane=threadIdx.x&31,group=(lane>>2)&3,r=(lane&3)|((lane&16)>>2);
  int id=2*tile+(threadIdx.x>>5),start=id*8+peers.side*1024,col=start+group*2048;
  unsigned seq=twin::ticket(peers.mine,32+id),slot=seq&1,tag=(seq+0xff00u)&65535u;
  uint4 u[32];
#pragma unroll
  for(int k=0;k<32;k++)u[k]=read4(a.up+(col+r)*32+k);
  // In-band publication replaces the fold->UP fence for LOW only.
  // Mix also reads normalized, so explicitly acquire all 32 RMS stamps.
  if constexpr(N)wait<(Mask&4)!=0>(stamp+Norm,32,token);
  if constexpr(Delay==1){
    if(!threadIdx.x)while(peek(stamp+Fold+(tile%32))!=token){}
    __syncthreads();
  }
  float d[8]={};
  if constexpr(N){
    burst<N>(d,u,token,lane);
  }else{
  wait<(Mask&4)!=0>(stamp+Fold,32,token);
  uint4 v[Depth];
#pragma unroll
  for(int k=0;k<Depth;k++)v[k]=small_push_load(a.tmp->low+k*8+r);
#pragma unroll
  for(int k=0;k<32;k++){
    uint4 x=v[k%Depth];
    if(k+Depth<32)v[k%Depth]=small_push_load(a.tmp->low+(k+Depth)*8+r);
    step(d,x,u[k]);
  }
  }
  twin::Args peer{a.tmp->normalized,a.down,a.up,a.block,a.next_inj,a.tmp,peers};
  twin::exchange<Transpose>(peer,d,id,lane,group,r,start,col,slot,tag);
}

template<int Mask,int N,int Probe=1,int D=4,int U=2,bool Transpose=true,int Pipe=8,int Depth=16,int Delay=1,int Pad=20>
__global__ __launch_bounds__(64,4) void arc(Args a,tagwire::Endpoints m,twin::Peers peers){
  __shared__ uint4 head[Pad][64];
  int c=blockIdx.x,t=threadIdx.x;
  unsigned token=peek(stamp+c)+1;
  if(c<Norm){
    tagwire::stripe<D,U,Probe>(token,a.a,a.tmp->reduced,m);
    __syncthreads(); // both warps must have consumed stamp[c] before its renewal
    if(!t)stamp[c]=token;
  }else if(c<Down){
    rms<Probe,Transpose>(a,c-Norm,token,m);
    send(c,token);
  }else if(c<Fold){
    tagwire::start<D>(token,c-Down,m.half);
    project<Pad,Pipe,Transpose,Mask>(a,c-Down,token,head);
    send(c,token);
  }else if(c<Up){
    int id=c-Fold;
    wait<(Mask&2)!=0>(stamp+Down+id/4*11,11,token);
    finish<(N!=0)>(a.tmp,a.next_inj,(t/8)*272+id*8+(t&7),token);
    if constexpr(N){
      // This is just the scout; every consumer verifies every low word.
      if(!t)asm volatile("st.relaxed.gpu.global.u32 [%0],%1;"::"l"(stamp+c),"r"(token):"memory");
    }else send(c,token);
  }else{
    tagwire::start<U>(token,c-Up,m.half);
    paired_up<Delay,Transpose,Depth,Mask,N>(a,peers,c-Up,token);
    if(!t)stamp[c]=token;
  }
}
}
extern "C" int size_spark(){return sizeof(Workspace);}
static auto fused(int mode){
  using namespace spark;
  switch(mode){
    case 1:return arc<1,0>;
    case 2:return arc<2,0>;
    case 3:return arc<4,0>;
    case 4:return arc<7,0>;
    case 5:return arc<0,16>;
    case 6:return arc<7,16>;
    case 7:return arc<7,32>;
  }
  return arc<0,32>;
}
extern "C" int seats(int mode){
  int n=0;
  auto err=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,fused(mode),64,0);
  return err==cudaSuccess?n:-int(err);
}
extern "C" int execute(int mode,Handle2x2* h,void** buf,int stride,cudaStream_t stream){
  Args a{(uint4*)buf[0],(uint4*)buf[1],(half*)buf[2],(uint4*)buf[3],(uint4*)buf[4],(uint4*)buf[5],
         (uint4*)buf[6],(half*)buf[7],(half*)buf[8],(Workspace*)buf[9],256,stride};
  auto m=tagwire::endpoints(h,2);
  auto off=h->dL.hc_up_buf_off;
  twin::Peers peers{(twin::Inbox*)(h->dev_self+off),(twin::Inbox*)(h->dev_peer+off),h->half_id};
  void* args[]={&a,&m,&peers};
  return cudaLaunchCooperativeKernel((const void*)fused(mode),dim3(246),dim3(64),args,0,stream);
}
