#include "abi.cuh"
namespace current {
using namespace tagwire;
struct Args {
  const uint4 *x;
  const half *delta;
  const uint4 *base;
  const void *res;
  const uint4 *weight;
  const float *scales;
  uint4 *norm;
  float4 *state;
  const uint4 *ahead;
};

// No fast math: preserve the two separate FP16 roundings of the 2+2 tree.
template<bool Native>
__device__ __forceinline__ uint4 add(uint4 a,uint4 b) {
  if constexpr(!Native) return add_fp16_u4(a,b);
  else {
  uint4 c;
  #pragma unroll
  for(int j=0;j<4;++j) reinterpret_cast<half2*>(&c)[j]=__hadd2(
        reinterpret_cast<half2*>(&a)[j],reinterpret_cast<half2*>(&b)[j]);
  return c;
  }
}

// Channel indices 0/1. Channel 0 take+give: actual NV6 transfers; 1 give:
// local owner's mirror. No alias with Arc (2) or standalone tagwire (4).
// 34 warps, exactly 2*1088 aligned 64-bit words per host direction.
template<bool Native,int Policy>
__device__ __forceinline__ void transport(Endpoints m,const uint4* x,int warp,unsigned seq){
  int lane=threadIdx.x&31,i=31*warp+lane,wire=32*warp+lane;
  bool active=lane<31 && i<Width;
  unsigned slot=seq&1,tag=(seq+0xff00u)&65535u;
  uint4 part={};
  if(active){
    uint4 a=x[m.half*Width+i],b=x[(1-m.half)*Width+i];
    publish(m.pair->take[slot]+i,b,tag);
    part=add<Native>(a,arrive(m.self->take[slot]+i,tag));
  }
  const U64 sign=U64(1)<<63,phase=U64(((seq+1u)>>1)&1)<<63;
  unsigned sy=__ballot_sync(0xffffffffu,part.y>>31);
  unsigned sw=__ballot_sync(0xffffffffu,part.w>>31);
  U64 lo=(U64(part.y&0x7fffffffu)<<32)|part.x;
  U64 hi=(U64(part.w&0x7fffffffu)<<32)|part.z;
  if(lane==31){lo=sy;hi=sw;}
  U64* tx=m.there->data[slot]+wire;
  const U64* rx=m.here->data[slot]+wire;
  put(tx,phase|lo);
  put(tx+1088,phase|hi);
  U64 u,v;
  if constexpr(Policy&2){
    bool bad;
    do{
      u=get(rx);bad=(u&sign)!=phase;
      if constexpr(Policy&1)bad=__any_sync(0xffffffffu,bad);
    }while(bad);
    do{
      v=get(rx+1088);bad=(v&sign)!=phase;
      if constexpr(Policy&1)bad=__any_sync(0xffffffffu,bad);
    }while(bad);
  }else{
    bool bad;
    do{
      u=get(rx);v=get(rx+1088);
      bad=(((u^phase)|(v^phase))&sign)!=0;
      if constexpr(Policy&1)bad=__any_sync(0xffffffffu,bad);
    }while(bad);
  }
  unsigned my=__shfl_sync(0xffffffffu,unsigned(u),31);
  unsigned mw=__shfl_sync(0xffffffffu,unsigned(v),31);
  if(active){
    uint4 remote=make_uint4(unsigned(u),(unsigned(u>>32)&0x7fffffffu)|((my>>lane)<<31),
                            unsigned(v),(unsigned(v>>32)&0x7fffffffu)|((mw>>lane)<<31));
    uint4 sum=add<Native>(part,remote);
    publish(m.pair->give[slot]+i,sum,tag);
    publish(m.self[1].give[slot]+i,sum,tag);
  }
}

__device__ __forceinline__ float bf(float f){
  unsigned v=__float_as_uint(f);
  return __uint_as_float((v+0x7fffu+((v>>16)&1u))&0xffff0000u);
}
__device__ __forceinline__ uint4 load_row(Endpoints m,int r,int t,unsigned slot,unsigned tag){
  const U64* p=m.self[int((r>>2)==m.half)].give[slot];
  return arrive(p+(r&3)*256+t,tag);
}
__device__ __forceinline__ half2 scaled(half2 v,float s){
  float2 z=__half22float2(v);
  return __floats2half2_rn(z.x*s,z.y*s);
}

// Exactly 256 lanes per row; order = 8 serial FFMAs, XOR 16..1,
// eight warp partials accumulated from low to high. The previous tap uses
// the previous *input* scale but this *output* row's coefficients.
template<bool Scale,bool FloatRes>
__device__ __forceinline__ void consume(Args a,Endpoints m,int row,unsigned seq){
  int t=threadIdx.x,i=row*256+t;
  unsigned slot=seq&1,tag=(seq+0xff00u)&65535u;
  uint4 w=a.weight[t], b0=a.base[t], b1=a.base[256+t];
  half2 d0=__half2half2(a.delta[row*256+(t>>1)]);
  half2 d1=__half2half2(a.delta[row*256+128+(t>>1)]);
  float4 res[2];
  if constexpr(FloatRes){
    res[0]=static_cast<const float4*>(a.res)[2*i];
    res[1]=static_cast<const float4*>(a.res)[2*i+1];
  }else{
    uint4 h=static_cast<const uint4*>(a.res)[i];
    #pragma unroll
    for(int j=0;j<8;++j)reinterpret_cast<float*>(res)[j]=__half2float(reinterpret_cast<half*>(&h)[j]);
  }
  float ww[8];
  #pragma unroll
  for(int j=0;j<8;++j)ww[j]=bf(__half2float(reinterpret_cast<half*>(&w)[j]));
  float f0=1.f,f1=1.f;
  if constexpr(Scale){
    f0=a.scales[row]*(1.f/256.f);
    if(row) f1=a.scales[row-1]*(1.f/256.f);
  }
  half2 k0[4],k1[4],v[4];
  #pragma unroll
  for(int j=0;j<4;++j){
    k0[j]=__hadd2(reinterpret_cast<half2*>(&b0)[j],d0);
    k1[j]=__hadd2(reinterpret_cast<half2*>(&b1)[j],d1);
  }
  uint4 x=load_row(m,row,t,slot,tag);
  #pragma unroll
  for(int j=0;j<4;++j){
    half2 h=reinterpret_cast<half2*>(&x)[j];
    if constexpr(Scale)h=scaled(h,f0);
    v[j]=__hmul2_rn(k0[j],h);
  }
  if(row){
    uint4 p=load_row(m,row-1,t,slot,tag);
    #pragma unroll
    for(int j=0;j<4;++j){
      half2 h=reinterpret_cast<half2*>(&p)[j];
      if constexpr(Scale)h=scaled(h,f1);
      v[j]=__hfma2(k1[j],h,v[j]);
    }
  }
  float sum=0.f;
  #pragma unroll
  for(int j=0;j<8;++j){
    float& z=reinterpret_cast<float*>(res)[j];
    z=bf(__fmaf_rn(__half2float(reinterpret_cast<half*>(v)[j]),256.f,z));
    sum=__fmaf_rn(z,z,sum);
  }
  a.state[2*i]=res[0];a.state[2*i+1]=res[1];
  #pragma unroll
  for(int j=16;j;j>>=1)sum=__fadd_rn(sum,__shfl_xor_sync(0xffffffffu,sum,j));
  __shared__ float totals[8];
  if(!(t&31))totals[t>>5]=sum;
  __syncthreads();
  float total=totals[0];
  #pragma unroll
  for(int j=1;j<8;++j)total=__fadd_rn(total,totals[j]);
  float inv=rsqrtf(__fadd_rn(total*(1.f/2048.f),1.e-6f));
  uint4 y;
  #pragma unroll
  for(int j=0;j<8;++j){
    float r=reinterpret_cast<float*>(res)[j];
    reinterpret_cast<half*>(&y)[j]=__float2half_rn(bf(__fmul_rn(__fmul_rn(r,inv),ww[j])));
  }
  a.norm[i]=y;
}

// All variants advance the SAME 17 producer and 8 consumer counters once.
// Only 25 active stamps, including the final partially occupied warp pair.
template<int Pairs,bool Native,bool Scale,bool FloatRes>
__global__ void surge(Args a,Endpoints m){
  constexpr int Send=(17+Pairs-1)/Pairs;
  int b=blockIdx.x,t=threadIdx.x;
  __shared__ unsigned tickets[4];
  if(b<Send){
    int first=b*Pairs;
    if(t<Pairs && first+t<17)tickets[t]=++m.self->epoch[first+t];
    __syncthreads();
    if((t>>6)<Pairs && first+(t>>6)<17)
      transport<Native,0>(m,a.x,first*2+(t>>5),tickets[t>>6]);
  }else if(b<Send+8){
    int row=b-Send;
    if(t==0)tickets[0]=++m.self->epoch[17+row];
    __syncthreads();
    consume<Scale,FloatRes>(a,m,row,tickets[0]);
  }else{
    // Each of the 64 helper CTAs covers a distinct 32 KiB packed tile.
    int start=(b-Send-8)*2048+t*2;
    #pragma unroll
    for(int i=0;i<4;++i)
      asm volatile("prefetch.global.L2 [%0];" :: "l"(a.ahead+start+i*512) : "memory");
  }
}

template<int Pairs,bool Native,bool Scale,bool FloatRes>
int invoke(Args a,Endpoints m,cudaStream_t stream){
  int n=(17+Pairs-1)/Pairs+8+(a.ahead?64:0);
  void *params[]={&a,&m};
  return cudaLaunchCooperativeKernel((const void*)surge<Pairs,Native,Scale,FloatRes>,dim3(n),dim3(256),params,0,stream);
}
template<bool Scale,bool FloatRes>
int dispatch(int plan,Args a,Endpoints m,cudaStream_t stream){
  switch(plan){
    case 1:return invoke<1,false,Scale,FloatRes>(a,m,stream);
    case 2:return invoke<1,true,Scale,FloatRes>(a,m,stream);
    case 3:return invoke<2,true,Scale,FloatRes>(a,m,stream);
    case 4:return invoke<4,true,Scale,FloatRes>(a,m,stream);
  }
  return cudaErrorInvalidValue;
}
extern "C" int launch(Handle2x2* h,int mode,int fp32,const uint4* x,const half* d,const uint4* b,
  const void* r,const uint4* w,const float* sc,uint4* y,float4* z,const uint4* next,cudaStream_t stream){
  Args a{x,d,b,r,w,sc,y,z,next};
  auto m=endpoints(h,0);
  if(sc)return dispatch<true,true>(mode,a,m,stream);
  if(fp32)return dispatch<false,true>(mode,a,m,stream);
  return dispatch<false,false>(mode,a,m,stream);
}
__global__ void set_epoch(Dev* self,unsigned initial){self->epoch[threadIdx.x]=initial;}
extern "C" int seed(Handle2x2* h,unsigned initial,cudaStream_t stream){
  set_epoch<<<1,25,0,stream>>>(endpoints(h,0).self,initial);
  return cudaGetLastError();
}
}
