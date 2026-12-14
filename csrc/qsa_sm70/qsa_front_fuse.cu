#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
// Each lane loads 8 contiguous halves. Lower lanes own even ATen float4
// indices, upper lanes odd indices. Exchange just the other 4 halves.
struct alignas(16) H8 { half2 p[4]; };
__device__ __forceinline__ float fold(float a,float b,float c,float d){
    return __fadd_rn(__fadd_rn(__fadd_rn(a,b),c),d);
}
__device__ __forceinline__ float sq(float a){return __fmul_rn(a,a);}
template<bool Small>
__global__ void front(const H8* __restrict__ in,const H8* qw,const H8* kw,
                      const int64_t* pos,int64_t axis,int64_t step,const half* cache,
                      H8* q,H8* k,H8* g,float eps,int m){
    const int r=blockIdx.x,h=threadIdx.x>>5,l=threadIdx.x&31;
    __shared__ H8 cs[8];
    const int off=r*320+h*64+l;
    H8 a,w;
    *reinterpret_cast<uint4*>(&a)=reinterpret_cast<const uint4*>(in)[off];
    *reinterpret_cast<uint4*>(&w)=reinterpret_cast<const uint4*>(h==4?kw:qw)[l];
    if(h<4) reinterpret_cast<uint4*>(g)[r*128+h*32+l]=reinterpret_cast<const uint4*>(in)[off+32];
    else {
        const int i=pos[r*step+(l%3)*axis];
        half* lut=reinterpret_cast<half*>(cs);
        lut[l]=cache[i*64+l];lut[32+l]=cache[i*64+l+32];
    }
    const int b=l>>4;
    float u[4],v[4];
    #pragma unroll
    for(int j=0;j<2;j++){
        half2 pick=b?a.p[2+j]:a.p[j],send=b?a.p[j]:a.p[2+j];
        half2 other=__shfl_xor_sync(0xffffffff,send,16);
        float2 x=__half22float2(pick),y=__half22float2(other);
        u[j*2]=sq(x.x);u[j*2+1]=sq(x.y);v[j*2]=sq(y.x);v[j*2+1]=sq(y.y);
    }
    float s;
    if(Small && m*(h==4?1:4)<16){ // ATen block.x=64
        s=__fadd_rn(fold(u[0],u[1],u[2],u[3]),fold(v[0],v[1],v[2],v[3]));
    }else{
        s=fold(__fadd_rn(u[0],v[0]),__fadd_rn(u[1],v[1]),
               __fadd_rn(u[2],v[2]),__fadd_rn(u[3],v[3]));
    }
    #pragma unroll
    for(int i=8;i;i>>=1)s=__fadd_rn(s,__shfl_xor_sync(0xffffffff,s,i));
    s=__fadd_rn(s,__shfl_xor_sync(0xffffffff,s,16));
    float inv=rsqrtf(__fadd_rn(__fmul_rn(s,1.f/256),eps));
    H8 out;
    #pragma unroll
    for(int j=0;j<4;j++){
        float2 x=__half22float2(a.p[j]),z=__half22float2(w.p[j]);
        out.p[j]=__floats2half2_rn(__fmul_rn(__fmul_rn(x.x,inv),__fadd_rn(1.f,z.x)),
                                    __fmul_rn(__fmul_rn(x.y,inv),__fadd_rn(1.f,z.y)));
    }
    __syncthreads();
    if(l<8){
        H8 c=cs[l%4],sn=cs[4+l%4];
        #pragma unroll
        for(int j=0;j<4;j++){
            half2 y=__shfl_xor_sync(255,out.p[j],4);
            half2 p=__hmul2_rn(out.p[j],c.p[j]),t=__hmul2_rn(y,sn.p[j]);
            out.p[j]=l<4?__hsub2_rn(p,t):__hadd2_rn(p,t);
        }
    }
    reinterpret_cast<uint4*>(h==4?k:q)[h==4?r*32+l:r*128+h*32+l]=*reinterpret_cast<uint4*>(&out);
}
extern "C" void w10d(const H8* x,const H8* qw,const H8* kw,const int64_t* pos,
                     int64_t axis,int64_t step,const half* cache,H8* q,H8* k,H8* g,
                     float eps,int m,cudaStream_t st){
    if(m>=16) front<false><<<m,160,0,st>>>(x,qw,kw,pos,axis,step,cache,q,k,g,eps,m);
    else front<true><<<m,160,0,st>>>(x,qw,kw,pos,axis,step,cache,q,k,g,eps,m);
}
