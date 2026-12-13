#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace {
__device__ __forceinline__ void mma4(float (&d)[8], unsigned a0, unsigned a1,
                                     unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}


template<int Policy>
__device__ __forceinline__ uint4 readw(const uint4* w){
    uint4 b;
    if constexpr(Policy==1) return *w;
    if constexpr(Policy==2)asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w):"l"(w));
    if constexpr(Policy==3)asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w):"l"(w));
    if constexpr(Policy==4)asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(b.x),"=r"(b.y),"=r"(b.z),"=r"(b.w):"l"(w));
    return b;
}
template<int Parts,int Depth,int Policy>
__global__ __launch_bounds__(32 * Parts,2)
void flow(const uint4* __restrict__ x, const uint4* __restrict__ w,
             half2* __restrict__ y, int n) {
    const int tile = blockIdx.x;
    const int part = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int arow = (lane & 3) + ((lane >> 4) * 4);
    constexpr int span = 256 / Parts;  // units of eight K elements
    const uint4* a = x + arow * 256 + part * span;
    const uint4* b = w + (tile * 256 + part * span) * 32 + lane;
    float d[8] = {};

    uint4 ax[Depth],bw[Depth];
    #pragma unroll
    for (int i=0;i<Depth;i++) {bw[i]=readw<Policy>(b+i*32);ax[i]=a[i];}
    #pragma unroll 1
    for (int j=Depth; j<span; j+=Depth) {
        #pragma unroll
        for (int i=0;i<Depth;i++) {
            uint4 t=bw[i],u=ax[i];
            bw[i]=readw<Policy>(b+(j+i)*32);ax[i]=a[j+i];
            mma4(d,u.x,u.y,t.x,t.y); mma4(d,u.z,u.w,t.z,t.w);
        }
    }
    #pragma unroll
    for(int i=0;i<Depth;i++) {
        uint4 t=bw[i],u=ax[i];
        mma4(d,u.x,u.y,t.x,t.y); mma4(d,u.z,u.w,t.z,t.w);
    }
    __shared__ float2 partial[Parts][4][32];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        partial[part][i][lane] = make_float2(d[2*i], d[2*i+1]);
    __syncthreads();

    // Up to four warps reduce distinct register pairs. Only one writer per pair.
    for (int pair = part; pair < 4; pair += Parts) {
        float2 sum = partial[0][pair][lane];
        #pragma unroll 4
        for (int p = 1; p < Parts; ++p) {
            const float2 v = partial[p][pair][lane];
            sum.x = __fadd_rn(sum.x, v.x);
            sum.y = __fadd_rn(sum.y, v.y);
        }
        const int row = (lane & 1) + (pair & 1) * 2 + (lane >> 4) * 4;
        const int col = tile * 32 + ((lane >> 2) & 3) * 8 + (pair >> 1) * 4 + (lane & 2);
        y[(row * n + col) / 2] = __floats2half2_rn(sum.x, sum.y);
    }
}
}  // namespace

extern "C" int launch(int mode, int parts, int n, const uint4* a,const uint4* b,half2* c,cudaStream_t s){
    switch(10*parts+mode){
    case 41: flow<4,4,1><<<n/32,128,0,s>>>(a,b,c,n);break;
    case 42: flow<4,8,1><<<n/32,128,0,s>>>(a,b,c,n);break;
    case 43: flow<4,16,1><<<n/32,128,0,s>>>(a,b,c,n);break;
    case 44: flow<4,8,2><<<n/32,128,0,s>>>(a,b,c,n);break;
    case 45: flow<4,16,2><<<n/32,128,0,s>>>(a,b,c,n);break;
    case 46: flow<4,8,3><<<n/32,128,0,s>>>(a,b,c,n);break;
    case 47: flow<4,16,3><<<n/32,128,0,s>>>(a,b,c,n);break;
    case 48: flow<4,16,4><<<n/32,128,0,s>>>(a,b,c,n);break;
    case 21: flow<2,4,1><<<n/32,64,0,s>>>(a,b,c,n);break;
    case 22: flow<2,8,1><<<n/32,64,0,s>>>(a,b,c,n);break;
    case 23: flow<2,16,1><<<n/32,64,0,s>>>(a,b,c,n);break;
    case 24: flow<2,8,2><<<n/32,64,0,s>>>(a,b,c,n);break;
    case 25: flow<2,16,2><<<n/32,64,0,s>>>(a,b,c,n);break;
    case 26: flow<2,8,3><<<n/32,64,0,s>>>(a,b,c,n);break;
    case 27: flow<2,16,3><<<n/32,64,0,s>>>(a,b,c,n);break;
    case 28: flow<2,16,4><<<n/32,64,0,s>>>(a,b,c,n);break;
    }
    return cudaGetLastError();
}
