#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace inlet {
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
// Each physical island has two symmetric banks. Neither the weight export nor
// the tagged mailboxes borrow any space from the cross-socket collectives.
using U64 = unsigned long long;
constexpr int Tiles=160, Ktiles=128, Vtiles=32;
constexpr int TileVecs=32*256, Words=128;
struct Bank {
    uint4 weights[Tiles][TileVecs];
    U64 inbox[2][Tiles][Words];
    unsigned epoch[Tiles];
};
struct Link {Bank *self,*peer; int side;};
struct Out {uint32_t *k,*v;};

__device__ __forceinline__ void put(U64 *at,unsigned seq,unsigned bits){
    const U64 packet=(U64(seq)<<32)|bits;
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;"::"l"(at),"l"(packet):"memory");
}
__device__ __forceinline__ unsigned get(const U64 *at,unsigned seq){
    U64 packet;
    do {
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];":"=l"(packet):"l"(at):"memory");
    } while(unsigned(packet>>32)!=seq);
    return unsigned(packet);
}

__device__ __forceinline__ unsigned *where(Out out,int tile,int side,int i){
    const int pair=i>>5, lane=i&31;
    const int row=(lane&1)+(pair&1)*2+(lane>>4)*4;
    const int p=((lane>>2)&3)*4+(pair>>1)*2+((lane&2)>>1);
    if(tile<Ktiles)return out.k+row*4096+side*2048+tile*16+p;
    return out.v+row*1024+side*512+(tile-Ktiles)*16+p;
}

// K and V use exactly the same k=4 steps as Flow; no reassociation in K.
template<int Parts,int Depth,int Policy>
__device__ __forceinline__ void dot(const uint4* x,const uint4* w,int tile,float2 partial[][4][32]){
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
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        partial[part][i][lane] = make_float2(d[2*i], d[2*i+1]);

}

template<bool Join,int Depth,int Policy>
__global__ __launch_bounds__(128,2) void ferry(Link l,const uint4* x,Out out){
    const int tile=blockIdx.x, i=threadIdx.x, pair=i>>5,lane=i&31;
    __shared__ unsigned seq;
    __shared__ float2 partial[4][4][32];
    if(!i)seq=++l.self->epoch[tile];
    const uint4* w=&l.self->weights[0][0];
    if(tile<Ktiles){
        if(i<64)dot<2,Depth,Policy>(x,w,tile,partial);
    }else dot<4,Depth,Policy>(x,w,tile,partial);
    __syncthreads();
    float2 sum=partial[0][pair][lane];
    #pragma unroll
    for(int p=1;p<4;p++){
        if(p==1 || tile>=Ktiles){
            const float2 v=partial[p][pair][lane];
            sum.x=__fadd_rn(sum.x,v.x);sum.y=__fadd_rn(sum.y,v.y);
        }
    }
    const half2 h=__floats2half2_rn(sum.x,sum.y); unsigned value; memcpy(&value,&h,4);
    put(&l.peer->inbox[seq&1][tile][i],seq,value);
    *where(out,tile,l.side,i)=value;
    // Only a cooperatively launched, fully resident grid may poll in place.
    // In the two-kernel variant all pushes finish before any wait is issued.
    if constexpr(Join)
        *where(out,tile,l.side^1,i)=get(&l.self->inbox[seq&1][tile][i],seq);
}
__global__ void receive(Link l,Out out){
    int tile=blockIdx.x, i=threadIdx.x;
    unsigned seq=l.self->epoch[tile];
    *where(out,tile,l.side^1,i)=get(&l.self->inbox[seq&1][tile][i],seq);
}

// Inverse of pack(): each 32 x 32 panel is read once, from the owning
// island rank, including on sequence-parallel tails with distinct M rows.
__global__ void unpack(Link link,uint4* dst,int offset,int width){
    __shared__ uint4 sm[32][33];
    int t=blockIdx.x, z=blockIdx.y, lane=threadIdx.x&31, warp=threadIdx.x>>5;
    int side=t&1;   // striping both banks avoids a remote-only last wave
    const Bank* owner=side==link.side?link.self:link.peer;
    const uint4 *a=owner->weights[offset+(t>>1)]+z*1024;
    const int col=((lane>>2)&3)*8+(lane>>4)*4+(lane&3);
    #pragma unroll
    for(int j=warp;j<32;j+=8)sm[col][j]=a[j*32+lane];
    __syncthreads();
    uint4* b=dst+((side*width+(t>>1))*32)*256+z*32;
    #pragma unroll
    for(int j=warp;j<32;j+=8)b[j*256+lane]=sm[j][lane];
}
} // namespace inlet
using namespace inlet;

#define CUDA_OK(call) do { auto rc=(call); if(rc!=cudaSuccess)return int(rc); }while(0)
extern "C" int create(Link* l,int side,const void* packed,void* ipc,unsigned start,cudaStream_t stream){
    l->side=side;
    CUDA_OK(cudaMalloc(&l->self,sizeof(Bank)));
    CUDA_OK(cudaMemcpyAsync(l->self->weights,packed,sizeof(l->self->weights),cudaMemcpyDeviceToDevice,stream));
    CUDA_OK(cudaMemsetAsync(l->self->inbox,0,sizeof(l->self->inbox),stream));
    unsigned first[Tiles];for(auto &v:first)v=start;
    CUDA_OK(cudaMemcpyAsync(l->self->epoch,first,sizeof(first),cudaMemcpyHostToDevice,stream));
    CUDA_OK(cudaStreamSynchronize(stream));
    return cudaIpcGetMemHandle((cudaIpcMemHandle_t*)ipc,l->self);
}
extern "C" int connect_pair(Link* l,void* ipc){
    return cudaIpcOpenMemHandle((void**)&l->peer,*(cudaIpcMemHandle_t*)ipc,cudaIpcMemLazyEnablePeerAccess);
}
extern "C" int disconnect_pair(Link* l){return cudaIpcCloseMemHandle(l->peer);}
extern "C" int release_local(Link* l){return cudaFree(l->self);}
extern "C" int storage(){return sizeof(Bank);}
extern "C" int restore_matrix(Link* l,int v,uint4* y,cudaStream_t stream){
    int width=v?Vtiles:Ktiles;
    unpack<<<dim3(width*2,8),256,0,stream>>>(*l,y,v?Ktiles:0,width);
    return cudaGetLastError();
}
template<int Depth,int Policy>
int run(Link* l,bool join,const uint4* x,Out y,cudaStream_t stream){
    if(join){
        void* args[]={l,&x,&y};
        return cudaLaunchCooperativeKernel((void*)ferry<true,Depth,Policy>,Tiles,128,args,0,stream);
    }
    ferry<false,Depth,Policy><<<Tiles,128,0,stream>>>(*l,x,y);
    receive<<<Tiles,128,0,stream>>>(*l,y);
    return cudaGetLastError();
}
extern "C" int launch(Link* l,int plan,const uint4* x,unsigned *k,unsigned *v,cudaStream_t stream){
    Out y{k,v};
    switch(plan/2){
        case 0:return run<8,2>(l,plan&1,x,y,stream);
        case 1:return run<8,1>(l,plan&1,x,y,stream);
        case 2:return run<4,2>(l,plan&1,x,y,stream);
    }
    return cudaErrorInvalidValue;
}
