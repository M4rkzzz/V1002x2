// sm_70, CUDA 12. No device allocation. Wire: [8,width] packed float/int pairs
// followed, only for raw PIQ, by eight double local partition sums.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>
#include <math.h>
namespace s2_impl {
using Key=unsigned long long;
using I64=int64_t;
constexpr unsigned FULL=0xffffffffu;
struct Pair {float val; int id;};
static_assert(sizeof(Pair)==8,"wire size");
// Larger unsigned key wins. All nonfinite inputs masked, +/-0 canonical.
__device__ __forceinline__ Key pack(float x,int id){
    if(!isfinite(x))return 0;
    unsigned bits=__float_as_uint(x);
    if(!(bits&0x7fffffffu))bits=0;
    unsigned ord=(bits&0x80000000u)?~bits:bits^0x80000000u;
    return (Key(ord)<<32)|~unsigned(id);
}
__device__ __forceinline__ float value(Key a){
    unsigned b=unsigned(a>>32);
    return a?__uint_as_float((b&0x80000000u)?b^0x80000000u:~b):-CUDART_INF_F;
}
__device__ __forceinline__ int token(Key a){return int(~unsigned(a));}
__device__ __forceinline__ Key exchange(Key a,int stride,bool high){
    Key b=__shfl_xor_sync(FULL,a,stride);
    return (a>b)==high?a:b;
}
__device__ __forceinline__ Key sort32(Key x,int lane){
    #pragma unroll
    for(int size=2;size<=32;size*=2){
        #pragma unroll
        for(int d=size/2;d;d>>=1)x=exchange(x,d,!(bool(lane&size)^bool(lane&d)));
    }
    return x;
}
// Keep larger half of [descending A, ascending reverse(B)], then bitonic merge.
__device__ __forceinline__ Key merge(Key a,Key b,int lane){
    b=__shfl_xor_sync(FULL,b,31);a=a>b?a:b;
    #pragma unroll
    for(int d=16;d;d>>=1)a=exchange(a,d,!(lane&d));
    return a;
}
__device__ __forceinline__ double sum32(double a){
    #pragma unroll
    for(int j=16;j;j>>=1)a+=__shfl_xor_sync(FULL,a,j);
    return a;
}
template<class T> __device__ __forceinline__ float readx(T x){return float(x);}
template<> __device__ __forceinline__ float readx<half>(half x){return __half2float(x);}

template<class T> __global__ void local_topk32(const T* input,int cols,int base,
                                                Pair* wire,int width,bool raw){
    int tid=threadIdx.x,l=tid&31,w=tid>>5,row=blockIdx.x;
    __shared__ Key tile[256];
    __shared__ double sums[8];
    const T* x=input+row*cols;
    Key best=0;
    #pragma unroll 1
    for(int start=w*32;start<cols;start+=256){
        int i=start+l;
        Key item=i<cols?pack(readx(x[i]),base+i):0;
        Key floor=__shfl_sync(FULL,best,31);
        if(__any_sync(FULL,item>floor))best=merge(best,sort32(item,l),l);
    }
    tile[tid]=best;
    __syncthreads();
    #pragma unroll
    for(int stride=4;stride;stride>>=1){
        if(w<stride){best=merge(best,tile[tid+32*stride],l);tile[tid]=best;}
        __syncthreads();
    }
    if(tid<width)wire[row*width+tid]=Pair{value(best),token(best)};
    if(!raw)return;
    // PIQ-S1 is pre-temperature and pre-truncation. Optional second local read.
    double mx=value(tile[0]),s=0.;
    for(int i=tid;i<cols;i+=256){float a=readx(x[i]);if(isfinite(a))s+=exp(double(a)-mx);}
    s=sum32(s);if(l==0)sums[w]=s;
    __syncthreads();
    if(w==0){double z=sum32(l<8?sums[l]:0.);if(!l)reinterpret_cast<double*>(wire+8*width)[row]=z;}
}

// Identical draw=0 to Batch 35's collapsed delta sampler. Position is device resident.
__device__ __forceinline__ double uniform(Key seed,Key pos,unsigned row){
    uint4 x=make_uint4(0,row,unsigned(pos),unsigned(pos>>32));
    uint2 k=make_uint2(unsigned(seed),unsigned(seed>>32));
    #pragma unroll 1
    for(int r=0;r<10;r++){
        const unsigned a=0xd2511f53u,b=0xcd9e8d57u;
        x=make_uint4(__umulhi(b,x.z)^x.y^k.x,b*x.z,__umulhi(a,x.x)^x.w^k.y,a*x.x);
        k.x+=0x9e3779b9u;k.y+=0xbb67ae85u;
    }
    return (double((Key(x.x)<<20)|(x.y>>12))+.5)*0x1p-52;
}
__device__ __forceinline__ Key get(const Pair* a,int lane,int width){
    if(lane>=width)return 0;
    Pair p=a[lane];return pack(p.val,p.id);
}
// Eight warps, one distribution each. No inter-CTA synchronization or second launch.
__global__ void global_topk_tree_verify(const Pair* all,int width,int k,double t,double p,
    Key seed,const I64* position,const uint4* plan,const int* inputs,int* packet,
    I64* output,int* count,float* piq){
    int tid=threadIdx.x,l=tid&31,r=tid>>5;
    int stride=8*width+(piq?8:0);
    __shared__ int win[8];
    __shared__ float4 diag[8];
    __shared__ double cdf[256];
    Key best=get(all+r*width,l,width);
    #pragma unroll 1
    for(int rank=1;rank<4;rank++){
        Key next=get(all+rank*stride+r*width,l,width);
        best=merge(best,next,l);
    }
    double mx=__shfl_sync(FULL,value(best),0);
    if(!isfinite(mx)){asm volatile("trap;");return;} // no target law exists
    double d=double(value(best))-mx;
    cdf[tid]=l<k?exp(d/t):0.;
    __syncwarp();
    int chosen=0;
    if(!l){
        double* a=cdf+r*32;double total=0.;
        #pragma unroll 1
        for(int j=0;j<k;j++){total+=a[j];a[j]=total;}
        int n=1;while(n<k && a[n-1]<p*total)++n;
        double z=a[n-1],u=fmin(nextafter(z,0.),uniform(seed,*position,r)*z);
        while(chosen+1<n && a[chosen]<=u)++chosen;
    }
    chosen=__shfl_sync(FULL,chosen,0);
    int id=__shfl_sync(FULL,token(best),chosen);
    if(!l)win[r]=id;
    if(piq){
        double part=0.;
        if(l<4){
            const Pair* base=all+l*stride;
            double local=reinterpret_cast<const double*>(base+8*width)[r];
            if(local>0.)part=local*exp(double(base[r*width].val)-mx);
        }
        double lp=d-log(sum32(part));
        bool valid=__all_sync(FULL,l>=19 || best!=0);
        double prob=l<19?exp(lp):0.;
        double rem=1.-sum32(prob);
        double neg=sum32(l<19?-lp:0.);
        double entropy=sum32(l<19?-lp*prob:0.);
        double second=__shfl_sync(FULL,prob,1),sample=__shfl_sync(FULL,lp,chosen);
        if(!l){
            if(rem>0.)entropy-=rem*log(rem);
            diag[r]=valid?make_float4(float(neg/19.),float(entropy),float(prob-second),float(sample)):
                          make_float4(CUDART_NAN_F,CUDART_NAN_F,CUDART_NAN_F,CUDART_NAN_F);
        }
    }
    __syncthreads();
    if(tid)return;
    int node=0,n=0;
    #pragma unroll 1
    for(int depth=0;depth<8;++depth){
        int y=node<0?-1:win[node];
        packet[2+depth]=node;packet[10+depth]=y;output[depth]=y;
        packet[18+depth]=win[depth];if(depth)packet[25+depth]=inputs[depth];
        if(node<0)continue;
        if(piq)reinterpret_cast<float4*>(piq)[depth]=diag[node];
        ++n;int child=-1;
        for(int j=1;j<8;++j)if(int(plan[j].x&255)==node && inputs[j]==y){child=j;break;}
        node=child;
    }
    *count=n;packet[1]=n;
}
}
using namespace s2_impl;
extern "C" int tree_local(int bytes,int cols,int base,int width,int raw,const void* logits,Pair* wire,cudaStream_t stream){
    if(bytes==2)local_topk32<<<8,256,0,stream>>>((const half*)logits,cols,base,wire,width,raw);
    else local_topk32<<<8,256,0,stream>>>((const float*)logits,cols,base,wire,width,raw);
    return cudaGetLastError();
}
extern "C" int tree_global(int width,int k,double t,double p,Key seed,const Pair* all,const I64* pos,
    const uint4* plan,const int* ids,int* packet,I64* out,int* count,float* piq,cudaStream_t stream){
    global_topk_tree_verify<<<1,256,0,stream>>>(all,width,k,t,p,seed,pos,plan,ids,packet,out,count,piq);
    return cudaGetLastError();
}
