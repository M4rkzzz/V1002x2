#include <cuda_runtime.h>
using U=unsigned;
// Same integer total order as native SASS 0790..07e0. Preserve NaN payloads.
__device__ __forceinline__ U key(U x){
    if((x<<1)==0)x=0;
    return x&0x80000000u?~x:x^0x80000000u;
}
__device__ __forceinline__ U scan(U x){
    #pragma unroll
    for(int d=1;d<32;d*=2){U y=__shfl_up_sync(~0u,x,d);if((threadIdx.x&31)>=d)x+=y;}
    return x;
}
struct Shared {
    union { U hist[8][257]; U bits[2][2048]; };
    U prefix,need,totals[16];
};
// 256 bins, descending scan. One winner updates the exact remaining tie budget.
__device__ __forceinline__ void choose(Shared& s,int shift,U prefix,U need){
    int t=threadIdx.x,w=t/32,l=t%32;
    __syncthreads();
    U h=0,z=0;
    if(t<256){
        #pragma unroll
        for(int j=0;j<8;j++) h+=s.hist[j][255-t];
        z=scan(h);
        if(l==31)s.totals[w]=z;
    }
    __syncthreads();
    if(t<256){
        #pragma unroll
        for(int j=0;j<7;j++) if(j<w)z+=s.totals[j];
        if(z>=need && z-h<need){s.prefix=prefix|((255u-t)<<shift);s.need=need-(z-h);}
    }
    __syncthreads();
}
// Each thread owns W consecutive ballots. Low 10 bits: count strictly greater (<512).
// High bits: equal count (up to 65536). Thus one unsigned prefix sum suffices.
template<int W> __device__ __forceinline__ void emit(Shared& s,int* out,U need){
    int t=threadIdx.x,l=t&31,w=t>>5;
    U a[W],b[W],sum=0;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<W;j++){
        a[j]=s.bits[0][W*t+j];b[j]=s.bits[1][W*t+j];
        sum+=__popc(a[j])+(__popc(b[j])<<10);
    }
    U p=scan(sum);if(l==31)s.totals[w]=p;
    __syncthreads();
    U q=l<16?s.totals[l]:0;
    U before=scan(q)-q;
    p=p-sum+__shfl_sync(~0u,before,w);
    #pragma unroll
    for(int j=0;j<W;j++){
        U gt=p&1023,eq=p>>10,offset=gt+min(eq,need),m=a[j]|b[j];
        while(m && (a[j] || eq<need)){int i=__ffs(m)-1;U bit=1u<<i;
            if((a[j]&bit)||eq<need)out[offset++]=(W*t+j)*32+i;
            eq+=!!(b[j]&bit);m&=m-1;if(eq>=need)m&=a[j];
        }
        p+=__popc(a[j])+(__popc(b[j])<<10);
    }
}
// Cache N stripes, streaming any remaining stripes. At most 65536 columns.
template<int N,int W> __global__ __launch_bounds__(512,1) void top512(const U* __restrict__ x,const int* visible,int* out,int C,int stride){
    __shared__ Shared s;
    int r=blockIdx.x,t=threadIdx.x,l=t&31,w=t>>5,n=max(0,min(visible[r],C));
    x+=r*stride;out+=r*512;
    if(n<=512){out[t]=t<n?t:-1;return;}
    // key 0 is the minimum possible bit key. Padding cannot displace any real
    // column: n>512, all padded ties follow all real columns.
    U k[N?N:1];
    #pragma unroll
    for(int j=0;j<N;j++){int i=t+j*512;k[j]=i<n?key(x[i]):0;}
    U prefix=0,need=512,mask=0;
    #pragma unroll 1
    for(int shift=24;shift>=0;shift-=8){
        #pragma unroll
        for(int j=0;j<8;j+=2)s.hist[j+(t>>8)][t&255]=0;
        __syncthreads();
        U* h=s.hist[l&7];
        #pragma unroll
        for(int j=0;j<N;j++){
            U a=k[j];if((a&mask)==prefix)atomicAdd(h+((a>>shift)&255),1u);
        }
        if constexpr(W*32>N){
            for(int i=t+N*512;i<n;i+=512){U a=key(x[i]);if((a&mask)==prefix)atomicAdd(h+((a>>shift)&255),1u);}
        }
        choose(s,shift,prefix,need);prefix=s.prefix;need=s.need;mask|=255u<<shift;
    }
    #pragma unroll
    for(int j=0;j<N;j++){
        U gt=__ballot_sync(~0u,k[j]>prefix),eq=__ballot_sync(~0u,k[j]==prefix);
        if(!l){s.bits[0][16*j+w]=gt;s.bits[1][16*j+w]=eq;}
    }
    if constexpr(W*32>N){
        #pragma unroll 1
        for(int j=N;j<W*32;j++){
            if(j*512>=n){if(!l){s.bits[0][16*j+w]=0;s.bits[1][16*j+w]=0;}continue;}
            int i=t+j*512;U a=i<n?key(x[i]):0;
            U gt=__ballot_sync(~0u,a>prefix),eq=__ballot_sync(~0u,a==prefix);
            if(!l){s.bits[0][16*j+w]=gt;s.bits[1][16*j+w]=eq;}
        }
    }
    emit<W>(s,out,need);
}
extern "C" void select512(const U*x,const int*v,int*y,int rows,int C,int stride,cudaStream_t stream){
    if(C<=4096)top512<8,1><<<rows,512,0,stream>>>(x,v,y,C,stride);
    else if(C<=16384)top512<32,1><<<rows,512,0,stream>>>(x,v,y,C,stride);
    else if(C<=32768)top512<64,2><<<rows,512,0,stream>>>(x,v,y,C,stride);
    else top512<64,4><<<rows,512,0,stream>>>(x,v,y,C,stride);
}



// Lower register pressure alternative; ballots replace the original per-stripe block scans.
extern "C" void stream512(const U*x,const int*v,int*y,int rows,int C,int stride,cudaStream_t stream){
    if(C<=16384)top512<0,1><<<rows,512,0,stream>>>(x,v,y,C,stride);
    else if(C<=32768)top512<0,2><<<rows,512,0,stream>>>(x,v,y,C,stride);
    else top512<0,4><<<rows,512,0,stream>>>(x,v,y,C,stride);
}
