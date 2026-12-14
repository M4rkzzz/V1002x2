#include <cuda_runtime.h>
// 512 columns. One lane per four consecutive block IDs. No signed shifts.
__global__ void w7_pack(const uint4* __restrict__ src,uint2* __restrict__ dst){
    const int i=blockIdx.x*128+threadIdx.x;
    const uint4 v=src[i];
    dst[i]=make_uint2(__byte_perm(v.x,v.y,0x5410),__byte_perm(v.z,v.w,0x5410));
}
__device__ __forceinline__ unsigned id(unsigned x){return x==65535u?~0u:x;}
__global__ void w7_unpack(const uint2* __restrict__ src,uint4* __restrict__ dst){
    const int i=blockIdx.x*128+threadIdx.x;
    const uint2 v=src[i];
    dst[i]=make_uint4(id(v.x&65535),id(v.x>>16),id(v.y&65535),id(v.y>>16));
}
extern "C" void pack512(const uint4* a,uint2* b,int rows,cudaStream_t s){w7_pack<<<rows,128,0,s>>>(a,b);}
extern "C" void unpack512(const uint2* a,uint4* b,int rows,cudaStream_t s){w7_unpack<<<rows,128,0,s>>>(a,b);}
