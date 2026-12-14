#include <cuda_runtime.h>
// One warp per 32 ids, 16 low words + a ballot; every row 512 -> 272 words.
__global__ void pack(const unsigned *x,unsigned *y){
 const int i=blockIdx.x*128+threadIdx.x,l=threadIdx.x&31,j=(i>>5)*17;
 unsigned a=x[i]+1,b=__shfl_down_sync(~0u,a,1),m=__ballot_sync(~0u,a>>16);
 if(!(l&1))y[j+l/2]=(a&65535u)|(b<<16);
 if(l==0)y[j+16]=m;
}
__global__ void unpack(const unsigned *x,unsigned *y){
 const int i=blockIdx.x*128+threadIdx.x,l=threadIdx.x&31,j=(i>>5)*17;
 y[i]=(((x[j+l/2]>>((l&1)*16))&65535u)|(((x[j+16]>>l)&1u)<<16))-1;
}
extern "C" void pack512(const unsigned*a,unsigned*b,int n,cudaStream_t s){pack<<<4*n,128,0,s>>>(a,b);}
extern "C" void unpack512(const unsigned*a,unsigned*b,int n,cudaStream_t s){unpack<<<4*n,128,0,s>>>(a,b);}
