#include <cuda_runtime.h>
// Folded8 wire [0,7,1,6,2,5,3,4]. IDs include -1. No floating point math.
template<int W> __device__ __forceinline__ int base(const unsigned *p,int i){
    if constexpr(W==16){unsigned x=reinterpret_cast<const unsigned short*>(p)[i];return x==65535?-4:int(4*x);}
    int l=i&31; p+=17*(i>>5);
    return 4*(int(((p[l>>1]>>((l&1)*16))&65535)|(((p[16]>>l)&1)<<16))-1);
}
__device__ __forceinline__ int token(int c,int b,int count,int n,int end){
    int v=c<count?b+(c&3):(end&~3)+(c-count);
    return c<count+(end&3) && unsigned(v)<unsigned(n)?v:-1;
}
template<int W,int H> __global__ void expand(const unsigned* __restrict__ ids,const long long* pos,
    const int* len,const int* req,int* __restrict__ out,int nr){
    int r=blockIdx.x>>2, i=128*(blockIdx.x&3)+threadIdx.x;
    int seg=r/H, src=(seg<4?2*seg:15-2*seg)*H+(r%H);
    ids+=src*(16*W); out+=2051*r;
    int k=req[r], n=unsigned(k)<unsigned(nr)?len[k]:0;
    int end=int(pos[r])+1, count=4*min(512,min(end/4,n/4));
    // First aligned vector starts at column r mod 4. Three scalar fringe stores.
    int shift=r&3,c=i*4+shift;
    int a=base<W>(ids,i), b=base<W>(ids,min(i+1,511));
    int4 v=make_int4(token(c,a,count,n,end),token(c+1,shift==3?b:a,count,n,end),
        token(c+2,shift>=2?b:a,count,n,end),token(c+3,shift?b:a,count,n,end));
    *reinterpret_cast<int4*>(out+c)=v;
    if(i<3){int col=i<shift?i:2048+i;out[col]=token(col,base<W>(ids,0),count,n,end);}
}
extern "C" void tail(int w,int m,const unsigned* ids,const long long* pos,const int* len,const int* req,int* out,int nr,cudaStream_t s){
    if(m==2048 && w==16) expand<16,256><<<8192,128,0,s>>>(ids,pos,len,req,out,nr);
    if(m==2048 && w==17) expand<17,256><<<8192,128,0,s>>>(ids,pos,len,req,out,nr);
    if(m==4096 && w==16) expand<16,512><<<16384,128,0,s>>>(ids,pos,len,req,out,nr);
    if(m==4096 && w==17) expand<17,512><<<16384,128,0,s>>>(ids,pos,len,req,out,nr);
    if(m==6144 && w==16) expand<16,768><<<24576,128,0,s>>>(ids,pos,len,req,out,nr);
    if(m==6144 && w==17) expand<17,768><<<24576,128,0,s>>>(ids,pos,len,req,out,nr);
}
