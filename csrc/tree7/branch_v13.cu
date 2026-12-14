// Branch M8, one CTA per lattice. Token ids are int64 from compute_candidates.
// Scores allocate nodes only. Every emitted token is read from the target.
#include <cuda_runtime.h>
#include <stdint.h>
#include <math_constants.h>
namespace branch_v13 {
constexpr unsigned All=0xffffffffu, Low=0xffffu;

// Seven 16-way levels, 16 predecessor slots. Log partitions are independent;
// precompute them in parallel, then keep the 112-edge frontier in registers.
__global__ void select7(const int64_t* ids,const float* scores,const uint4* table,
                        int64_t* draft,uint4* plan,int* topology,const bool* active,
                        int64_t* private_ids,const int32_t* defer_flag){
  int b=blockIdx.x,t=threadIdx.x,col=t&15;
  if(!active[b]){
    if(t<8)plan[8*b+t]=table[8*5039+t];
    if(!t)topology[b]=5039;
    return;
  }
  // Greedy can be interrupted by a different request before its next
  // verification. Preserve seven ORIGINAL guesses in the retired packet.
  // The existing block barrier separates these reads from draft writes.
  const bool defer = t<7 && defer_flag[b]!=0;
  if(t<7 && !defer)private_ids[7*b+t]=draft[7*b+t];
  __shared__ float costs[7*16*16];
  float raw[7];
  #pragma unroll
  for(int d=0;d<7;++d)raw[d]=scores[(b*7+d)*256+t];
  #pragma unroll
  for(int d=0;d<7;++d){
    float mx=raw[d];
    #pragma unroll
    for(int k=8;k;k>>=1)mx=fmaxf(mx,__shfl_xor_sync(All,mx,k,16));
    float z=(raw[d]-mx)*(1.f/1.2f),s=__expf(z);
    #pragma unroll
    for(int k=8;k;k>>=1)s+=__shfl_xor_sync(All,s,k,16);
    costs[d*256+t]=__logf(s)-z;
  }
  __syncthreads();
  if(t>=16)return;
  unsigned depths=0,level=0,pred=0,index=0,mult=1;
  float path=0.f,open[7];
  int token_offset=0;
  #pragma unroll
  for(int r=0;r<7;++r){
    open[r]=path+costs[level*256+pred*16+col];
    float best=open[0];int id=col;
    #pragma unroll
    for(int p=1;p<=r;++p){
      if(open[p]<best){best=open[p];id=p*16+col;}
    }
    // Lexicographic tie break: earlier parent, then lower candidate slot.
    #pragma unroll
    for(int k=8;k;k>>=1){
      float v=__shfl_xor_sync(Low,best,k,16);
      int j=__shfl_xor_sync(Low,id,k,16);
      if(v<best || (v==best && j<id)){id=j;best=v;}
    }
    int parent=id>>4;pred=id&15;path=best;
    #pragma unroll
    for(int p=0;p<=r;++p)if(id==p*16+col)open[p]=CUDART_INF_F;
    level=(depths>>(parent*3))&7;
    if(t==r)token_offset=level*16+pred;
    ++level;depths|=level<<(3*(r+1));
    index+=mult*parent;mult*=r+1;
  }
  if(t<7){
    if(defer)private_ids[7*b+t]=int(ids[112*b+token_offset]);
    else draft[7*b+t]=int(ids[112*b+token_offset]);
  }
  if(t<8)plan[8*b+t]=table[8*index+t];
  if(!t)topology[b]=index;
}

// target[b,physical_row] is an actual greedy argmax. Only the final winning
// target is a bonus. No commit occurs here; callers must consume path, not [:n].
template<bool Elect>
__global__ void verify7(const void* inputs,const uint4* plan,const void* target,const int* limit,
                        int* packet,int64_t* output,int* count,int input_bytes,int target_bytes){
  int b=blockIdx.x,t=threadIdx.x,idx=b*8+t;
  constexpr unsigned mask=255;
  unsigned meta=plan[idx].x,parent=meta&255,anc=(meta>>16)&255;
  int depth=(meta>>8)&255;
  int value;
  if constexpr (Elect) {
    const float2* pairs = (const float2*)target + b*32 + t;
    float2 win = pairs[0];
  #pragma unroll
    for(int r=1;r<4;++r){
      float2 next=pairs[r*8];
      if(next.x>win.x || (isnan(next.x)&&!isnan(win.x)))win=next;
    }
    value=int(win.y);
  } else {
    // Greedy fallback already elected one integer token per row.
    value = target_bytes == 8 ? int(((const int64_t*)target)[idx]) : ((const int*)target)[idx];
  }
  int input=input_bytes==8 ? int(((const int64_t*)inputs)[idx]) : ((const int*)inputs)[idx];
  int* trace=packet+34*b;
  trace[18+t]=value;
  if(t)trace[25+t]=input;
  int decision=__shfl_sync(mask,value,parent&7,8);
  bool hit=!t || decision==input;
  unsigned valid=__ballot_sync(mask,hit);
  unsigned winner=__ballot_sync(mask,(anc&valid)==anc && depth<limit[b]);
  int n=__popc(winner);
  if(!t){count[b]=n;trace[1]=n;}
  if(t>=n){trace[2+t]=-1;trace[10+t]=-1;output[idx]=-1;}
  if((winner>>t)&1u){trace[2+depth]=t;trace[10+depth]=value;output[8*b+depth]=value;}
}

// Dense rows in already addressed scratch. Stage all eight input rows BEFORE
// any aliasing write; no repeated src/dst copy hazards on a non-contiguous win.
__global__ void compact(const uint4* bank,uint4* live,int vectors,const int* path,const int* count){
  int b=blockIdx.y,u=blockIdx.x*32+(threadIdx.x&31),row=threadIdx.x>>5;
  __shared__ uint4 plane[8][32];
  if(u<vectors)plane[row][u&31]=bank[(b*8+row)*vectors+u];
  __syncthreads();
  if(u<vectors && row<count[b])live[(b*8+row)*vectors+u]=plane[path[8*b+row]][u&31];
}

extern "C" int make_plan_v13(int n,const int64_t* ids,const float* scores,const uint4* table,
                         int64_t* draft,uint4* plan,int* topology,const bool* active,
                         int64_t* private_ids,const int32_t* defer_flag,cudaStream_t stream){
  select7<<<n,256,0,stream>>>(ids,scores,table,draft,plan,topology,active,private_ids,defer_flag);
  return cudaGetLastError();
}
extern "C" int verify(int n,int ib,int tb,const void* draft,const uint4* plan,const void* target,
    const int* limit,int* packet,int64_t* output,int* count,cudaStream_t stream){
  verify7<true><<<n,8,0,stream>>>(draft,plan,target,limit,packet,output,count,ib,tb);
  return cudaGetLastError();
}
extern "C" int verify_ids(int n,int ib,int tb,const void* draft,const uint4* plan,const void* target,
    const int* limit,int* packet,int64_t* output,int* count,cudaStream_t stream){
  verify7<false><<<n,8,0,stream>>>(draft,plan,target,limit,packet,output,count,ib,tb);
  return cudaGetLastError();
}
extern "C" int collect_rows(int n,int vectors,const uint4* bank,uint4* live,const int* path,
                            const int* count,cudaStream_t stream){
  compact<<<dim3((vectors+31)/32,n),256,0,stream>>>(bank,live,vectors,path,count);
  return cudaGetLastError();
}
}
