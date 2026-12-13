#include <cuda_runtime.h>
#include <stdint.h>
struct Feed {
 int64_t *pos; int *lens,*ids; int64_t *logits; int *exp_req,*local,*map,*computed; int64_t *last,*draft,*rope;int *delta,*context,*query,*tokens;
 int **src,**dst; int64_t *stride; int *sizes,*bs;bool *enabled;int64_t *slots;
 int *col,*accepted,*prev,*bias,*batch,*rep,*verified,*side,*replay,*choice,*checkpoint,*ckslot,*plain,*plainmap,*plainslot,**mamba,*dec;
 int **gdn; bool *mask;int *cu,*acc,*select,*ple;bool *ple_mask;int *ple_cu,*ple_acc;
 int *canon,*req0;int64_t *offset0,*slot0;int *work,*req1;int64_t *offset1,*slot1;
};
// M8 TP4, 3-axis RoPE. All consumers derive logical positions from the
// same read-only prefix; no cross-CTA flag or dependence on the new tables.
__device__ __forceinline__ int lookup(const Feed &a,int g,int r,int j){
  int n=a.sizes[g*8+r];
  if(j<n)return a.src[g][r*a.stride[g]+j];
  return a.dst[g][j];  // untouched padding beyond the gathered prefix
}
__global__ void step(Feed a){
 int t=threadIdx.x,c=blockIdx.x;
 if(c>=16){
    int i=(c-16)*256+t+8;
    if(i<7*8192 && (i&8191)>=8)a.slots[i]=-1;
    return;
 }
 int r=*a.map,p=a.computed[r],end=p+8,b=(end-1)>>11;
 if(c<7){
    int n=a.sizes[c*8+r],stride=a.stride[c];
    for(int i=t;i<n;i+=256)a.dst[c][i]=a.src[c][stride*r+i];
    if(t<8){int bs=a.bs[c],v=p+t; a.slots[c*8192+t]=a.enabled[c]?int64_t(a.src[c][stride*r+v/bs])*bs+v%bs:-1;}
 }else if(c==7){
    if(t<8){a.pos[t]=p+t;a.lens[t]=t?0:end;a.logits[t]=t;a.exp_req[t]=r;a.local[t]=t;a.ids[t]=t?a.draft[r*7+t-1]:a.last[r];}
    if(t<24)a.rope[(t>>3)*8193+(t&7)]=p+(t&7)+a.delta[r];
    if(t<2){a.context[t]=p+t<2?248044:a.tokens[r*262144+p+t-2];a.query[t]=8*t;}
 }else if(c==8){
    __shared__ int count;
    if(!t){
      int old=a.col[r],acc=a.accepted[r];if(old==-2)old=(p+2047)/2048-1;
      a.prev[r]=old;a.bias[r]=max(acc-1,0);a.col[r]=b;
      if(old>=0 && old!=b){acc=1;a.accepted[r]=1;}
      count=acc;*a.batch=acc;
      int replay=a.verified[r]?a.rep[r]:0,s=a.side[r]^1;
      a.side[r]=s;a.verified[r]=1;*a.replay=replay;*a.choice=2*r+s;
      int full=end&~2047,small=end&~63,parity=(small>>6)&1;
      bool f=full>p && full!=end,start=replay>0 && p>0 && !(p&2047);
      bool d=small>p && (small&2047) && a.dec[r*2+parity]>=0;
      *a.checkpoint=f?full-p-1:(d?small-p-1:-1);
      #pragma unroll
      for(int g=0;g<4;g++)a.ckslot[8*g]=(f||start)?a.mamba[g][128*r+(f?full:p)/2048-1]:(d?a.dec[(g*8+r)*2+parity]:-1);
    }
    if(t<8){if(t){a.replay[t]=0;a.choice[t]=0;a.checkpoint[t]=-1;}a.plain[t]=0;a.plainmap[t]=0;}
    if(t<32){if(t&7)a.ckslot[t]=-1;a.plainslot[t]=-1;}
    __syncthreads();
    if(t<8){a.mask[t]=!t;a.acc[t]=a.select[t]=t?1:count;}
    if(t<=8)a.cu[t]=t?8:0;
    if(!t){*a.ple=lookup(a,5,r,b);*a.ple_mask=true;*a.ple_acc=count;a.ple_cu[0]=0;a.ple_cu[1]=8;}
 }else if(c<12){
    if(t<64)a.gdn[c-9][t]=t<8 && b+t<128?lookup(a,c-7,r,b+t):-1;
 }else if(c==12){
    if(t<128){int v=lookup(a,0,r,t*32);a.canon[t]=v>=0?v/32:(v-31)/32;}
    if(t<8){
        int v=p+t,raw=lookup(a,0,r,(v>>11)*32),circ=lookup(a,1,r,0);
        a.req0[t]=a.req1[t]=0;a.offset0[t]=a.offset1[t]=v;
        a.slot0[t]=((v&3)==3 && raw>=0 && a.enabled[0] && a.src[0][4096*r+v/a.bs[0]]>=0)?int64_t(raw/32)*512+((v>>2)&511):-1;
        a.slot1[t]=circ>=0?int64_t(circ)*16+(v&15):-1;
    }
    if(t<4)a.work[t]=t==3;
 }
}
extern "C" int launch(Feed *a,cudaStream_t s){step<<<240,256,0,s>>>(*a);return cudaGetLastError();}
