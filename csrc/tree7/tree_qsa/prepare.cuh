// Included inside namespace prism, after the original norm and main_row code.
using namespace tree7;

// Warp d consumes *old* destinations saved for depth d and writes the new ones.
// Never use the next plan to interpret the previous path, or vice versa.
__device__ __forceinline__ void arm(Bank* bank,Cache live,Metadata m,int d,int lane){
    int root=m.logical[0], dest=root+d;
    unsigned info=m.plan[d].x, depth=(info>>8)&255, mask=(info>>16)&255;
    if(lane<3) bank->pos[lane][d]=m.pos[lane*m.pos_stride]+depth;
    if(!lane) {
      unsigned entry=0;
      #pragma unroll
      for(unsigned i=1;i<8;++i) {
        int level=__popc(mask&((1u<<i)-1));
        if(mask&(1u<<i)) entry|=i<<(4*level);
      }
      bank->route[d]=entry;
      bank->logical[d]=root+depth;
      bank->main_slot[d]=m.main_table[dest/64]*64+dest%64;
      bank->raw_slot[d]=m.raw_table[0]*16+dest%16;
      int group=dest/4;
      bank->group_slot[d]=(dest%4==3) ? m.group_table[group/live.page]*live.page+group%live.page : -1;
    }
}

template<bool Next>
__device__ __forceinline__ void publish_depth(Bank* bank, Cache live, const int* path, const int* count, Metadata m) {
  const int d=blockIdx.x, lane=threadIdx.x;
  bool accepted=d<count[0] && bank->pending[d];
  __syncwarp();
  if(accepted) {
    int src=path[d], slot=bank->main_slot[d], closed=bank->group_slot[d];
    int offset=(slot/64)*33280+(slot%64)*256;
    reinterpret_cast<uint2*>(live.k+offset)[lane]=reinterpret_cast<uint2*>(bank->k+src*256)[lane];
    reinterpret_cast<uint2*>(live.v+offset)[lane]=reinterpret_cast<uint2*>(bank->v+src*256)[lane];
    if(!lane) {
      int scale=(slot/64)*8320+slot%64;
      live.ks[scale]=bank->ks[src]; live.vs[scale]=bank->vs[src];
    }
    uint2* raw=reinterpret_cast<uint2*>(live.ring(bank->raw_slot[d]));
    const uint2* input=reinterpret_cast<const uint2*>(bank->raw[src]);
    raw[lane]=input[lane];
    if(lane<3) raw[32+lane]=input[32+lane];
    if(closed>=0) reinterpret_cast<uint2*>(live.key(closed))[lane]=
        reinterpret_cast<const uint2*>(bank->group[src])[lane];
    __syncwarp();
  }
  if(!lane) bank->pending[d]=Next;
  if constexpr(Next) {
    arm(bank,live,m,d,lane);
  }
}

#include "publish10.cuh"

struct Side {
  const half *x,*qw,*kw,*cs;
  half *iq;
  int stride, rows;
};

// One independent ratio-4 reduction per closing physical row. No CTA reads
// another CTA's writes: in-tree raw K comes directly from the side projection.
template<bool Short>
__device__ void index_row(Bank* bank,Cache live,Metadata m,Side side,int t) {
  int lane=threadIdx.x&31, warp=threadIdx.x>>5;
  const half* row=side.x+side.stride*t;
  if(warp==0) {
    reinterpret_cast<uint2*>(bank->raw[t])[lane]=__ldg(reinterpret_cast<const uint2*>(row+512)+lane);
    if(lane<3) reinterpret_cast<int64_t*>(bank->raw[t]+128)[lane]=tree7::coordinate(m,lane,t);
    return;
  }
  bool key=warp==1;
  int64_t pt,ph,pw;
  float x[4]={};
  half* out;
  if(key) {
    if(((m.logical[0]+tree7::level(m,t))&3)!=3) return;
    const int8_t* refs=reinterpret_cast<const int8_t*>(&m.plan[t].y);
    int root=m.logical[0], base=m.raw_table[0]*16;
    #pragma unroll
    for(int i=0;i<4;++i) {
      int src=refs[i];
      const half* v=src<0 ? live.ring(base+(root+src)%16) : side.x+src*side.stride+512;
      #pragma unroll
      for(int j=0;j<4;++j) x[j]=__fadd_rn(x[j],__half2float(v[lane+32*j]));
    }
    #pragma unroll
    for(int j=0;j<4;++j) x[j]=__half2float(__float2half_rn(x[j]*0.25f));
    int first=refs[0];
    if(first<0) {
      const int64_t* tail=reinterpret_cast<const int64_t*>(live.ring(base+(root+first)%16)+128);
      int64_t last=side.rows-1;
      pt=min(max(tail[0],int64_t(0)),last);
      ph=min(max(tail[1],int64_t(0)),last);
      pw=min(max(tail[2],int64_t(0)),last);
    } else {
      pt=tree7::coordinate(m,0,first); ph=tree7::coordinate(m,1,first); pw=tree7::coordinate(m,2,first);
    }
    out=bank->group[t];
  } else {
    if constexpr(Short) return;
    if(warp>=6) return;
    int head=warp-2;
    #pragma unroll
    for(int j=0;j<4;++j) x[j]=__half2float(row[head*128+lane+32*j]);
    pt=tree7::coordinate(m,0,t); ph=tree7::coordinate(m,1,t); pw=tree7::coordinate(m,2,t);
    out=side.iq+(t*4+head)*128;
  }
  half a,b,c,d;
  norm_rope_d128<true>(x[0],x[1],x[2],x[3],pt,ph,pw,side.cs,64,
                       key?side.kw:side.qw,1.e-6f,true,11,10,a,b,c,d);
  out[lane]=a; out[lane+32]=b; out[lane+64]=c; out[lane+96]=d;
}

template<bool Short>
__global__ void prepare(Bank* bank, Cache live, Metadata m, Main b, Side side,bool committed) {
  int i=blockIdx.x;
  if(committed && i<8){
    if(threadIdx.x>=32)return;
    if(!threadIdx.x)bank->pending[i]=1;
    arm(bank,live,m,i,threadIdx.x);
    return;
  }
  if(committed)i-=8;
  if(i<48) {
    main_row(b,m,i/6,i%6);
  } else if(i<56) {
    index_row<Short>(bank,live,m,side,i-48);
  } else if constexpr(Short) {
    int row=(i-56)/8, col=(i%8)*256+threadIdx.x;
    int* dst=b.selected+row*b.stride_out;
    dst[col]=col<=m.logical[0]+tree7::level(m,row) ? col:-1;
    if(col<3) dst[2048+col]=-1;
  }
}
