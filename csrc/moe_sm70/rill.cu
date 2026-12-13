// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Skinny NVFP4/MXFP4 GEMM and grouped MoE kernels for SM70/SM75, taken from
// dnv2003/v100-skinny (MIT) with the grouped MoE kernel and the MXFP4 scale
// mode added by its contributors. See LICENSE.v100-skinny in this directory
// for the retained MIT notice.
//
// Weights are prepacked once at load into mma.m8n8k4 fragment order
// ([tile N/32][group K/16][lane 32] x 8B codes, one scale byte per lane and
// scale group); the permutation lives in
// vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py.

// Modified for fixed M8 W13. Reuse only the source scale decoding and MMA primitives.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
namespace rill {
// Decode a pair of raw FP8-E4M3 scale bytes from a packed uint32_t and scale
// both by gm2 in a single HMUL2 (100% bit-exact to two scalar byte decodes).
template<bool Broadcast>
__device__ __forceinline__ void decode_s4_pair_scaled(uint32_t s4, int pair_idx,
                                                      half2 gm2, half2& out0,
                                                      half2& out1) {
  const unsigned p = (pair_idx == 0) ? __byte_perm(s4, 0u, 0x4140u)
                                     : __byte_perm(s4, 0u, 0x4342u);
  // All 1,342,177,280 checkpoint bytes are in [1,126]. Byte 7 is
  // clear, including before QPN pack; there is no sign bit to relocate.
  const unsigned v = p << 7;
  const half2 sc = __hmul2(*reinterpret_cast<const half2*>(&v), gm2);
  if constexpr(Broadcast){
    out0=__low2half2(sc);out1=__high2half2(sc);
    return;
  }
  const unsigned sc_u = *reinterpret_cast<const unsigned*>(&sc);
  const unsigned u0 = __byte_perm(sc_u, 0u, 0x1010u);
  const unsigned u1 = __byte_perm(sc_u, 0u, 0x3232u);
  out0 = *reinterpret_cast<const half2*>(&u0);
  out1 = *reinterpret_cast<const half2*>(&u1);
}

// Alternative e2m1 decoder derived from TurboMind's cvt_f16x8_e2m1
// (Apache-2.0; 1Cat-vLLM csrc/sm70_turbomind/lmdeploy/src/turbomind/
// kernels/attention/quantization.h). Shifts sign/EM bits into fp16
// positions; the 2^14 exponent re-bias is folded into the caller's
// scale, so no extra multiply. Output half2 pairing is INTERLEAVED:
// out[i] holds codes (i, i+4) of the 8-code word.
__device__ __forceinline__ void dequant8_tm(unsigned q, half2 sc2p,
                                            half2 out[4]) {
  // 11-op PRMT+LOP3 formulation (100% bit-identical to shift+mask for all q).
  const unsigned xe1 = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0E0E0E0Eu);
  const unsigned xo = (q & 0x80808080u) | ((q >> 3) & 0x0E0E0E0Eu);
  unsigned v0 = __byte_perm(xe1, 0u, 0x2404u);
  unsigned v1 = __byte_perm(xo, 0u, 0x2404u);
  unsigned v2 = xe1 & 0xFF00FF00u;
  unsigned v3 = xo & 0xFF00FF00u;
  out[0] = __hmul2(*reinterpret_cast<half2*>(&v0), sc2p);
  out[1] = __hmul2(*reinterpret_cast<half2*>(&v1), sc2p);
  out[2] = __hmul2(*reinterpret_cast<half2*>(&v2), sc2p);
  out[3] = __hmul2(*reinterpret_cast<half2*>(&v3), sc2p);
}

// ---------------------------------------------------------------------------
// QPN kernel: Volta-native four-quadpair mma.m8n8k4, M 1..16.
//
// The quadpairs split the N dimension: one warp instruction = four
// independent 8x8x4 MMAs sharing a single 8x4 activation A tile (the A
// fragment map depends only on lane-position inside the quadpair, so
// QP-sibling lanes hold identical A registers). MT template = number of
// 8-row A tiles (MT=2 decodes B once for M 9..16). Weights arrive
// PREPACKED in fragment order ([tile N/32][group K/16][lane 32] x 8B,
// nibbles pre-interleaved so dequant8_tm's (i, i+4) output IS the
// adjacent-k B register pair), built once at weight load by qpn_prepack in
// vllm/model_executor/layers/fused_moe/experts/skinny_sm70_moe.py.
// No smem in the main loop, no barriers except the cross-warp K-reduce
// at output (CTA = 4 warps splitting K to keep the grid at N/32).
// ---------------------------------------------------------------------------

#define SKINNY_MMA_8N8K4(C, A0, A1, B0, B1)                         \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// Fine-grained interleaved gate+up dequant + HMMA: eliminates back-to-back
// HMMA accumulator RAW hazards on cg/cu and overlaps B[2..3] dequant with
// B[0..1] HMMA (100% bit-exact to sequential dequant8_tm + HMMA).
__device__ __forceinline__ void dequant8_tm_dual_mma_fine(
    unsigned qg, half2 scg, unsigned qu, half2 scu, uint4 a, float cg[8],
    float cu[8]) {
  const unsigned xeg = ((qg << 4) & 0x80808080u) | ((qg << 1) & 0x0E0E0E0Eu);
  const unsigned xog = (qg & 0x80808080u) | ((qg >> 3) & 0x0E0E0E0Eu);
  const unsigned xeu = ((qu << 4) & 0x80808080u) | ((qu << 1) & 0x0E0E0E0Eu);
  const unsigned xou = (qu & 0x80808080u) | ((qu >> 3) & 0x0E0E0E0Eu);

  unsigned vg0 = __byte_perm(xeg, 0u, 0x2404u);
  unsigned vg1 = __byte_perm(xog, 0u, 0x2404u);
  unsigned vu0 = __byte_perm(xeu, 0u, 0x2404u);
  unsigned vu1 = __byte_perm(xou, 0u, 0x2404u);
  half2 bg0 = __hmul2(*reinterpret_cast<half2*>(&vg0), scg);
  half2 bg1 = __hmul2(*reinterpret_cast<half2*>(&vg1), scg);
  half2 bu0 = __hmul2(*reinterpret_cast<half2*>(&vu0), scu);
  half2 bu1 = __hmul2(*reinterpret_cast<half2*>(&vu1), scu);

  SKINNY_MMA_8N8K4(cg, a.x, a.y, *reinterpret_cast<const unsigned*>(&bg0),
                   *reinterpret_cast<const unsigned*>(&bg1));
  SKINNY_MMA_8N8K4(cu, a.x, a.y, *reinterpret_cast<const unsigned*>(&bu0),
                   *reinterpret_cast<const unsigned*>(&bu1));

  unsigned vg2 = xeg & 0xFF00FF00u;
  unsigned vg3 = xog & 0xFF00FF00u;
  unsigned vu2 = xeu & 0xFF00FF00u;
  unsigned vu3 = xou & 0xFF00FF00u;
  half2 bg2 = __hmul2(*reinterpret_cast<half2*>(&vg2), scg);
  half2 bg3 = __hmul2(*reinterpret_cast<half2*>(&vg3), scg);
  half2 bu2 = __hmul2(*reinterpret_cast<half2*>(&vu2), scu);
  half2 bu3 = __hmul2(*reinterpret_cast<half2*>(&vu3), scu);

  SKINNY_MMA_8N8K4(cg, a.z, a.w, *reinterpret_cast<const unsigned*>(&bg2),
                   *reinterpret_cast<const unsigned*>(&bg3));
  SKINNY_MMA_8N8K4(cu, a.z, a.w, *reinterpret_cast<const unsigned*>(&bu2),
                   *reinterpret_cast<const unsigned*>(&bu3));
}

// H=2048, 8 tokens, 8 unique routes per token, I=128, 256 experts.
// Each warp owns the original 256-wide K partial; no reassociation across K.
struct Args {
  const uint4* __restrict__ x;
  const uint4* __restrict__ codes;
  const unsigned* __restrict__ scales;
  const float* __restrict__ global;
  const int* __restrict__ perm;
  const int* __restrict__ gids;
  const int* __restrict__ goff;
  half* __restrict__ out;
};

__device__ __forceinline__ void dot8(float (&c)[8],const uint4 a,unsigned code,half2 scale) {
  half2 w[4];
  dequant8_tm(code,scale,w);
  const unsigned* b=reinterpret_cast<const unsigned*>(w);
  SKINNY_MMA_8N8K4(c,a.x,a.y,b[0],b[1]);
  SKINNY_MMA_8N8K4(c,a.z,a.w,b[2],b[3]);
}

template<bool Interleave>
__device__ __forceinline__ void both(float (&g)[8],float (&u)[8],uint4 a,unsigned qg,unsigned qu,half2 sg,half2 su){
  if constexpr(Interleave)dequant8_tm_dual_mma_fine(qg,sg,qu,su,a,g,u);
  else {dot8(g,a,qg,sg);dot8(u,a,qu,su);}
}

// Each output pair is a vector of {gate0, up0, gate1, up1}. A row-odd XOR
// swaps the low/high N=4 stripes so that adjacent row owners can store together.
template<int N,int Fragment>
__device__ __forceinline__ void scatter(float2* plane,int row,int col,const float (&g)[8],const float (&u)[8]){
  const int pos=(row+(Fragment&2))*N+(col^(Fragment&4));
  *reinterpret_cast<float4*>(plane+pos)=make_float4(g[Fragment],u[Fragment],g[Fragment+1],u[Fragment+1]);
}

template<int N>
__device__ __forceinline__ void pack(float2* plane,int row,int col,int count,const float (&g)[8],const float (&u)[8]){
  if(row<count){scatter<N,0>(plane,row,col,g,u);scatter<N,4>(plane,row,col,g,u);}
  if(row+2<count){scatter<N,2>(plane,row,col,g,u);scatter<N,6>(plane,row,col,g,u);}
}

__device__ __forceinline__ half activate(float g,float u){
  float gf=__half2float(__float2half_rn(g));
  float uf=__half2float(__float2half_rn(u));
  return __float2half_rn(__fdividef(gf,1.f+__expf(-gf))*uf);
}

template<int N,bool Reuse>
__device__ __forceinline__ void sum(int route,const Args& a,int beg,int count,int base,const float2* partial){
  const int t=threadIdx.x,row=t/N,lane=t%N;
  int slot;
  if constexpr(Reuse)slot=__shfl_sync(0xffffffffu,route,(row&3)|((row&4)<<2));
  if(row<count){
    if constexpr(!Reuse)slot=__ldg(a.perm+beg+row);
    float g=0.f,u=0.f;
#pragma unroll
    for(int w=0;w<8;w++){
      float2 v=partial[(8*w+row)*N+(lane^((row&1)*4))];
      g=__fadd_rn(g,v.x);u=__fadd_rn(u,v.y);
    }
    a.out[slot*128+base+lane]=activate(g,u);
  }
}

// Keep native vector loads. Give each active CTA enough registers to hold the
// next window; unused grid entries never enter the loop.
// N=16: QP0/1 and QP2/3 compute the same 16 columns on consecutive
// 256-wide K splits. Twice the CTA count at half the threads per CTA.
template<bool Keep,class T>
__device__ __forceinline__ T fetch(const T* p){
  if constexpr(Keep)return __ldg(p);
  else return __ldcs(p);
}
// N=8 maps four quad pairs onto four consecutive K splits of *one*
// 8-column band. Shares all weights, output slots and rounding with N=16.
template<int N,int Blocks,int Depth,int Broadcast,int Reuse,int Keep>
__global__ __launch_bounds__(8*N,Blocks) void w13(const Args a){
  __shared__ __align__(16) float2 partial[8*8*N];
  const int grp=blockIdx.y,base=blockIdx.x*N,tile=base/32;
  const int beg=__ldg(a.goff+grp),count=__ldg(a.goff+grp+1)-beg;
  const int e=__ldg(a.gids+grp);
  if(!count)return;
  const int lane=threadIdx.x&31;
  const int w=(threadIdx.x>>5)*(32/N)+((lane>>2)&3)/(N/8);
  const int b_lane=(lane&(16|(N/2-1)))+((base&31)>>1);
  const int r=(lane&3)+(lane>>4)*4;
  const int tilew=(e*4+tile)*8+w;
  const uint4* q=a.codes+tilew*512+b_lane;
  const unsigned* s=a.scales+tilew*256+b_lane;
  const int route=__ldg(a.perm+beg+(r<count?r:0)),tok=route>>3;
  const uint4* x=a.x+tok*256+w*32;
  const half2 gm=__float2half2_rn(__ldg(a.global+e)*4194304.f);
  uint4 code[Depth];unsigned scale[Depth/2];
#pragma unroll
  for(int j=0;j<Depth;j++)code[j]=fetch<Keep>(q+32*j);
#pragma unroll
  for(int j=0;j<Depth/2;j++)scale[j]=fetch<Keep>(s+32*j);
  float g[8]={},u[8]={};
#pragma unroll
  for(int k=0;k<16;k++){
    uint4 z=code[k%Depth];
    unsigned f=scale[(k/2)%(Depth/2)];
    if(k+Depth<16){
      code[k%Depth]=fetch<Keep>(q+32*(k+Depth));
      if(k&1)scale[(k/2)%(Depth/2)]=fetch<Keep>(s+32*((k+Depth)/2));
    }
    uint4 a0=__ldg(x+2*k),a1=__ldg(x+2*k+1);
    half2 sg,su;
    decode_s4_pair_scaled<Broadcast>(f,k&1,gm,sg,su);
    both<false>(g,u,a0,z.x,z.z,sg,su);
    both<false>(g,u,a1,z.y,z.w,sg,su);
  }
  const int row=(lane&1)+(lane>>4)*4;
  const int col=((lane&((N/2)-4))*2+(lane&2))^((lane&1)*4);
  pack<N>(partial+w*8*N,row,col,count,g,u);
  __syncthreads();
  sum<N,Reuse>(route,a,beg,count,base,partial);
}


struct Plan { void (*kernel)(Args); int n; };
static const Plan plans[]={{w13<16,6,4,0,0,0>,16},{w13<16,6,4,1,0,0>,16},{w13<16,6,4,1,1,0>,16},{w13<16,6,4,1,1,1>,16},{w13<16,5,8,1,1,0>,16},{w13<16,6,2,1,1,0>,16},{w13<8,12,4,1,1,0>,8},{w13<8,10,8,1,1,0>,8},{w13<8,12,4,1,0,1>,8},{w13<32,3,4,1,1,0>,32}};
}
extern "C" int start_w13(int mode,rill::Args a,cudaStream_t stream){
  auto p=rill::plans[mode-1];
  void* args[]={&a};
  return cudaLaunchKernel((const void*)p.kernel,dim3(128/p.n,64),dim3(p.n*8),args,0,stream);
}
extern "C" int seats(int mode){
  auto p=rill::plans[mode-1];
  int blocks=0;
  auto status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,p.kernel,p.n*8,0);
  return status==cudaSuccess?blocks:-int(status);
}
