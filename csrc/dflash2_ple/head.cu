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
__device__ __forceinline__ void dot8(float (&c)[8],const uint4 a,unsigned code,half2 scale) {
  half2 w[4];
  dequant8_tm(code,scale,w);
  const unsigned* b=reinterpret_cast<const unsigned*>(w);
  SKINNY_MMA_8N8K4(c,a.x,a.y,b[0],b[1]);
  SKINNY_MMA_8N8K4(c,a.z,a.w,b[2],b[3]);
}


template<int W,int depth>
__global__ void coarse(const uint4* x,const uint4* code,const unsigned* scale,float global,half* y){
 int n=blockIdx.x,l=threadIdx.x&31,w=threadIdx.x>>5,r=(l&3)+(l>>4)*4;
 constexpr int K=64/W;
 const uint4* q=code+n*2048+l+w*K*32;
 const unsigned* s=scale+n*1024+l+w*K*16;
 const uint4* a=x+(r==7?0:r)*256+w*K*4;
 half2 gm=__float2half2_rn(global*4194304.f);float c[8]={};
 #pragma unroll 1
 for(int i=0;i<K;i+=depth){
    uint4 z[depth];unsigned f[depth/2];
    #pragma unroll
    for(int j=0;j<depth;j++)z[j]=__ldcs(q+(i+j)*32);
    #pragma unroll
    for(int j=0;j<depth/2;j++)f[j]=__ldcs(s+(i/2+j)*32);
    #pragma unroll
    for(int j=0;j<depth;j++){
       half2 h,b;decode_s4_pair_scaled<true>(f[j/2],j&1,gm,h,b);
       const uint4* p=a+(i+j)*4;
       dot8(c,__ldg(p),z[j].x,h);dot8(c,__ldg(p+1),z[j].y,h);
       dot8(c,__ldg(p+2),z[j].z,b);dot8(c,__ldg(p+3),z[j].w,b);
    }
 }
 __shared__ float2 sm[W][4][32];
 #pragma unroll
 for(int j=0;j<4;j++)sm[w][j][l]=make_float2(c[2*j],c[2*j+1]);
 __syncthreads();
 if(w<4){
   float2 t=sm[0][w][l];
   #pragma unroll
   for(int j=1;j<W;j++){float2 v=sm[j][w][l];t.x+=v.x;t.y+=v.y;}
   int row=(l&1)+(w&1)*2+(l>>4)*4,col=n*32+((l>>2)&3)*8+(w>>1)*4+(l&2);
   if(row<7)((half2*)y)[(row*62080+col)/2]=__floats2half2_rn(t.x,t.y);
 }
}
extern "C" int launch(int mode,const uint4* x,const uint4* code,const unsigned* scale,float g,half* y,cudaStream_t st){
 #define GO(m,w,d) if(mode==m)coarse<w,d><<<1940,w*32,0,st>>>(x,code,scale,g,y)
 GO(1,4,4);GO(2,4,8);GO(3,4,16);GO(4,8,4);GO(5,8,8);GO(6,16,4);
 return cudaGetLastError();
}
}
