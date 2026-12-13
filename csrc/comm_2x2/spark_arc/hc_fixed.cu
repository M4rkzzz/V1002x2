// SM70: one independent warp owns one physical cuBLAS K split and 32
// columns. The final split has exactly two 64-column tiles for both widths.
// The instruction order within each accumulator must stay identical to the
// checkpoint reference. No two simultaneous partial sums for a given split.
#include "volta_pipe.cuh"

template<int N, int Window>
__global__ void down_pipe(const uint4* __restrict__ a, const uint4* __restrict__ w,
                           float* __restrict__ sums) {
  constexpr int Parts = N==272 ? 22:19;
  constexpr int Length = N==272 ? 48:56;
  const int lane=threadIdx.x, group=(lane>>2)&3;
  const int z=blockIdx.x;
  const int tile=blockIdx.y;
  const int r=(lane&3) | ((lane&16)>>2);
  const int n0=tile*32+group*8;
  const uint4* ax=a + r*1024+z*Length;
  const uint4* bw=w + ((n0<N?n0:0)+r)*1024+z*Length;
  float d[8]={};
  if (z==Parts-1) pipe_mma<16,Window>(d,ax,bw);
  else pipe_mma<Length,Window>(d,ax,bw);
  if (n0<N) {
#pragma unroll
    for (int e=0; e<8; e+=2) {
      const int row = (e&2) | ((lane&16)>>2) | (lane&1);
      const int col = n0 + (lane&2) + (e&4);
      *reinterpret_cast<float2*>(sums+(z*8+row)*N+col) = make_float2(d[e],d[e+1]);
    }
  }
}

__device__ __forceinline__ half activate(float v) {
  const float x = __half2float(__float2half_rn(v)) * .25f;
  float e, inv;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-x*1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.f+e));
  return __float2half_rn(x*inv);
}

template <int N, bool Raw>
__global__ void finish_down(const float* __restrict__ sums, half* __restrict__ out,
                            half* __restrict__ inj) {
  constexpr int Parts = N==272 ? 22:19;
  const int idx=blockIdx.x*32+threadIdx.x;
  float x=sums[idx];
#pragma unroll
  for (int z=1; z<Parts; ++z) x=__fadd_rn(x, sums[z*8*N+idx]);
  if constexpr (Raw) out[idx]=__float2half_rn(x);
  else {
    const int r=idx/N, c=idx%N;
    if (c < 256) out[r*256+c]=activate(x);
    else if (c<260) inj[r*4+c-256]=__float2half_rn(x);
  }
}

template <int N>
static void run(const uint4* a,const uint4* w,float* sum,half* out,half* inj,
                cudaStream_t stream,int mode,int raw) {
  constexpr int Parts = N==272 ? 22:19;
  constexpr int Tiles = (N+31)/32;
  dim3 grid(Parts,Tiles);
  switch (mode) {
    case 1: down_pipe<N,4><<<grid,32,0,stream>>>(a,w,sum); break;
    case 2: down_pipe<N,8><<<grid,32,0,stream>>>(a,w,sum); break;
    case 3: down_pipe<N,12><<<grid,32,0,stream>>>(a,w,sum); break;
    case 4: down_pipe<N,16><<<grid,32,0,stream>>>(a,w,sum); break;
  }
  if (raw) finish_down<N,true><<<8*N/32,32,0,stream>>>(sum,out,inj);
  else finish_down<N,false><<<8*N/32,32,0,stream>>>(sum,out,inj);
}

// Preserve the exploratory kernel's test ABI for comparisons of every split.
extern "C" void down_launch(const uint4* a, const uint4* w, float* sums, const int*,
                            half* out, half* inj, cudaStream_t stream, int n, int,
                            int mode, int raw) {
  if (n==272) run<272>(a,w,sums,out,inj,stream,mode,raw);
  else run<256>(a,w,sums,out,inj,stream,mode,raw);
}
