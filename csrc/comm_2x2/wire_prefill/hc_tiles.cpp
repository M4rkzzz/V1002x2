// Retain the full M=2048 vLLM cuBLASLt algorithm when dispatching a row tile.
// The FP32 split count and order must not depend on which slice is ready.
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <cassert>

#define TILE_CHECK(op) do {auto result=(op); if (result!=0) throw std::runtime_error("HC tile error " + std::to_string(int(result)) + " at " + std::to_string(__LINE__));} while(0)

namespace hc_tile {
constexpr int K=8192, N=272, Full=2048;
constexpr uint64_t Workspace=8519680;
struct Projection {
  cublasLtHandle_t h;
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t w,x,y;
  cublasLtMatmulHeuristicResult_t pick;
  int rows;
  Projection(int m):rows(m) {
    TILE_CHECK(cublasLtCreate(&h));
    TILE_CHECK(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t t=CUBLAS_OP_T;
    TILE_CHECK(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&t,sizeof(t)));
    TILE_CHECK(cublasLtMatrixLayoutCreate(&w,CUDA_R_16F,K,N,K));
    TILE_CHECK(cublasLtMatrixLayoutCreate(&x,CUDA_R_16F,K,m,K));
    TILE_CHECK(cublasLtMatrixLayoutCreate(&y,CUDA_R_16F,N,m,N));
    cublasLtMatmulPreference_t pref;
    TILE_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    const uint32_t fp32=CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    TILE_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&Workspace,sizeof(Workspace)));
    TILE_CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,&fp32,sizeof(fp32)));
    int count=0;
    TILE_CHECK(cublasLtMatmulAlgoGetHeuristic(h,op,w,x,y,y,pref,1,&pick,&count));
    assert(count==1);
    TILE_CHECK(cublasLtMatmulPreferenceDestroy(pref));
  }
  ~Projection() {
    cublasLtMatrixLayoutDestroy(w); cublasLtMatrixLayoutDestroy(x); cublasLtMatrixLayoutDestroy(y);
    cublasLtMatmulDescDestroy(op); cublasLtDestroy(h);
  }
  int attr(cublasLtMatmulAlgoConfigAttributes_t key) const {
    int v; size_t len;
    TILE_CHECK(cublasLtMatmulAlgoConfigGetAttribute(&pick.algo,key,&v,sizeof(v),&len));
    return v;
  }
  void apply(const half* a, const half* b, half* out, void* workspace, cudaStream_t stream,
             const cublasLtMatmulAlgo_t& algo) {
    const float one=1,zero=0;
    TILE_CHECK(cublasLtMatmul(h,op,&one,b,w,a,x,&zero,out,y,out,y,&algo,workspace,Workspace,stream));
  }
};

}  // namespace hc_tile

#ifdef TILE_PROBE
using namespace hc_tile;
#include <random>
#include <vector>
#include <cstring>
int main() {
  Projection full(Full);
  half *a,*b,*y,*ref;
  void* tmp;
  TILE_CHECK(cudaMalloc(&a,Full*K*2)); TILE_CHECK(cudaMalloc(&b,N*K*2));
  TILE_CHECK(cudaMalloc(&y,Full*N*2)); TILE_CHECK(cudaMalloc(&ref,Full*N*2)); TILE_CHECK(cudaMalloc(&tmp,Workspace));
  std::mt19937 gen(1265);
  std::normal_distribution<float> normal;
  std::vector<half> input(Full*K),w(N*K),got(Full*N),want(Full*N);
  for (auto& v:input) v=__float2half(normal(gen));
  for (auto& v:w) v=__float2half(normal(gen)*.015625f);
  TILE_CHECK(cudaMemcpy(a,input.data(),input.size()*2,cudaMemcpyHostToDevice));
  TILE_CHECK(cudaMemcpy(b,w.data(),w.size()*2,cudaMemcpyHostToDevice));
  full.apply(a,b,ref,tmp,nullptr,full.pick.algo);
  TILE_CHECK(cudaMemcpy(want.data(),ref,want.size()*2,cudaMemcpyDeviceToHost));
  cudaEvent_t start,stop;
  TILE_CHECK(cudaEventCreate(&start));TILE_CHECK(cudaEventCreate(&stop));
  for (int m : {2048,1024,512,256}) {
    Projection part(m);
    for (bool lock : {false,true}) {
      auto& algo=lock ? full.pick.algo : part.pick.algo;
      cublasLtMatmulHeuristicResult_t checked;
      TILE_CHECK(cublasLtMatmulAlgoCheck(part.h,part.op,part.w,part.x,part.y,part.y,&algo,&checked));
      assert(checked.state==0 && checked.workspaceSize<=Workspace);
      auto launch=[&]{ for (int i=0; i<Full; i+=m) part.apply(a+i*K,b,y+i*N,tmp,nullptr,algo); };
      launch();
      TILE_CHECK(cudaMemcpy(got.data(),y,got.size()*2,cudaMemcpyDeviceToHost));
      int bad=0;
      for (int i=0; i<Full*N; ++i) bad+=std::memcmp(&got[i],&want[i],2)!=0;
      TILE_CHECK(cudaEventRecord(start));
      for (int rep=0;rep<64;++rep) launch();
      TILE_CHECK(cudaEventRecord(stop));TILE_CHECK(cudaEventSynchronize(stop));
      float ms;
      TILE_CHECK(cudaEventElapsedTime(&ms,start,stop));
      const auto& p=lock ? full : part;
      printf("m=%d lock=%d algorithm=%d tile=%d splits=%d reduction=%d errors=%d total_us=%.2f\n",m,lock,
             p.attr(CUBLASLT_ALGO_CONFIG_ID),p.attr(CUBLASLT_ALGO_CONFIG_TILE_ID),p.attr(CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
             p.attr(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME),bad,ms*1000/64);
    }
  }
}
#endif
