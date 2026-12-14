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

constexpr uint64_t Workspace=8519680;
template<int K,int N> struct Projection {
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

using namespace hc_tile;

template<int M,int K,int N> struct Pair {
    Projection<K,N> whole{2*M},part{M};
    Pair(){
        cublasLtMatmulHeuristicResult_t ok;
        TILE_CHECK(cublasLtMatmulAlgoCheck(part.h,part.op,part.w,part.x,part.y,part.y,&whole.pick.algo,&ok));
        assert(ok.state==0 && ok.workspaceSize<=Workspace);
        fprintf(stderr,"[tail-lt] owner=%d algo=%d split=%d half_split=%d workspace=%zu\n",2*M,
            whole.attr(CUBLASLT_ALGO_CONFIG_ID),whole.attr(CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
            part.attr(CUBLASLT_ALGO_CONFIG_SPLITK_NUM),ok.workspaceSize);
    }
};
template<int M,int K,int N> void run(const half*x,const half*w,half*y,void*work,cudaStream_t s){
    thread_local Pair<M,K,N> p;
    p.part.apply(x,w,y,work,s,p.whole.pick.algo);
}
extern "C" void project(int m,int n,const half*x,const half*w,half*y,void*work,cudaStream_t s){
    if(n==256)run<1536,2048,256>(x,w,y,work,s);
    else if(n==264)run<1536,2048,264>(x,w,y,work,s);
    else if(m==512)run<512,8192,272>(x,w,y,work,s);
    else run<768,8192,272>(x,w,y,work,s);
}
