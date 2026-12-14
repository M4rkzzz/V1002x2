// Wave 12B: host dispatch for tiles12 (W13 trim/band + W2 band16/24/32/48/64).
// Reuses the stock histogram / scan-schedule / scatter / reduce symbols
// auto-extracted from the user's installed 1Cat-vLLM _C.abi3.so into symbols.h.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "symbols.h"
extern "C" int w13(int,int,const uint4*,const unsigned*,const float*,int,const half*,half*,const int*,const int*,const int*,const int*,const int*,float,cudaStream_t);
extern "C" int w2(int,const uint2*,const unsigned char*,const float*,const half*,half*,const int*,const int*,const int*,const int*,int,int,cudaStream_t);
extern "C" int gate12(int,int,const uint4*,const unsigned*,const float*,int,const half*,half*,const int*,const int*,const int*,const int*,const int*,float,cudaStream_t);
extern "C" int down12(int,int,const uint2*,const unsigned char*,const float*,const half*,half*,const int*,const int*,const int*,const int*,int,int,cudaStream_t);
#define CHECK(expr) do { int rc=(expr); if(rc) return 1000*__LINE__+rc; } while(0)
static CUfunction hist[2],scatter[2],schedule,reduce;
extern "C" int bind_pf12(const char* path){
    CUmodule mod;
    CHECK(cuModuleLoad(&mod,path));
    CHECK(cuModuleGetFunction(hist,     mod, PF_SYM_HIST_I32));
    CHECK(cuModuleGetFunction(hist + 1, mod, PF_SYM_HIST_I64));
    CHECK(cuModuleGetFunction(scatter,     mod, PF_SYM_SCATTER_I32));
    CHECK(cuModuleGetFunction(scatter + 1, mod, PF_SYM_SCATTER_I64));
    CHECK(cuModuleGetFunction(&schedule, mod, PF_SYM_SCHEDULE));
    CHECK(cuModuleGetFunction(&reduce,   mod, PF_SYM_REDUCE));
    return 0;
}
template<class... A> int launch(CUfunction op,cudaStream_t stream,int blocks,int threads,int smem,A... vals){
    void* args[]={&vals...};return cuLaunchKernel(op,blocks,1,1,threads,1,1,smem,stream,args,nullptr);
}
extern "C" int prefill12(int m,int wide,int gs,float limit,int scale,void **p,cudaStream_t stream,int gate_mode,int band){
    if(gate_mode<0 || gate_mode>2)return -1;
    int slots=m*8, blocks=(slots+255)/256, tiles=(slots+63)/64+256, width=m>4096?1024:2048;
    auto ex=(int*)p[15],start=(int*)p[16],cnt=(int*)p[17],nt=(int*)p[18];
    auto act=(half*)p[19],partial=(half*)p[20];
    CHECK(cuMemsetD32Async((CUdeviceptr)p[10],0,256,stream));
    CHECK(launch(hist[wide],stream,blocks,256,1024,p[2],p[10],slots,256));
    CHECK(launch(schedule,stream,1,256,0,p[10],p[11],p[12],ex,start,cnt,nt,256));
    CHECK(launch(scatter[wide],stream,blocks,256,0,p[2],p[3],p[12],p[13],p[14],p[21],slots,256,8));
    CHECK((gate_mode?gate12:w13)(gate_mode?gate_mode:32,tiles,(uint4*)p[4],(unsigned*)p[5],(float*)p[6],gs,(half*)p[1],act,(int*)p[13],ex,start,cnt,nt,limit,stream));
    for(int j=0;j<2048;j+=width){
        if(band){CHECK(down12(band,tiles,(uint2*)p[7],(unsigned char*)p[8],(float*)p[9],act,partial,ex,start,cnt,nt,j/128,width,stream));}
        else {CHECK(w2(tiles,(uint2*)p[7],(unsigned char*)p[8],(float*)p[9],act,partial,ex,start,cnt,nt,j/128,width,stream));}
        CHECK(launch(reduce,stream,m,width/8,0,partial,p[21],p[3],p[0],p[22],p[23],m,m,2048,8,bool(scale),j,width,width));
    }
    return 0;
}
