#include "mma.cuh"
// Each group of four warps owns an N8 tile. Sixteen ordered 64-element
// products per output, down to the two original left-fold FP32 reductions.
template<int Load,int Groups,int Grid,int Reduce>
__global__ __launch_bounds__(128*Groups, 2) void shoal(const half* __restrict__ x,const half* __restrict__ w,half* __restrict__ y){
  int lane=threadIdx.x&31, warp=(threadIdx.x>>5)&3, group=threadIdx.x>>7;
  int col=blockIdx.x+group*Grid;
  bool live=col<256;
  int r=(lane&3)+((lane&16)>>2), s=(lane>>2)&3;
  __shared__ uint4 tmp[Groups][4][8][Load==0?9:1];
  __shared__ float red[Groups][4][Reduce==1?4:1][8][9];
  float c[8]={};
  if(live){
    const uint4* a=(const uint4*)(x+r*1024+warp*256+s*16);
    const uint4* b=(const uint4*)(w+col*8192+warp*256);
    #pragma unroll
    for(int i=0;i<4;i++){
      uint4 lo,hi;
      if constexpr(Load==0){
        int p=lane>>3,q=lane&7;
        uint4 b0=__ldcs(b+p*128+i*8+q),b1=__ldcs(b+(p+4)*128+i*8+q);
        tmp[group][warp][p][q]=b0;tmp[group][warp][p+4][q]=b1;
        __syncwarp();lo=tmp[group][warp][r][s*2];hi=tmp[group][warp][r][s*2+1];__syncwarp();
      }else if constexpr(Load==1){
        lo=__ldg(b+r*128+i*8+s*2);hi=__ldg(b+r*128+i*8+s*2+1);
      }else{
        // Lanes s=0,1 (2,3) read adjacent half-panels of both K16 fragments.
        int k=i*8+(s&2)*2+(s&1)+r*128;
        uint4 l=__ldcs(b+k),u=__ldcs(b+k+2);
        uint4 v=(s&1)?l:u;
        #define SW(z) v.z=__shfl_xor_sync(0xffffffff,v.z,4)
        SW(x);SW(y);SW(z);SW(w);
        #undef SW
        lo=(s&1)?v:l;hi=(s&1)?u:v;
      }
      uint4 u=__ldg(a+i*8),v=__ldg(a+i*8+1);
      GDN_MMA(c,u.x,u.y,lo.x,lo.y);GDN_MMA(c,u.z,u.w,lo.z,lo.w);
      GDN_MMA(c,v.x,v.y,hi.x,hi.y);GDN_MMA(c,v.z,v.w,hi.z,hi.w);
    }
    if constexpr(Reduce==1){
      #pragma unroll
      for(int j=0;j<8;j++)red[group][warp][s][(r&5)|(j&2)][(lane&2)|(j&1)|((j&4))]=c[j];
    }else{
      #pragma unroll
      for(int j=0;j<2;j++){
        float v[4];
        #pragma unroll
        for(int k=0;k<4;k++)v[k]=c[2*k+j];
        #pragma unroll
        for(int bit=1;bit<=2;bit*=2){
          #pragma unroll
          for(int k=0;k<4;k++)if(!(k&bit)){
            float t=__shfl_xor_sync(0xffffffffu,(s&bit)?v[k]:v[k+bit],bit*4);
            if(s&bit)v[k]=t;else v[k+bit]=t;
          }
        }
        red[group][warp][0][(r&5)|((s&1)<<1)][j|(lane&2)|((s&2)<<1)]=__fadd_rn(__fadd_rn(__fadd_rn(v[0],v[1]),v[2]),v[3]);
      }
    }
  }
  __syncthreads();
  if(live && warp<2){
    int row=(threadIdx.x>>3)&7,cc=lane&7;
    float sum;
    #pragma unroll
    for(int j=0;j<4;j++){
      float z=red[group][j][0][row][cc];
      if constexpr(Reduce==1){
        #pragma unroll
        for(int k=1;k<4;k++)z=__fadd_rn(z,red[group][j][k][row][cc]);
      }
      sum=j==0?z:__fadd_rn(sum,z);
    }
    y[row*2048+col*8+cc]=__float2half_rn(sum);
  }
}
extern "C" int launch(int mode,const half* x,const half* w,half* y,cudaStream_t stream){
  switch(mode){
  #define PLAN(m,l,g,n,r) case m:shoal<l,g,n,r><<<n,g*128,0,stream>>>(x,w,y);break
  PLAN(1,0,1,256,0);PLAN(2,1,1,256,0);PLAN(3,2,1,256,0);
  PLAN(4,0,2,160,0);PLAN(5,1,2,160,0);PLAN(6,2,2,160,0);
  PLAN(7,0,2,128,0);PLAN(8,1,2,128,0);PLAN(9,2,2,128,0);
  PLAN(10,0,1,256,1);PLAN(11,1,1,256,1);PLAN(12,2,1,256,1);
  PLAN(13,0,2,160,1);PLAN(14,1,2,160,1);PLAN(15,2,2,160,1);
  PLAN(16,0,4,80,0);PLAN(17,1,4,80,0);PLAN(18,2,4,80,0);
  }
  return cudaGetLastError();
}
