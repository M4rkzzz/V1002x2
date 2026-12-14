#include <cuda_runtime.h>
#define D __device__ __forceinline__
D void mma(float *c,unsigned a,unsigned b,unsigned x,unsigned y){
 asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
 "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9},{%10,%11},{%0,%1,%2,%3,%4,%5,%6,%7};"
 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]),"+f"(c[4]),"+f"(c[5]),"+f"(c[6]),"+f"(c[7]):"r"(a),"r"(b),"r"(x),"r"(y));
}
D int swap23(int r){return (r&~12)|((r&4)<<1)|((r&8)>>1);}
D int slot(int row,int k){return 128*k+(row^(2*k));}
// 2x2 warps, each 16 tokens x 64 keys. Heads share lanes, not a reduction tree.
__global__ __launch_bounds__(128,2) void score(const uint4 *__restrict__ q,const uint4 *__restrict__ k,
 const unsigned char *__restrict__ valid,const int *__restrict__ visible,float *__restrict__ out,int C,float divisor){
 __shared__ uint4 sm[2][1024];
 int t=threadIdx.x,w=t>>5,l=t&31,rb=blockIdx.y*32,cb=blockIdx.x*128;
 int row=t>>2,v=t&3,ar=(l&3)+4*(l>>4),br=ar+8*((l>>2)&3);
 int wr=16*(w>>1),wc=64*(w&1);
 float acc[2][2][4][8]={};
 #pragma unroll 1
 for(int s=0;s<4;s++){
  uint4 *buf=sm[s&1];
  #pragma unroll
  for(int i=0;i<4;i++){
   buf[slot(row+32*i,v)]=__ldg(q+((rb+row)*4+i)*16+4*s+v);
   buf[512+slot(swap23(row+32*i),v)]=__ldg(k+(cb+row+32*i)*16+4*s+v);
  }
  __syncthreads();
  #pragma unroll
  for(int j=0;j<4;j++){
   uint4 b[2];
   #pragma unroll
   for(int n=0;n<2;n++) b[n]=buf[512+slot(swap23(wc+32*n+br),j)];
   #pragma unroll
   for(int m=0;m<2;m++){
    #pragma unroll
    for(int h=0;h<4;h++){
     uint4 a=buf[slot(wr+8*m+ar+h*32,j)];
     #pragma unroll
     for(int n=0;n<2;n++){
      float *p=acc[m][n][h];
      mma(p,a.x,a.y,b[n].x,b[n].y);mma(p,a.z,a.w,b[n].z,b[n].w);
     }
    }
   }
  }
 }
 #pragma unroll
 for(int m=0;m<2;m++){
  #pragma unroll
  for(int n=0;n<2;n++){
   #pragma unroll
   for(int j=0;j<8;j+=2){
    int r=rb+wr+8*m+(l&1)+4*(l>>4)+(j&2);
    int c=cb+wc+32*n+8*((l>>2)&3)+(l&2)+(j&4);
    int end=visible[r];uchar2 ok=*(const uchar2*)(valid+c);float z[2];
    #pragma unroll
    for(int u=0;u<2;u++){
     float sum=0.f;
     #pragma unroll
     for(int h=0;h<4;h++){
      float x;asm("max.f32 %0,%1,0f00000000;":"=f"(x):"f"(acc[m][n][h][j+u]));
      sum=__fadd_rn(sum,x);
     }
     float val;asm("div.full.f32 %0,%1,%2;":"=f"(val):"f"(sum),"f"(divisor));
     z[u]=(c+u<end && (u?ok.y:ok.x))?val:__int_as_float(0xff800000);
    }
    *(float2*)(out+r*C+c)=make_float2(z[0],z[1]);
   }
  }
 }
}
extern "C" void fused(const uint4*q,const uint4*k,const unsigned char*valid,const int*visible,float*out,int R,int C,cudaStream_t stream){
 score<<<dim3(C/128,R/32),128,0,stream>>>(q,k,valid,visible,out,C,0x1.6a09e6p+3f);
}
