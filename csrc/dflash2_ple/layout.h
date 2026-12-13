#pragma once
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif
HD constexpr int vec(int n,int k){return (n/32*128+k/16)*32+(n&3)+((n&4)<<2)+((n&24)>>1);}
HD constexpr int byte_k(int k){return (k&8)+((k&6)>>1)+4*(k&1);}
HD constexpr int row(int l,int j){return (l&1)+((l&16)>>2)+(j&2);}
HD constexpr int col(int l,int j){return (l&2)+(j&5);}
HD constexpr int slot(int g,int r,int c){return 64*g+8*r+c;}
