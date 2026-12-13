// Tree7 M8. Each live QSA layer owns one bank, shared across graph buckets.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace tree7 {
struct alignas(16) Bank {
  int8_t k[8*256], v[8*256];
  float ks[8], vs[8];
  half raw[8][140], group[8][128];
  int64_t logical[8], pos[3][8];
  uint32_t route[8]; // depth -> physical row, four bits each
  int pending[8];
  int main_slot[8], raw_slot[8], group_slot[8]; // by depth, not by physical row
};

__device__ __forceinline__ int ancestor(const Bank* bank,int row,int depth) {
  return (bank->route[row] >> (4*depth)) & 15;
}

struct Cache {
  int8_t *k, *v;
  float *ks, *vs;
  half *raw, *group;
  int raw0, raw1, group0, group1, page;
  __device__ half* ring(int slot) const {
    return raw+(slot/16)*raw0+(slot%16)*raw1;
  }
  __device__ half* key(int slot) const {
    return group+(slot/page)*group0+(slot%page)*group1;
  }
};

struct Metadata {
  const int *main_table, *raw_table, *group_table, *requests, *lengths;
  const int64_t *logical, *pos;
  const uint4 *plan;
  int pos_stride, width, group_width, pages, group_pages;
};

__device__ __forceinline__ int level(const Metadata& m,int i){ return (m.plan[i].x>>8)&255; }
__device__ __forceinline__ int64_t coordinate(const Metadata& m,int axis,int t){
  return m.pos[axis*m.pos_stride]+level(m,t);
}

void select(const Bank*, Cache, Metadata, const half*, int*, int, const uint64_t*, cudaStream_t);
}
