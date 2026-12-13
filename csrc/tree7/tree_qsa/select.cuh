// Same non-union expansion as index_qsa: complete selected groups in ascending
// logical order followed by the query's own incomplete group (at most 3 rows).
__global__ void expand(const Bank* bank,const int* blocks,int* dst,int stride) {
  int row=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
  int end=bank->logical[row]+1, n=min(end/4,512)*4;
  if(i<2051) dst[row*stride+i]=i<n ? 4*blocks[row*512+i/4]+i%4 :
      (i<n+end%4 ? end-end%4+i-n : -1);
}

void select(const Bank* bank,Cache live,Metadata m,const half* iq,int* dst,int stride,
            const uint64_t* p,cudaStream_t stream) {
  auto blocks=(int*)p[0], visible=(int*)p[1];
  auto scores=(float*)p[2];
  auto hist=(uint32_t*)p[3];
  int columns=m.group_width*live.page;
  int shift,mask;
  compute_page_shift(live.page,shift,mask);
  mqa_multiquery<int64_t,true,true><<<std::min((columns+31)/32,160),128,0,stream>>>(
      bank,iq,live.group,m.group_table,m.requests,bank->logical,m.lengths,
      scores,visible,8,columns,m.group_pages,live.page,shift,mask,m.group_width,
      512,128,1,live.group0,live.group1,1,m.group_width,1,
      11.313708498984761f,4,hist,kSingleCTAMaxLen,nullptr);
  int parts=std::min((columns+255)/256,20);
  qsa_multicta_topk_kernel<true><<<dim3(parts,8),kTopKThreads,0,stream>>>(
      scores,visible,blocks,hist,(int*)p[4],(uint32_t*)p[5],(int*)p[6],(uint32_t*)p[7],
      nullptr,columns,kSingleCTAMaxLen,8,1,0,nullptr,nullptr,nullptr,nullptr);
  expand<<<dim3(9,8),256,0,stream>>>(bank,blocks,dst,stride);
}
} // namespace tree7
