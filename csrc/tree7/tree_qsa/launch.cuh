extern "C" int commit10(const Bindings* bindings, const int* path, const int* count,
                        cudaStream_t stream) {
  publish10<<<dim3(8,10),32,0,stream>>>(*bindings, path, count);
  return cudaGetLastError();
}

// Host ABI shared with tree_qsa.py. publish-only has no Q/metadata dependency.
extern "C" int bank_bytes(){ return sizeof(Bank); }
extern "C" int run(const uint64_t* p,const int64_t* d,cudaStream_t stream){
  auto bank=(Bank*)p[0];
  Cache live{(int8_t*)p[1],(int8_t*)p[2],(float*)p[3],(float*)p[4],(half*)p[5],(half*)p[6],
             int(d[0]),int(d[1]),int(d[2]),int(d[3]),int(d[4])};
  auto path=(const int*)p[7], count=(const int*)p[8];
  if(!d[5]) {
    publish<false><<<8,32,0,stream>>>(bank,live,path,count,Metadata{});
    return cudaGetLastError();
  }
  Metadata m{(const int*)p[9],(const int*)p[10],(const int*)p[11],(const int*)p[12],
             (const int*)p[13],(const int64_t*)p[14],(const int64_t*)p[15],(const uint4*)p[16],
             int(d[6]),int(d[7]),int(d[8]),int(d[9]),int(d[10])};
  const bool committed=d[5]>2;
  if(!committed)publish<true><<<8,32,0,stream>>>(bank,live,path,count,m);
  Main b{};
  b.qkv=(const half*)p[17]; b.qw=(const half*)p[18]; b.kw=(const half*)p[19]; b.cs=(const half*)p[20];
  b.query=(half*)p[21]; b.gate=(half*)p[22]; b.selected=(int*)p[23];
  b.kc=bank->k; b.vc=bank->v; b.ks=bank->ks; b.vs=bank->vs;
  b.ldq=d[11]; b.stride_out=d[12];
  Side side{(const half*)p[24],(const half*)p[25],(const half*)p[26],(const half*)p[27],
            (half*)p[28],int(d[13]),int(d[14])};
  if(d[5]&1) {
    prepare<true><<<120+8*committed,256,0,stream>>>(bank,live,m,b,side,committed);
  } else {
    prepare<false><<<56+8*committed,256,0,stream>>>(bank,live,m,b,side,committed);
    tree7::select(bank,live,m,side.iq,b.selected,b.stride_out,p+32,stream);
  }
  Args a{};
  a.bank=bank; a.q=b.query; a.k_cache=live.k; a.v_cache=live.v;
  a.k_scales=live.ks; a.v_scales=live.vs;
  a.indices=b.selected; a.table=m.main_table; a.requests=m.requests;
  a.positions=bank->logical; a.lengths=m.lengths;
  a.out=(half*)p[29]; a.gate=b.gate; a.partial=(float*)p[30]; a.state=(float*)p[31];
  a.blocks=m.pages; a.table_width=m.width; a.is0=b.stride_out; a.splits=SPLITS;
  a.os0=a.gs0=1024; a.os1=a.gs1=256;
  // Siblings can have distinct KV for the same column: never share that MMA tile.
  if(d[5]&1)tile64<true><<<dim3(SPLITS+2,4),256,0,stream>>>(a);
  else tile64<false><<<dim3(SPLITS,8),256,0,stream>>>(a);
  join33<<<32,256,0,stream>>>(a);
  return cudaGetLastError();
}
} // namespace prism
