__device__ __forceinline__ void publish(U64* p,uint4 x,unsigned tag) {
  // 3+3+2 half elements; no floating-point representation reserved as a flag.
  const U64 seq=U64(tag)<<48;
  put(p,seq|(U64(x.y&65535)<<32)|x.x);
  put(p+Width,seq|(U64(x.y>>16)<<32)|x.z);
  put(p+2*Width,seq|x.w);
}
__device__ __forceinline__ uint4 arrive(const U64* p,unsigned tag) {
  U64 u,v,w;
  do {
    u=get(p); v=get(p+Width); w=get(p+2*Width);
  } while(((u>>48)!=tag)|((v>>48)!=tag)|((w>>48)!=tag));
  return make_uint4(unsigned(u), (unsigned(u>>32)&65535)|(unsigned(v>>32)<<16),
                    unsigned(v),unsigned(w));
}

__device__ __forceinline__ uint4 narrow(Endpoints m,int i,unsigned seq,uint4 part){
  unsigned lane=i&31,slot=seq&1;
  const U64 phase=U64(((seq+1u)>>1)&1)<<63, sign=U64(1)<<63;
  U64* tx=m.there->data[slot];
  const U64* rx=m.here->data[slot];
  int carry=Width*2+(i>>5)*2;
  unsigned y=__ballot_sync(0xffffffffu,part.y>>31);
  unsigned w=__ballot_sync(0xffffffffu,part.w>>31);
  put(tx+i,phase|(U64(part.y&0x7fffffffu)<<32)|part.x);
  put(tx+i+Width,phase|(U64(part.w&0x7fffffffu)<<32)|part.z);
  if(lane<2)put(tx+carry+lane,(U64(seq)<<32)|(lane?w:y));
  U64 a,b,c,d;
  do {
    a=get(rx+i); b=get(rx+i+Width);
    c=get(rx+carry); d=get(rx+carry+1);
  }while(((((a^phase)|(b^phase))&sign)!=0) | (unsigned(c>>32)!=seq) | (unsigned(d>>32)!=seq));
  return make_uint4(unsigned(a),(unsigned(a>>32)&0x7fffffffu)|((unsigned(c)>>lane)<<31),
                    unsigned(b),(unsigned(b>>32)&0x7fffffffu)|((unsigned(d)>>lane)<<31));
}

