struct Feed{
 const int *map,*n; const I *sample,*pos; const int *bt;const float *temp;const I *seed;
 int *computed,*total,*history,*accepted,*replay,*rejected; I *last;
 int *ids;I *qp;int *start,*len;I *qs,*cp,*cs,*idx,*sp;int *sm;float *ot;I *os;
};
struct Params{int bs,stride,limit,requests,tokens,mask,history_stride;};
HD I slot(const int *bt,int p,Params b){
 int id=bt[min(p/b.bs,b.stride-1)];return id?I(id)*b.bs+p%b.bs:-1;
}
// CTA 0 is the only reader/writer of mutable state. Other CTAs only clear padding.
template<bool Commit> HD void update_lane(Feed a,Params b,int t,int c){
 if(c){int i=8+(c-1)*128+t;if(i<b.tokens)a.qs[i]=-1;return;}
 int r=*a.map,n=*a.n;
 if(t<8){
  I bonus=Commit?a.sample[n-1]:a.last[r];
  if constexpr(Commit){
   int old=a.total[r];SYNC8();
   if(t<n)a.history[r*b.history_stride+old+t]=int(a.sample[t]);
   if(!t){a.last[r]=bonus;a.computed[r]+=n;a.total[r]=old+n;a.accepted[r]=n;a.replay[r]=n;*a.rejected=8-n;}
  }
  int p=int(a.pos[n-1])+1+t,ctx=t<n?int(a.pos[t]):0;
  a.cp[t]=ctx;a.cs[t]=t<n?slot(a.bt,ctx,b):-1;
  a.ids[t]=t?b.mask:int(bonus);a.qp[t]=min(p,b.limit-1);a.qs[t]=slot(a.bt,p,b);
  if(t){a.idx[t-1]=t;a.sp[t-1]=p;a.sm[t-1]=r;}
  else{a.start[0]=0;a.len[0]=min(p+8,b.limit);a.ot[r]=a.temp[r];a.os[r]=a.seed[r];}
 }
 for(int i=t+1;i<=b.requests;i+=128){a.start[i]=8;if(i<b.requests)a.len[i]=0;}
 for(int i=t+7;i<7*b.requests;i+=128){a.idx[i]=0;a.sp[i]=0;a.sm[i]=-1;}
}
struct Meta{const int *bt,*len,*start,*ids;const uint4 *w;int *dt,*dl,*dq,*st,*sl,*sq;uint4 *local;};
// Separate CTA bands share no writable state. Refresh both graph-stable tables.
HD void embed_lane(Meta a,int cols,int pitch,int first,int t,int c){
 if(c<16){int r=c/2,u=(c%2)*128+t,id=a.ids[r]-first;uint4 v={};
  if(unsigned(id)<62080u)v=READ128(a.w+256*id+u);
  a.local[256*r+u]=v;return;}
 int j=(c-16)*128+t;
 if(j<cols){int k=a.bt[j];a.dt[j]=k;
  #pragma unroll
  for(int i=0;i<8;i++)a.st[i*pitch+j]=max(k,0);}
 if(j<8){int len=a.len[0];a.sl[j]=max(len,8)-7+j;if(!j)*a.dl=len;}
 if(j<2)a.dq[j]=a.sq[j]=a.start[j];
}
