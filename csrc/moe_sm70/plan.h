#pragma once
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
struct Plan {
 std::vector<int> tok,inv,ex,start,cnt;
 Plan(int m,bool skew) : inv(8*m){
  std::mt19937 rng(111);
  std::vector<int> buckets[256];
  for(int r=0;r<m;r++){
   int ids[8];
   for(int j=0;j<8;j++){
    int e;
    do {e=rng()%((skew && rng()%2)?16:256);}while(std::find(ids,ids+j,e)!=ids+j);
    ids[j]=e;buckets[e].push_back(r*8+j);
   }
  }
  for(int e=0;e<256;e++){
   auto &v=buckets[e];std::shuffle(v.begin(),v.end(),rng);
   for(int i=0;i<(int)v.size();i+=64){ex.push_back(e);start.push_back(tok.size()+i);cnt.push_back(std::min(64,(int)v.size()-i));}
   for(int id:v){inv[id]=tok.size();tok.push_back(id/8);}
  }
 }
};
