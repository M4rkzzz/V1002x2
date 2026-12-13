"""Only for 8192-row mirrored owner pairs. All other paths use the original code."""
import ctypes as ct
from pathlib import Path
import sm70_2x2_ar as ar
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib
_phase=load_lib('brook.so').brook_stage
_phase.argtypes=[ct.c_void_p]*4


def early(h,x,full):
    err=_phase(h,x.data_ptr() if x is not None else None,full.data_ptr(),torch.cuda.current_stream().cuda_stream)
    assert err==0,err


def run(mode,h,a,b,shards,residual,attn,inj):
    # One compute stream, the existing D2H and H2D streams, no new flags.
    # Each compute tile uses the original 1024-row cuBLASLt algorithm.
    y=attn.new_empty(2048,2048)
    ar.hc_begin(h,attn,attn,y,False)
    h1=torch.empty_like(residual); h2=torch.empty_like(residual)
    x=torch.empty_like(y); local=torch.empty_like(y)
    gate=torch.empty_like(inj); gate2=torch.empty_like(inj)
    norm=residual.new_empty(1024,8192)
    raw=y.new_empty(1024,272); low=y.new_empty(1024,256)
    work=y.new_empty(8519680,dtype=torch.uint8)
    ops=torch.ops.vllm_sm70_fn_prefill
    def project(layer,hidden,res,add,prev,out,nxt):
        ops.hc_combine_norm_h2048(hidden,norm,res,add,prev,layer.hc_norm.weight,float(layer.config.rms_norm_eps))
        ar.hc_mm(norm,layer.input_mix_weight_down_block_inject.weight,raw,work)
        ops.hc_split_silu_h256(low,nxt,raw)
        ops.hc_up_gate_mix_h2048(out,norm,low,layer.input_mix_weight_up.weight)
    def moe(z):
        pair=z.new_empty(2*len(z),2048)
        ar.mirror_gather(h,z,pair)
        pieces=shards(pair)
        reduced=torch.empty_like(z)
        ar.mirror_reduce(h,*pieces,reduced)
        return reduced
    def start(i):
        project(a,h1[i],residual[i],y[i],inj[i],x[i],gate[i])
    def end(i,z):
        project(b,h2[i],h1[i],z,gate[i],local[i],gate2[i])
    f,t=slice(0,1024),slice(1024,2048)
    start(f)
    if mode==1:
        ar.mirror_tail(h,y)
        start(t)
        result=moe(x)
        end(f,result[f])
    else:
        # Gather and reduction only use NV6 and pf_nv_seq. Do not advance
        # pf_host_seq or re-record ev_h2d until the pending RS has joined.
        end(f,moe(x[f]))
        ar.mirror_tail(h,y)
    # Never allocate this after the fork (cross-stream allocator hazard).
    full=torch.empty_like(attn)
    ar.mirror_prefix(h,local)
    if mode!=2:early(h,None,full)
    if mode==1:end(t,result[t])
    else:
        start(t)
        end(t,moe(x[t]))
    if mode!=2:early(h,local,full)
    else:ar.hc_finish(h,local,full)
    return h2,full,gate2
