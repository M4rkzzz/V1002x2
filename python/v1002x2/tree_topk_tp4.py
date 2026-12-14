"""TP4 research adapter. Only caller-owned CUDA buffers. No torch imports at import time."""
import ctypes as C
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

ROWS=8
SHARD=62080

class Policy(NamedTuple):
    temperature:float
    top_p:float
    top_k:int
    seed:int


def policy(params,clean,request_id):
    if not clean or params.temperature<=0 or not 1<=params.top_k<=32:return None
    if params.prompt_logprobs is not None or params.min_p or params.min_tokens or params.allowed_token_ids is not None or params.structured_outputs is not None:return None
    # No per-rank secrets: all workers receive the same engine request identifier.
    seed=params.seed
    if seed is None:seed=int.from_bytes(hashlib.blake2b(request_id.encode(),digest_size=8,person=b'Tree7TP4').digest(),'little')
    return Policy(float(params.temperature),float(params.top_p),int(params.top_k),seed)


def wire_bytes(k,raw=False):
    return 64*(max(19,k)+1 if raw else k)


@lru_cache(None)
def entry():
    try:
        from ._loader import load_lib
    except ImportError:
        from _loader import load_lib
    lib=load_lib('libtree_topk_tp4.so')
    local,merge=lib.tree_local,lib.tree_global
    local.argtypes=[C.c_int]*5+[C.c_void_p]*3
    merge.argtypes=[C.c_int]*2+[C.c_double]*2+[C.c_uint64]+[C.c_void_p]*9
    local.restype=merge.restype=C.c_int
    return local,merge


def launch(logits,base,wire,gathered,handle,plan,ids,position,packet,out,count,params,piq=None):
    """Current CUDA stream. Fixed K,T,p,seed per capture. Update position/plan/ids in place.
    Wire views are int32 bit containers; PIQ = raw, not truncated confidence.
    """
    import torch
    import sm70_2x2_ar as ar
    t,p,k,seed=params
    assert t>0 and 0<p<=1 and 1<=k<=32 and base in (0,SHARD,2*SHARD,3*SHARD)
    assert logits.is_cuda and logits.shape==(ROWS,SHARD) and logits.is_contiguous()
    assert logits.dtype in (torch.float16,torch.float32)
    raw=piq is not None; width=max(k,19) if raw else k
    words=wire_bytes(k,raw)//4
    for buf,dtype,size in ((wire,torch.int32,words),(gathered,torch.int32,words*4),
          (ids,torch.int32,8),(position,torch.int64,1),(plan,torch.uint8,128),
          (packet,torch.int32,34),(out,torch.int64,8),(count,torch.int32,1)):
        assert buf.device==logits.device and buf.is_contiguous() and buf.dtype==dtype and buf.numel()==size
    assert wire.data_ptr()%8==gathered.data_ptr()%8==plan.data_ptr()%16==0
    if raw:
        assert piq.shape==(8,4) and piq.dtype==torch.float32 and piq.is_contiguous() and piq.device==logits.device and piq.data_ptr()%16==0
    local,merge=entry();st=torch.cuda.current_stream().cuda_stream
    rc=local(logits.element_size(),SHARD,base,width,int(raw),logits.data_ptr(),wire.data_ptr(),st)
    if rc:raise RuntimeError(('tree_local',rc))
    ar.small_all_gather_out(handle,wire,gathered)
    rc=merge(width,k,t,p,seed,gathered.data_ptr(),position.data_ptr(),plan.data_ptr(),ids.data_ptr(),
             packet.data_ptr(),out.data_ptr(),count.data_ptr(),piq.data_ptr() if raw else None,st)
    if rc:raise RuntimeError(('tree_global',rc))


def available(spec,model,group):
    """Admission before branch activation, never after a branched forward."""
    import torch
    lm=model.language_model;head=lm.lm_head;buf=spec.hidden_states
    return (group.world_size==4 and group.device_communicator._sm70_2x2_handle is not None
        and lm.logits_processor.soft_cap is None and lm.logits_processor.scale==1.
        and head.weight.shape==(SHARD,2048) and head.weight.dtype==torch.float16
        and head.weight.is_contiguous() and head.shard_indices.num_org_vocab_padding==0
        and head.shard_indices.org_vocab_start_index==group.rank_in_group*SHARD
        and buf.dtype==torch.float16 and buf.is_contiguous() and buf.numel()>=8*SHARD+5*wire_bytes(32)//2)


def sample(spec,model,hidden,batch,state,ring):
    import torch
    from hc_bridge import tp_handle
    params=state.stochastic
    head=model.language_model.lm_head
    # The previous draft staging has expired. prepare_target_context overwrites
    # it AFTER commit. Neither async output nor state may alias this interval.
    slab=spec.hidden_states.view(-1)
    assert hidden.shape==(8,2048) and hidden.dtype==torch.float16 and hidden.is_contiguous()
    assert slab.untyped_storage().data_ptr()!=hidden.untyped_storage().data_ptr()
    local=slab[:8*SHARD].view(8,SHARD)
    scratch=slab[8*SHARD:8*SHARD+5*wire_bytes(params.top_k)//2].view(torch.int32)
    n=wire_bytes(params.top_k)//4
    slot=ring.ring_idx;ring.ring_idx=(slot+1)&3
    out=ring.ring_sampled[slot];count=ring.ring_num_sampled[slot]
    torch.mm(hidden,head.weight.t(),out=local)
    launch(local,head.shard_indices.org_vocab_start_index,scratch[:n],scratch[n:],tp_handle(),
           state.plan,batch.input_ids[:8],batch.positions[:1],state.packet,out,count,params)
    state.count.copy_(count)
    return out,count
