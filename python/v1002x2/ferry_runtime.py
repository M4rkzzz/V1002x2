"""Layer-1-only PLE hook. Original graph boundary, norm, convolution and row ownership."""
import weakref
import torch
import torch.distributed as dist
try:
    from .ferry_op import Ferry
except ImportError:
    from ferry_op import Ferry



def check_loaded(bank,modules):
    # Compare the real, loaded provider (not a guessed baseline) on each rank.
    rows=[]
    for m in (8,2048):
        g=torch.Generator(device='cuda').manual_seed(64321+m)
        x=modules[0].weight.new_empty(m,2048).normal_(std=.125,generator=g)
        ref=[a(x)[0] for a in modules]
        out=[torch.empty_like(t) for t in ref]
        if m==8:bank.decode(1,x,*out)
        else:bank.original_order(x,*out)
        rows.extend((u.view(torch.int16)!=v.view(torch.int16)).count_nonzero() for u,v in zip(ref,out,strict=True))
    diffs=torch.stack(rows).cpu()
    dist.all_reduce(diffs,group=bank.group)
    assert not diffs.any(),diffs.tolist()


def install(layer,tp):
    r=tp.rank_in_group
    linear=layer.key_proj,layer.value_proj
    assert layer.layer_idx==1 and not layer._sm70_hcx_diagnostics
    assert tp.world_size==4 and all(a.bias is None for a in linear)
    old=[weakref.ref(a.weight) for a in linear]
    original=sum(a.weight.untyped_storage().nbytes() for a in linear)
    assert original==40<<20
    bank=Ferry(r,[a.weight for a in linear],tp.cpu_group)
    bank.prefetch=torch.cuda.Stream()
    bank.seen=set()
    check_loaded(bank,linear)
    before=torch.cuda.memory_allocated()
    for a in linear:
        a.register_parameter('weight',torch.nn.Parameter(a.weight.new_empty((0,)),requires_grad=False))
        del a._sm70_dense_state
    freed=before-torch.cuda.memory_allocated()
    layer.ferry=bank
    live=sum(ref() is not None for ref in old)
    print(f'[ferry] rank={r} peer={r^1} sp=0 mode=1 original={original} released={freed} ipc={bank.size} retained={live} exact=8,2048',flush=True)
    assert live==0 and freed>=original


def begin_sp(layer):
    # Called by the eager sequence owner before the compiled TP4 view. Its
    # first layer overlaps the island-only reads of the immutable peer bank.
    bank=layer.ferry
    scratch=layer.norm_key.weight.new_empty(10240,2048)
    bank.pending=scratch.split([8192,2048])
    bank.prefetch.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(bank.prefetch):
        for i,w in enumerate(bank.pending):bank.restore(i,w)


def project(layer,x,sp):
    bank=layer.ferry
    m=x.shape[0]
    assert x.shape==(m,2048) and x.dtype==torch.float16 and x.is_contiguous()
    key=x.new_empty(m,8192);value=x.new_empty(m,2048)
    if m==8 and not sp:
        bank.decode(1,x,key,value)
        route='fused'
    elif sp:
        torch.cuda.current_stream().wait_stream(bank.prefetch)
        for w,y in zip(bank.pending,(key,value),strict=True):torch.mm(x,w.t(),out=y)
        del bank.pending
        route='overlap'
    else:
        bank.original_order(x,key,value)
        route='restored'
    mark=(route,sp,torch.cuda.is_current_stream_capturing())
    if mark not in bank.seen:
        print(f'[ferry_use] rank={bank.rank} route={route} sp={int(sp)} capture={int(mark[2])} m={m}',flush=True)
        bank.seen.add(mark)
    return key,value
