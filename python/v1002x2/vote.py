import ctypes as ct
import torch
try:
    from ._loader import load_lib, resolve_build_dir
except ImportError:
    from _loader import load_lib, resolve_build_dir
lib=load_lib('branch.so')
lib.verify.argtypes=[ct.c_int]*3+[ct.c_void_p]*8

def elect(lm,h,ids):
    if __package__:
        from .branch_runtime import state
    else:
        from branch_runtime import state
    from vllm.distributed import tensor_model_parallel_all_gather
    assert lm.logits_processor.soft_cap is None and lm.logits_processor.scale==1.
    pair=lm._sm70_target_head.maybe_get_sm70_lm_head_top1_pair(h)
    gathered=tensor_model_parallel_all_gather(pair,dim=0)
    assert gathered.shape==(32,2) and gathered.dtype==torch.float32 and gathered.is_contiguous()
    s=state();args=(ids,s.plan,gathered,s.limit,s.packet,s.output,s.count)
    rc=lib.verify(1,ids.element_size(),4,*(t.data_ptr() for t in args),torch.cuda.current_stream().cuda_stream)
    assert rc==0
    print(f'[vote] rank={torch.cuda.current_device()} rankmajor=4 rows=8',flush=True)
    return s.output,s.count

if __name__=='__main__':
    import numpy as np
    base = resolve_build_dir()
    torch.manual_seed(71);n=5040
    plan=torch.from_numpy(np.fromfile(base/'table.u8',np.uint8)).cuda();lim=torch.randint(1,9,(n,),device='cuda',dtype=torch.int32)
    val=torch.randn(n,4,8,device='cuda').round();val[:200,2,3]=torch.nan;val[200:400,:,0]=-torch.inf
    tok=torch.randint(0,248320,(n,4,8),device='cuda');p=torch.stack((val,tok.float()),dim=-1);t=tok.gather(1,val.argmax(1,keepdim=True)).contiguous()
    parent=plan.view(n,8,16)[:,:,0].long().clamp_max(7)
    rows=torch.arange(8,device='cuda');end=torch.arange(n,device='cuda')%8
    win=plan.view(n,8,16)[torch.arange(n,device='cuda'),end,2].long()
    for size in [4,8]:
        chosen=t.view(n,8).gather(1,parent);ids=torch.where((win[:,None]>>rows)&1!=0,chosen,(chosen+rows+1)%248320)
        if size==4:ids=ids.int()
        def run(verify,x):
            pkt=torch.zeros(n,34,device='cuda',dtype=torch.int32);out=torch.empty(n,8,device='cuda',dtype=torch.int64);count=torch.empty_like(lim)
            assert verify(n,size,x.element_size(),*(z.data_ptr() for z in (ids,plan,x,lim,pkt,out,count)),torch.cuda.current_stream().cuda_stream)==0
            return pkt,out,count
        lib.verify_ids.argtypes = lib.verify.argtypes
        elected = run(lib.verify, p)
        for target in (t, t.int()):
            reference = run(lib.verify_ids, target)
            assert all(torch.equal(a,b) for a,b in zip(reference, elected))
    print('rank election verified 10080 plans incl. ties, first NaN, -inf, both id widths')
