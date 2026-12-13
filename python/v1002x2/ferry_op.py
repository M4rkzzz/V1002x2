"""Layer 1 PLE only. Rank-adjacent IPC; one owner for each packed tile."""
import ctypes as c
from pathlib import Path
import torch
import torch.distributed as dist

p=c.c_void_p
u=c.c_uint
try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib
lib=load_lib('ferry.so')
lib.create.argtypes=[p,u,p,p,u,p]
lib.connect_pair.argtypes=[p,p]
lib.disconnect_pair.argtypes=[p]
lib.release_local.argtypes=[p]
lib.restore_matrix.argtypes=[p,u,p,p]
lib.launch.argtypes=[p,u,p,p,p,p]


def stream():return torch.cuda.current_stream().cuda_stream


def pack(side,kv):
    a=torch.cat([w.detach().chunk(2)[side] for w in kv])
    return a.view(160,4,2,4,256,8).permute(0,4,2,1,3,5).contiguous()


class Ferry:
    def __init__(self,rank,kv,group,start=0):
        k,v=kv
        assert k.shape==(8192,2048) and v.shape==(2048,2048)
        assert k.dtype==v.dtype==torch.float16 and k.is_contiguous() and v.is_contiguous()
        self.group=group
        self.rank=rank
        self.link=(p*3)()
        self.size=lib.storage()
        ipc=c.create_string_buffer(64)
        packed=pack(rank&1,kv)
        status=lib.create(self.link,rank&1,packed.data_ptr(),ipc,start,stream())
        assert not status,('create',status)
        handles=[None]*4
        dist.all_gather_object(handles,ipc.raw,group=group)
        status=lib.connect_pair(self.link,handles[rank^1])
        assert not status,('connect',status)

    def close(self):
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        status=lib.disconnect_pair(self.link)
        assert not status,status
        dist.barrier(group=self.group)
        status=lib.release_local(self.link)
        assert not status,status

    def decode(self,plan,x,k,v):
        status=lib.launch(self.link,plan,x.data_ptr(),k.data_ptr(),v.data_ptr(),stream())
        assert not status,(plan,status)

    def restore(self,v,w):
        status=lib.restore_matrix(self.link,v,w.data_ptr(),stream())
        assert not status,status

    def original_order(self,x,k,v):
        # Single ephemeral bank reused in stream order. Never change M, N,
        # the selected cuBLAS split or the TP4 owner of the padded rows.
        w=x.new_empty(8192,2048)
        for index,y in enumerate((k,v)):
            a=w[:y.shape[1]]
            self.restore(index,a)
            torch.mm(x,a.t(),out=y)
