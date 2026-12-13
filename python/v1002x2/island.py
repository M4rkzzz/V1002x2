"""Wave 4 (4B-1): Exact FP16 NV6-TP2 CUDA IPC CandidateSelector embedding gather."""
import ctypes as C
import torch
import torch.distributed as dist

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

lib = load_lib("libisland.so")
P = C.c_void_p
lib.share.argtypes = [P] * 3
lib.bind_peer.argtypes = [P, P]
lib.gather.argtypes = [P] * 7 + [C.c_int, P]
peers = {}
tables = None


def connect(s, p, group):
    global tables
    rank = dist.get_rank(group)
    torch.cuda.synchronize()
    local = []
    for t in (s, p):
        assert t.shape == (124160, 256) and t.dtype == torch.float16 and t.is_contiguous()
        h = C.create_string_buffer(64)
        off = C.c_size_t()
        rc = lib.share(t.data_ptr(), h, C.byref(off))
        assert rc == 0, rc
        local.append((h.raw, off.value))
    both = [None] * 4
    dist.all_gather_object(both, local, group=group)
    other = []
    for h, off in both[rank ^ 1]:
        if h not in peers:
            addr = P()
            rc = lib.bind_peer(h, C.byref(addr))
            assert rc == 0, rc
            peers[h] = addr.value
        other.append(peers[h] + off)
    mine = [s.data_ptr(), p.data_ptr()]
    tables = mine + other if rank % 2 == 0 else other + mine
    print(f"[island] rank={rank} peer={rank^1} fp16=127139840", flush=True)


def gather(s, p, ids, anchor):
    b = ids.shape[0]
    out = s.new_empty((2, b, 7, 16, 256))
    i = ids.contiguous()
    a = anchor.contiguous()
    rc = lib.gather(*tables, i.data_ptr(), a.data_ptr(), out.data_ptr(), b, torch.cuda.current_stream().cuda_stream)
    assert rc == 0, rc
    return out
