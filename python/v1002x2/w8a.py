"""Wave 8A + Wave 11A: Fused 16/17-bit QSA block AllGather + direct 2051-column token expansion."""
import ctypes as c
from functools import lru_cache

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib


@lru_cache(None)
def kernel():
    f = load_lib("libexpand.so").folded
    f.restype = None
    f.argtypes = [c.c_int] + [c.c_void_p] * 5 + [c.c_int, c.c_void_p]
    return f


@lru_cache(None)
def tail_kernel():
    f = load_lib("expand_tail.so").tail
    f.restype = None
    f.argtypes = [c.c_int, c.c_int] + [c.c_void_p] * 5 + [c.c_int, c.c_void_p]
    return f


def run(w, wire, pos, lens, req, out, stream):
    if len(out) != 8192:
        return tail_kernel()(
            w, len(out), wire.data_ptr(), pos.data_ptr(), lens.data_ptr(), req.data_ptr(), out.data_ptr(), lens.numel(), stream
        )
    kernel()(
        w, wire.data_ptr(), pos.data_ptr(), lens.data_ptr(), req.data_ptr(), out.data_ptr(), lens.numel(), stream
    )


def try_expand(ops, x, out, group, seq, ratio, folded, native, pos, lens, req):
    import torch as t

    m = ops.active
    n = m // 4
    if not (
        ops.active
        and native
        and folded
        and group.world_size == 4
        and ops.qsa17.bounded(seq, ratio)
        and x.shape == (n, 512)
        and out.shape == (m, 2051)
        and pos.dtype == t.int64
        and pos.ndim == req.ndim == lens.ndim == 1
        and min(pos.numel(), req.numel()) >= m
        and all(v.dtype == t.int32 for v in (req, lens, x, out))
        and out.data_ptr() % 16 == 0
        and all(v.is_contiguous() for v in (x, pos, lens, req, out))
        and not t.cuda.is_current_stream_capturing()
    ):
        return False
    h = getattr(group.device_communicator, "_sm70_2x2_handle", None)
    if h is None:
        return False
    import sm70_2x2_ar as ar

    w, codec = (16, ops.qsa_u16) if ops.qsa_u16.bounded(seq, ratio) else (17, ops.qsa17)
    tmp = (
        x.new_empty((5 * n, 16 * w))
        if m != 8192
        else x.new_empty((8192, 512)).view(-1)[: 10240 * 16 * w].view(10240, 16 * w)
    )
    send, recv = tmp[:n], tmp[n:]
    s = t.cuda.current_stream(x.device).cuda_stream
    codec.kernels().pack512(x.data_ptr(), send.data_ptr(), n, s)
    ar.all_gather_dim0_out(h, send, recv, False)
    run(w, recv, pos, lens, req, out, s)
    return True
