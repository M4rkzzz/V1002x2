"""Wave 7A (16-bit): Packed uint16 QSA block-ID AllGather for contexts <= 262,140 tokens."""
import ctypes as ct
from functools import lru_cache
import os

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

ENABLED = os.getenv("W7C_U16") == "1"


def bounded(max_seq_len, ratio):
    return ratio == 4 and max_seq_len is not None and 0 < max_seq_len <= 65535 * 4


@lru_cache(None)
def kernels():
    lib = load_lib("libqsa_u16_pack.so")
    for f in (lib.pack512, lib.unpack512):
        f.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p)
        f.restype = None
    return lib


def exchange(blocks, scratch, ar, handle, result=None):
    import torch

    n = blocks.shape[0]
    # Expansion writes every int32 of `out` AFTER unpack on the same stream.
    tmp = scratch.view(-1)[: 5 * n * 256].view(5 * n, 256)
    send, recv = tmp[:n], tmp[n:]
    if result is None:
        result = blocks.new_empty((4 * n, 512))
    stream = torch.cuda.current_stream(blocks.device).cuda_stream
    lib = kernels()
    lib.pack512(blocks.data_ptr(), send.data_ptr(), n, stream)
    ar.all_gather_dim0_out(handle, send, recv, False)
    lib.unpack512(recv.data_ptr(), result.data_ptr(), 4 * n, stream)
    return result


def try_gather(blocks, out, group, max_seq_len, ratio, folded8, native):
    import torch

    if not (
        native
        and folded8
        and bounded(max_seq_len, ratio)
        and group.world_size == 4
        and len(blocks) in (512, 1024, 1536, 2048)
        and blocks.shape == (len(blocks), 512)
        and out.shape == (4 * len(blocks), 2051)
        and out.dtype == torch.int32
        and out.is_contiguous()
        and out.data_ptr() % 16 == 0
        and not torch.cuda.is_current_stream_capturing()
    ):
        return None
    handle = getattr(group.device_communicator, "_sm70_2x2_handle", None)
    if handle is None:
        return None
    import sm70_2x2_ar as ar

    return exchange(blocks, out, ar, handle)
