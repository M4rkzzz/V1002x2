"""Wave 8E: SM70 prefill exact lexicographic Top-512 QSA selector (zero hot-path allocations)."""
import ctypes as c
from functools import lru_cache

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib


@lru_cache(None)
def load(mode):
    lib = load_lib("libqsa_topk512_fast.so")
    f = {"cache": lib.select512, "stream": lib.stream512}[mode]
    f.argtypes = [c.c_void_p] * 3 + [c.c_int] * 3 + [c.c_void_p]
    f.restype = None
    return f


def launch(fn, x, v, y, stream):
    fn(x.data_ptr(), v.data_ptr(), y.data_ptr(), *x.shape, x.stride(0), stream)


def select(native, x, v, y, folded):
    import torch as t

    rows, cols = x.shape
    if not (
        folded
        and rows in (512, 1024, 2048)
        and 4096 <= cols <= 65536
        and x.dtype == t.float32
        and x.stride(1) == 1
        and v.dtype == y.dtype == t.int32
        and y.shape == (rows, 512)
        and v.shape == (rows,)
        and v.is_contiguous()
        and y.is_contiguous()
        and not t.cuda.is_current_stream_capturing()
    ):
        native(x, v, y, 512)
        return
    stream = t.cuda.current_stream(x.device).cuda_stream
    launch(load("cache"), x, v, y, stream)
