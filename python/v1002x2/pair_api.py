"""Wave 11A: Bit-exact locked-algorithm cuBLASLt projections for half-split Brook tiles."""
import ctypes as ct
from functools import lru_cache
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib


@lru_cache(None)
def _project():
    f = load_lib("pair_lt.so").project
    f.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 5
    f.restype = None
    return f


def mm(x, w, y, work):
    _project()(
        len(x), len(w), x.data_ptr(), w.data_ptr(), y.data_ptr(), work.data_ptr(), torch.cuda.current_stream().cuda_stream
    )


def gate(x, w, work):
    y = x.new_empty((len(x), len(w)))
    mm(x, w, y, work)
    return y
