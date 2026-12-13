"""Raw device pointers for current::surge fused tagwire::reduce32 + dflash_conv_rmsnorm."""
from ctypes import c_void_p as P, c_int as I, c_uint
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

lib = load_lib("current.so")
lib.launch.argtypes = [P, I, I] + [P] * 10
lib.seed.argtypes = [P, c_uint, P]


def fuse(handle, mode, x, d, b, r, w, sc, y, z, ahead=None):
    rc = lib.launch(
        handle, mode, r.dtype == torch.float32,
        x.data_ptr(), d.data_ptr(), b.data_ptr(), r.data_ptr(), w.data_ptr(),
        None if sc is None else sc.data_ptr(),
        y.data_ptr(), z.data_ptr(),
        None if ahead is None else ahead.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    assert rc == 0, rc
