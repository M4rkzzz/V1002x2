"""Wave 12B: Bit-exact 80-REG fused GDN causal_conv1d + post_conv_prep (SiLU + L2 norm + gate/beta)."""
import ctypes as C
from functools import lru_cache
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

SIZES = (2048, 4096, 6144, 8192)
_seen = set()


class Args(C.Structure):
    _fields_ = (
        [(k, C.c_void_p) for k in "x w a b alog bias state q k v g beta slot initial".split()]
        + [(k, C.c_int) for k in "n sx sa sb ss sc st".split()]
        + [("eps", C.c_float), ("trace", C.c_void_p)]
    )


@lru_cache(None)
def _fn():
    fn = load_lib("libgdn_conv_post12.so").gdn12
    fn.argtypes = [C.POINTER(Args), C.c_void_p]
    fn.restype = C.c_int
    return fn


def try_run(x, w, a, b, alog, bias, state, slot, initial, eps=1e-6):
    if x is None or slot is None or initial is None:
        return None
    n = x.shape[0]
    if (
        n not in SIZES
        or x.shape != (n, 2048)
        or x.dtype != torch.float16
        or x.stride(1) != 1
        or (x.stride(0) & 7) != 0
        or (x.data_ptr() & 15) != 0
        or w.shape != (2048, 4)
        or w.dtype != torch.float16
        or not w.is_contiguous()
        or a.shape != (n, 8)
        or b.shape != (n, 8)
        or a.dtype != torch.float16
        or b.dtype != torch.float16
        or a.stride(1) != 1
        or b.stride(1) != 1
        or alog.shape != (8,)
        or alog.dtype != torch.float32
        or not alog.is_contiguous()
        or bias.shape != (8,)
        or bias.dtype != torch.float16
        or not bias.is_contiguous()
        or state.dtype != torch.float16
        or state.ndim != 3
        or state.shape[1] != 2048
        or state.shape[2] < 3
        or slot.numel() != 1
        or slot.dtype != torch.int32
        or initial.numel() != 1
        or initial.dtype != torch.bool
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    out = (
        x.new_empty((1, n, 4, 128)),
        x.new_empty((1, n, 4, 128)),
        x.new_empty((1, n, 8, 128)),
        x.new_empty((1, n, 8), dtype=torch.float32),
        x.new_empty((1, n, 8), dtype=torch.float32),
    )
    args = Args(
        x.data_ptr(),
        w.data_ptr(),
        a.data_ptr(),
        b.data_ptr(),
        alog.data_ptr(),
        bias.data_ptr(),
        state.data_ptr(),
        out[0].data_ptr(),
        out[1].data_ptr(),
        out[2].data_ptr(),
        out[3].data_ptr(),
        out[4].data_ptr(),
        slot.data_ptr(),
        initial.data_ptr(),
        n,
        x.stride(0),
        a.stride(0),
        b.stride(0),
        state.stride(0),
        state.stride(1),
        state.stride(2),
        float(eps),
        None,
    )
    rc = _fn()(C.byref(args), torch.cuda.current_stream(x.device).cuda_stream)
    assert rc == 0, rc
    if n not in _seen:
        _seen.add(n)
        print(f"[gdn12] rank={x.device.index} rows={n} fused_conv_post=1", flush=True)
    return out
