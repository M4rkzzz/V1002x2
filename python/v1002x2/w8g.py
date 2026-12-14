"""Wave 8G + Wave 12A: Fused Volta SM70 QSA folded prefill indexer score kernel (zero permanent workspace)."""
import ctypes as ct
from functools import lru_cache

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib


@lru_cache(None)
def entry():
    f = load_lib("libqsa_fused_score.so").fused
    f.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int, ct.c_void_p]
    f.restype = None
    return f


def eligible(q, k, b, v):
    import torch as t

    r, c = len(q), len(k)
    return (
        r in (512, 1024, 2048)
        and 4096 <= c <= 65536
        and c % 128 == 0
        and q.shape == (r, 4, 128)
        and k.shape == (c, 128)
        and b.shape == (c,)
        and v.shape == (r,)
        and q.dtype == k.dtype == t.float16
        and b.dtype == t.uint8
        and v.dtype == t.int32
        and all(x.is_contiguous() for x in (q, k, b, v))
        and not t.cuda.is_current_stream_capturing()
        and not (q.data_ptr() % 16 or k.data_ptr() % 16 or b.data_ptr() % 2)
    )


def launch(q, k, b, v, out):
    import torch as t

    entry()(
        q.data_ptr(),
        k.data_ptr(),
        b.data_ptr(),
        v.data_ptr(),
        out.data_ptr(),
        *out.shape,
        t.cuda.current_stream(q.device).cuda_stream,
    )
    return out


def score(q, keys, valid, visible, original):
    import torch

    if not eligible(q, keys, valid, visible):
        return original(q, keys, valid, visible)
    logits = torch.empty((len(q), len(keys)), dtype=torch.float32, device=q.device)
    return launch(q, keys, valid, visible, logits), visible
