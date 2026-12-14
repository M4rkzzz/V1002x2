"""Wave 10D: Single-kernel fused TP4 FP16 QSA prefill Q/K RMSNorm + RoPE + output-gate split."""
import ctypes as c
from functools import lru_cache
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

_p = c.c_void_p


@lru_cache(None)
def _launch():
    f = load_lib("libqsa_front_fuse.so").w10d
    f.argtypes = [_p] * 4 + [c.c_int64] * 2 + [_p] * 4 + [c.c_float, c.c_int, _p]
    f.restype = None
    return f


def fused(layer, x, pos):
    m = x.shape[0]
    q = x.new_empty((m, 1024))
    k = x.new_empty((m, 256))
    g = x.new_empty((m, 1024))
    cache = layer.rotary_emb._match_cos_sin_cache_dtype(x)
    _launch()(
        x.data_ptr(),
        layer.q_norm.weight.data_ptr(),
        layer.k_norm.weight.data_ptr(),
        pos.data_ptr(),
        pos.stride(0) if pos.ndim == 2 else 0,
        pos.stride(-1),
        cache.data_ptr(),
        q.data_ptr(),
        k.data_ptr(),
        g.data_ptr(),
        layer.q_norm.variance_epsilon,
        m,
        torch.cuda.current_stream(x.device).cuda_stream,
    )
    return q, k, x[:, 2304:], g


def project(layer, x, pos, mode):
    if layer.q_norm.weight.dtype != torch.float16 or layer.k_norm.weight.dtype != torch.float16:
        return layer._project_qkv_gate(x, pos)
    y = fused(layer, x, pos)
    if mode == "compare":
        ref = layer._project_qkv_gate(x, pos)
        counts = torch.stack([(a.view(torch.int16) != b.view(torch.int16)).sum() for a, b in zip(y, ref)]).tolist()
        if any(counts):
            raise AssertionError(("W10D q,k,v,gate", layer.layer_name, len(x), counts))
        print("W10D match", layer.layer_name, len(x), counts, flush=True)
        return ref
    return y
