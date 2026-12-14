"""Wave 3 + Wave 12A/12B: Bit-exact Volta sm_70 Prefill MoE W13/W2 dispatcher (tiles12 + 128 MiB bucketing)."""
import ctypes as C
import os
import torch

try:
    from ._loader import resolve_artifact
except ImportError:
    from _loader import resolve_artifact

_SIZES = (2048, 4096, 6144, 8192)
_gates = dict(zip(_SIZES, map(int, os.environ.get("W12_GATES", "1,0,1,0").split(",")), strict=True))
_bands = dict(zip(_SIZES, map(int, os.environ.get("W12_BANDS", "32,32,48,48").split(",")), strict=True))
assert set(_gates.values()) <= {0, 1, 2} and set(_bands.values()) <= {0, 16, 24, 32, 48, 64}

P, I = C.c_void_p, C.c_int
_tiles12_path = resolve_artifact("tiles12.so", required=False)
_dispatch_path = resolve_artifact("dispatch.so", required=False)
_cubin_path = resolve_artifact("_C.abi3.40.sm_70.cubin", required=False)

lib = None
_is_tiles12 = False
if _tiles12_path.is_file() and _cubin_path.is_file():
    lib = C.CDLL(str(_tiles12_path))
    lib.bind_pf12.argtypes = [C.c_char_p]
    lib.prefill12.argtypes = [I, I, I, C.c_float, I, P, P, I, I]
    _is_tiles12 = True
elif _dispatch_path.is_file() and _cubin_path.is_file():
    lib = C.CDLL(str(_dispatch_path))
    lib.bind_pf.argtypes = [C.c_char_p]
    lib.prefill.argtypes = [I, I, I, C.c_float, I, P, P]

seen = set()


def apply(
    out, x, ids, wt, w1, s1, g1, w2, s2, g2, counts, offsets, cursors,
    tok, sorted_wt, ex, start, cnt, nt, act, accum, mode, shared, gate, scale, limit,
):
    m = x.shape[0]
    if mode != 3 or lib is None:
        return torch.ops._C.skinny_moe_qpn_prefill_sm70(
            out, x, ids, wt, w1, s1, g1, w2, s2, g2, counts, offsets, cursors,
            tok, sorted_wt, ex, start, cnt, nt, act, accum, mode, shared, gate, scale, limit,
        )
    if not seen:
        rc = (lib.bind_pf12 if _is_tiles12 else lib.bind_pf)(bytes(_cubin_path))
        assert rc == 0, rc
    assert ids.shape == (m, 8) and x.shape == (m, 2048) and act.shape == (8 * m, 128)
    assert g2.numel() == 256 and g1.numel() in (256, 512)
    assert accum.dtype == torch.int32 and accum.numel() >= 8 * m
    if m == 6144:
        import w7ops
        use_bucket12 = bool(w7ops.bucket12)
    else:
        use_bucket12 = False
    if use_bucket12:
        # Wave 12A: Align 6144 W2 partial buffer to 128 MiB allocator size class.
        buf = x.new_empty((65536, 1024))[:49152]
    else:
        buf = x.new_empty((8 * m, 1024 if m > 4096 else 2048))
    a = (P * 24)(
        *(
            z.data_ptr() if z is not None else None
            for z in (
                out, x, ids, wt, w1, s1, g1, w2, s2, g2, counts, offsets, cursors,
                tok, sorted_wt, ex, start, cnt, nt, act, buf, accum, shared, gate,
            )
        )
    )
    stream = torch.cuda.current_stream().cuda_stream
    if _is_tiles12:
        rc = lib.prefill12(
            m, ids.element_size() == 8, g1.numel() // 256, limit, scale, a, stream,
            _gates.get(m, 0), _bands.get(m, 0),
        )
    else:
        rc = lib.prefill(m, ids.element_size() == 8, g1.numel() // 256, limit, scale, a, stream)
    assert rc == 0, rc
    if m in _bands and m not in seen:
        if _is_tiles12:
            print(
                f"[w3moe] rank={torch.cuda.current_device()} rows={m} w13=32 down=1 w12 gate={_gates[m]} band={_bands[m]}",
                flush=True,
            )
        else:
            print(f"[w3moe] rank={torch.cuda.current_device()} rows={m} w13=32 down=1", flush=True)
    seen.add(m)
