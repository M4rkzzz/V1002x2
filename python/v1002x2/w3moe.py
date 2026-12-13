"""Wave 3 (9B): Bit-exact Volta sm_70 Prefill MoE W13/W2 dispatcher."""
import ctypes as C
import torch

try:
    from ._loader import resolve_artifact
except ImportError:
    from _loader import resolve_artifact

P, I = C.c_void_p, C.c_int
_dispatch_path = resolve_artifact("dispatch.so", required=False)
_cubin_path = resolve_artifact("_C.abi3.40.sm_70.cubin", required=False)
lib = None
if _dispatch_path.is_file() and _cubin_path.is_file():
    lib = C.CDLL(str(_dispatch_path))
    lib.prefill.argtypes = [I, I, I, C.c_float, I, P, P]
    lib.bind_pf.argtypes = [C.c_char_p]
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
        rc = lib.bind_pf(bytes(_cubin_path))
        assert rc == 0, rc
    assert ids.shape == (m, 8) and x.shape == (m, 2048) and act.shape == (8 * m, 128)
    assert g2.numel() == 256 and g1.numel() in (256, 512)
    assert accum.dtype == torch.int32 and accum.numel() >= 8 * m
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
    rc = lib.prefill(m, ids.element_size() == 8, g1.numel() // 256, limit, scale, a, torch.cuda.current_stream().cuda_stream)
    assert rc == 0, rc
    if not seen or (m in (2048, 4096, 8192) and m not in seen):
        seen.add(m)
        print(f"[w3moe] rank={torch.cuda.current_device()} rows={m} w13=32 down=1", flush=True)
