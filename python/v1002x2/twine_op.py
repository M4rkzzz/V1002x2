"""Static M8 exact 1-step sequential GDN verifier for Volta sm_70."""
import ctypes as C
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

P = C.c_void_p
I = C.c_int
lib = load_lib("twine.so")
lib.twine_run.argtypes = [P] * 21 + [I] * 9 + [C.c_float] + [I] * 6 + [P]
lib.twine_commit.argtypes = [P, I, P, P, P]
lib.twine_flush.argtypes = [P] * 6 + [I] * 5 + [P]


def verify_tree(
    qkv, a, b, A, dt, state, out, cu, idx, rbuf, rn, rmap, ckt, cks,
    z, norm, eps, conv, w, acc, plan=None, record=None, splits=16,
):
    ptrs = (qkv, a, b, A, dt, state, out, cu, idx, rbuf, rn, rmap, ckt, cks, z, norm, conv, w, acc)
    assert qkv.shape == (8, 2048) and A.dtype == torch.float32 and dt.dtype == torch.float16
    assert z.shape == (8, 8, 128) and out.is_contiguous() and splits in (8, 16)
    err = lib.twine_run(
        *(t.data_ptr() for t in ptrs),
        plan.data_ptr() if plan is not None else None,
        record.data_ptr() if record is not None else None,
        splits, state.stride(0), len(state), qkv.stride(0),
        a.stride(0), b.stride(0), rbuf.numel() // 24832, z.stride(0),
        norm.dtype == torch.float32, eps, *conv.stride(), conv.shape[2], *w.stride(),
        torch.cuda.current_stream().cuda_stream,
    )
    assert err == 0, err


def commit(records, path, count):
    err = lib.twine_commit(
        records.data_ptr(), len(records), path.data_ptr(), count.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    assert err == 0, err


def flush(state, idx, rb, n, side, slot):
    err = lib.twine_flush(
        state.data_ptr(), idx.data_ptr(), rb.data_ptr(), n.data_ptr(), side.data_ptr(),
        slot.data_ptr() if slot is not None else None,
        len(idx), idx.stride(0), state.stride(0), len(state), rb.numel() // 24832,
        torch.cuda.current_stream().cuda_stream,
    )
    assert err == 0, err
