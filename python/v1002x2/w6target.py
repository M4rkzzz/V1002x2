"""Wave 6D: Direct 8-row TP4 2x2 NVLink2/PCIe vocabulary embedding gather."""
import ctypes as C
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

P = C.c_void_p
_lib = None


def _entry():
    global _lib
    if _lib is None:
        lib = load_lib("libembed_gather_2x2.so")
        lib.gather.argtypes = [P, P, P, C.c_int, P, P]
        _lib = lib.gather
    return _lib


def gather(runner, ids, out, verify):
    from hc_bridge import tp_handle

    table = runner.model.language_model.model.embed_tokens.weight
    rank = torch.cuda.current_device()
    if verify:
        assert ids.shape == (8,) and ids.dtype == torch.int32 and ids.is_contiguous()
        assert table.shape == (62080, 2048) and table.is_contiguous() and table.dtype == torch.half
        assert out.shape == (8, 2048) and out.dtype == torch.half and out.is_contiguous()
        gold = out.clone()
    status = _entry()(
        tp_handle(),
        ids.data_ptr(),
        table.data_ptr(),
        rank * 62080,
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    assert not status, status
    if verify:
        assert torch.equal(gold.view(torch.int16), out.view(torch.int16))
        print(f"[w6d] rank={rank} step8 direct=1 exact=1", flush=True)
    return out
