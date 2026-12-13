"""M8-only TP4 current::surge route."""
import os
import sys
import torch

try:
    from .current_op import fuse
except ImportError:
    from current_op import fuse

MODE = int(os.environ.get("CURRENT_MODE", "8"))
SEEN = set()


def current(partial, delta, base, residual, norm_weight, scales, ahead):
    from vllm.distributed import get_tp_group
    comm = get_tp_group().device_communicator
    handle = comm._sm70_2x2_handle
    assert handle and 1 <= MODE <= 8
    assert all(t.is_contiguous() and t.dtype == torch.float16 for t in (partial, delta, base, norm_weight))
    assert residual.is_contiguous() and residual.dtype in (torch.float16, torch.float32)
    assert delta.shape == (8, 2, 128) and base.shape == (2, 2048) and norm_weight.shape == (2048,)
    if scales is not None:
        assert scales.dtype == torch.float32 and scales.is_contiguous() and residual.dtype == torch.float32
    if ahead is not None:
        assert ahead.is_contiguous() and ahead.dtype == torch.float16 and ahead.shape == (64, 128, 8, 16)
    y = torch.empty_like(partial)
    z = torch.empty_like(partial, dtype=torch.float32)
    warm = ahead if MODE > 4 else None
    fuse(handle, (MODE - 1) % 4 + 1, partial, delta, base, residual, norm_weight, scales, y, z, warm)
    key = (base.data_ptr(), int(torch.cuda.is_current_stream_capturing()))
    if key not in SEEN:
        SEEN.add(key)
        print(
            f"[current] rank={partial.device.index} base={key[0]} capture={key[1]} "
            f"mode={MODE} scale={int(scales is not None)} fp32={int(residual.dtype==torch.float32)} ahead={int(warm is not None)}",
            file=sys.stderr, flush=True,
        )
    return y, z
