"""Custom op boundary for FP16 HC up-projection and gating on Volta sm_70."""
import ctypes as ct
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

_launch = load_lib("hc_up.so").hc_launch
_launch.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int]
_launch.restype = None


@torch.library.custom_op("v1002x2::gate8", mutates_args=())
def gate8(a: torch.Tensor, w: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if a.shape[0] == 8:
        assert a.shape == (8, 256) and w.shape == (8192, 256) and x.shape == (8, 8192)
        assert a.dtype == w.dtype == x.dtype == torch.float16
        assert a.is_contiguous() and w.is_contiguous() and x.is_contiguous()
        out = x.new_empty((8, 2048))
        _launch(
            a.data_ptr(), w.data_ptr(), x.data_ptr(), out.data_ptr(),
            torch.cuda.current_stream().cuda_stream, 32, 4,
        )
        return out
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix
    return hc_gate_mix(x, torch.nn.functional.linear(a, w), 4)


@gate8.register_fake
def fake(a, w, x):
    return x.new_empty((x.shape[0], 2048))
