"""SM70 replicated HC down-projection using native K partitions for M=8."""
import ctypes as ct
import torch
from torch.nn.functional import linear

try:
    from ._loader import load_lib
    from .asm_gate import gate8
except ImportError:
    from _loader import load_lib
    from asm_gate import gate8

_down = load_lib("hc_down.so").down_launch
_down.argtypes = [ct.c_void_p] * 7 + [ct.c_int] * 4
_down.restype = None


@torch.library.custom_op("v1002x2::project", mutates_args=())
def project(x: torch.Tensor, down: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape[0], down.shape[0]
    if m == 8:
        assert n in (272, 256) and x.shape == (8, 8192) and down.shape[1] == 8192
        assert x.dtype == down.dtype == torch.float16 and x.is_contiguous() and down.is_contiguous()
        parts = 22 if n == 272 else 19
        scratch = x.new_empty((parts, 8, n), dtype=torch.float32)
        lora = x.new_empty((8, 256))
        inj = x.new_empty((8 if n == 272 else 0, 4))
        _down(
            x.data_ptr(), down.data_ptr(), scratch.data_ptr(), None,
            lora.data_ptr(), inj.data_ptr(), torch.cuda.current_stream().cuda_stream,
            n, parts, 2 if n == 272 else 3, 0,
        )
    else:
        from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu
        y = linear(x, down)
        lora = hc_silu(y[:, :256], 4)
        inj = y[:, 256:260].contiguous() if n == 272 else x.new_empty((0, 4))
    return gate8(lora, up, x), inj


@project.register_fake
def fake(x, down, up):
    m = x.shape[0]
    return x.new_empty((m, 2048)), x.new_empty((m if down.shape[0] == 272 else 0, 4))
