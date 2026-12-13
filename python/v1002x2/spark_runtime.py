"""Concrete FULL decode graph HC transition at 78 boundaries (spark::arc)."""
import ctypes as ct
import os
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

lib = load_lib("loom.so")
Ptrs = ct.c_void_p * 10
lib.execute.argtypes = [ct.c_int, ct.c_void_p, Ptrs, ct.c_int, ct.c_void_p]
lib.seats.argtypes = [ct.c_int]
size = lib.size_spark()
MODE = int(os.environ.get("SPARK_MODE", "4"))
_seen = set()


def mix(module, res, first, prev, pos):
    return transition(
        res, first, prev, module.hc_norm.weight,
        module.input_mix_weight_down_block_inject.weight,
        module.input_mix_weight_up.weight, pos,
    )


@torch.library.custom_op("v1002x2::spark_transition", mutates_args=())
def transition(
    res: torch.Tensor, a: torch.Tensor, prev: torch.Tensor, scale: torch.Tensor,
    down: torch.Tensor, up: torch.Tensor, pos: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.compilation.sm70_decode_graph import is_sm70_decode_graph_compiling
    if __package__:
        from . import spark_moe
    else:
        import spark_moe

    if a.shape[0] != 8 or (pos % 2 == 0 and not spark_moe.enabled):
        from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm
        if __package__:
            from .asm_project import project
        else:
            from asm_project import project

        hidden, x = hc_combine_norm(res, a, prev, scale, 1.0e-6, 4)
        block, inj = project(x, down, up)
        return hidden, block, inj
    if __package__:
        from .hc_bridge import tp_handle
    else:
        from hc_bridge import tp_handle

    assert is_sm70_decode_graph_compiling()
    if pos not in _seen:
        assert a.shape == (8, 2048) and res.shape == (8, 8192) and prev.shape == (8, 4) and prev.stride(1) == 1
        assert down.shape == (272, 8192) and up.shape == (8192, 256) and scale.numel() == 8192
        assert all(x.dtype == torch.float16 and x.is_contiguous() for x in (res, a, scale, down, up))
        assert prev.dtype == torch.float16
        _seen.add(pos)
        if len(_seen) == 78:
            assert _seen == set(range(1, 80)) - {2}
            print(f"[arc] rank={torch.cuda.current_device()} mode={MODE} sites={len(_seen)}", flush=True)
    hidden = torch.empty_like(res)
    out = torch.empty_like(a)
    inj = a.new_empty(8, 4)
    work = a.new_empty(size, dtype=torch.uint8)
    args = Ptrs(*(x.data_ptr() for x in (a, res, prev, scale, down, up, hidden, out, inj, work)))
    status = lib.execute(MODE, tp_handle(), args, prev.stride(0), torch.cuda.current_stream().cuda_stream)
    assert not status, status
    return hidden, out, inj


@transition.register_fake
def fake(res, a, prev, scale, down, up, pos):
    return torch.empty_like(res), torch.empty_like(a), a.new_empty((a.shape[0], 4))
