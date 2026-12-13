"""Wave 5 (4F): Fused draft head post-processing (compact64 + local16 + global16)."""
import ctypes as C
import torch

try:
    from ._loader import load_lib
    from .draft4 import project
except ImportError:
    from _loader import load_lib
    from draft4 import project

lib = load_lib("libdraft_head_post.so")
p = C.c_void_p
lib.compact64.argtypes = [p] * 4
lib.local16.argtypes = [p] * 6 + [C.c_int, p]
lib.global16.argtypes = [p] * 4


def candidates(head, x):
    from vllm.distributed import tensor_model_parallel_all_gather

    x = x.contiguous()
    st = torch.cuda.current_stream().cuda_stream
    coarse = x.new_empty((7, 62080))
    project(x, coarse, head._draft4)
    scratch = x.new_empty((7, 1024), dtype=torch.int32)
    idx = x.new_empty((7, 64), dtype=torch.long)
    score = x.new_empty((7, 64), dtype=torch.float32)
    wire = scratch.new_empty((7, 32))
    if not hasattr(head, "_w5_counter"):
        head._w5_counter = scratch.new_zeros(7)
    rc = lib.compact64(coarse.data_ptr(), scratch.data_ptr(), idx.data_ptr(), st)
    assert rc == 0, rc
    rc = lib.local16(
        *(t.data_ptr() for t in (x, head.weight, idx, score, head._w5_counter, wire)),
        int(head.start), st,
    )
    assert rc == 0, rc
    raw = tensor_model_parallel_all_gather(wire, dim=0)
    ids = idx.new_empty((7, 16))
    values = score.new_empty((7, 16))
    rc = lib.global16(raw.data_ptr(), ids.data_ptr(), values.data_ptr(), st)
    assert rc == 0, rc
    if not head._draft4_seen and torch.cuda.is_current_stream_capturing():
        head._draft4_seen = True
        print(f"[draft4] rank={torch.cuda.current_device()} post=4f width=64 bytes=71516160", flush=True)
    return ids, values
