"""TP4 H=2048: combine the local MoE before the dual-island exchange."""
import ctypes as ct
import json
import os
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib


class Args(ct.Structure):
    _fields_ = [(k, ct.c_void_p) for k in ("x", "codes", "scales", "global_scale", "perm", "ids", "offsets", "out")]


lib = load_lib("rill.so")
lib.start_w13.argtypes = [ct.c_int, Args, ct.c_void_p]
MODE = int(os.environ.get("RILL_MODE", "1"))


def tiled(layer, x, front):
    out = x.new_empty(64, 128)
    tensors = (x, layer.w1, layer.s.w1_scales_u8, layer.s.g1_t, *front[3:6], out)
    a = Args(*(t.data_ptr() for t in tensors))
    status = lib.start_w13(MODE, a, torch.cuda.current_stream().cuda_stream)
    assert status == 0, status
    return out


def check_scales(layers):
    scales = torch.stack([l.s.g1_t.reshape(256) for l in layers])
    assert scales.dtype == torch.float32
    peak = scales.abs().amax().item()
    assert peak <= 0.015, peak
    return peak


_layers = []
_counter = None
_front = None
_w2 = None
enabled = False


class Layer:
    def __init__(self, block):
        self.block = block
        ex = block.experts
        fe = ex.quant_method.moe_kernel.fused_experts
        self.w1, self.w2 = ex.w13_weight, ex.w2_weight
        self.s = fe._get_scale_caches()
        shared = block.shared_expert
        self.rw = block.gate._sm70_mtp_router_packed
        self.sw = shared.gate_up_proj._sm70_mtp_shared_packed
        self.dw = shared.down_proj.weight
        self.gw = shared.expert_gate.weight
        assert self.rw.shape == (32, 32, 2, 4, 8, 8) and self.sw.shape == (8, 128, 2, 32, 8)
        assert self.dw.shape == (2048, 128) and self.gw.shape == (1, 2048)
        assert fe._w13_scale_mode == 3 and fe._scale_mode == 0 and fe._swiglu_limit() == 0.0
        assert self.w1.shape == (256, 256, 1024) and self.w2.shape == (256, 2048, 64)
        assert not block.is_sequence_parallel and not ex.runner._fused_output_is_reduced

    def front(self, x, mode):
        c = torch.ops._C
        logits = x.new_empty(8, 256)
        act = x.new_empty(8, 128)
        weights = x.new_empty((8, 8), dtype=torch.float32)
        perm = x.new_empty(64, dtype=torch.int32)
        groups = torch.empty_like(perm)
        offsets = x.new_empty(65, dtype=torch.int32)
        gate = None
        if mode == 0:
            r = torch.ops.vllm_sm70_router
            ids = perm.view(8, 8).new_empty((8, 8))
            c.qwen38_router_batch_sm70_out(logits, x, self.rw)
            c.qwen38_shared_up_batch_fp32_sm70_out(act, x.new_empty(0, dtype=torch.float32), x, self.sw)
            r.top8_e256_batch(weights, ids, torch.empty_like(ids), logits)
            r.plan_skinny_routes_e256(perm, groups, offsets, ids.view(-1))
        elif mode == 1:
            c.qwen38_router_shared_up_plan_e256_sm70_out(
                logits, act, weights, perm, groups, offsets, _counter, x, self.rw, self.sw,
            )
        else:
            gate = x.new_empty(8)
            args = (x, self.rw, self.sw, logits, act, weights, perm, groups, offsets, _counter, self.gw, gate)
            status = _front(*(t.data_ptr() for t in args), torch.cuda.current_stream().cuda_stream)
            if status:
                raise RuntimeError(f"island_moe_front: CUDA status {status}")
        return logits, act, weights, perm, groups, offsets, gate

    def middle(self, x, front):
        _, _, _, perm, groups, offsets, _ = front
        inter = x.new_empty(64, 128)
        torch.ops._C.skinny_moe_qpn_w13_silu_sm70(
            x, self.w1, self.s.w1_scales_u8, self.s.g1_t,
            perm, groups, offsets, 8, inter, 8, 8, 3, 0.0,
        )
        return inter

    def tail(self, x, front, inter, fuse):
        _, act, weights, perm, groups, offsets, gate = front
        out = torch.empty_like(x)
        c = torch.ops._C
        if fuse:
            args = (self.w2, self.s.w2_scales_u8, self.s.g2_t, inter, weights, perm, groups, offsets, act, self.dw, gate, out)
            status = _w2(*(t.data_ptr() for t in args), torch.cuda.current_stream().cuda_stream)
            if status:
                raise RuntimeError(f"island_moe_w2: CUDA status {status}")
        else:
            y2 = x.new_empty(64, 2048)
            shared = torch.empty_like(x)
            c.skinny_moe_qpn_sm70(
                inter, self.w2, self.s.w2_scales_u8, self.s.g2_t, perm, groups, offsets,
                8, y2, True, 8, 1, 1, 0,
            )
            torch.ops.vllm_sm70_router.skinny_weighted_reduce(out, y2.view(8, 8, 2048), weights)
            c.qwen38_shared_down_gated_sm70_out(shared, x, act, self.dw, self.gw)
            out = shared + out
        return out


def diff(a, b):
    return (a.view(torch.uint8) != b.view(torch.uint8)).count_nonzero()


def by_slot(front):
    _, _, _, perm, groups, offsets, _ = front
    i = torch.arange(64, device=perm.device, dtype=torch.int32)
    rank = torch.searchsorted(offsets[1:], i, right=True)
    return groups[rank].gather(0, torch.argsort(perm))


def compare_front(a, b):
    return [
        diff(a[0], b[0]), diff(a[1], b[1]), diff(a[2], b[2]),
        diff(by_slot(a), by_slot(b)), diff(a[4], b[4]), diff(a[5], b[5]),
    ]


def verify(tp):
    from torch import distributed as dist
    from vllm import _custom_ops as ops

    assert ops._load_native_sm70_router()
    gen = torch.Generator(device="cuda").manual_seed(80712)
    unit = torch.zeros((8, 128), device="cuda", dtype=torch.float16)
    unit[:, 0] = 1
    down = unit[0].expand(2048, 128).contiguous()
    peak = check_scales(_layers)
    maximum = torch.stack([l.s.w1_scales_u8.amax() for l in _layers]).max().item()
    assert maximum == 126, maximum
    metrics = []
    for i in range(8):
        x = torch.empty((8, 2048), device="cuda", dtype=torch.float16)
        x.normal_(std=(0.0, 0.1, 0.4, 0.8, 1.0, 2.0, 0.0001, 0.7)[i], generator=gen)
        if i == 3:
            x[1:] = x[0:1].clone()
        for l in _layers:
            baseline = l.front(x, 0)
            stock = l.front(x, 1)
            exact = l.front(x, 2)
            gate = torch.empty_like(x)
            torch.ops._C.qwen38_shared_down_gated_sm70_out(gate, x, unit, down, l.gw)
            u = l.middle(x, baseline)
            v = tiled(l, x, exact)
            before = l.tail(x, baseline, u, False)
            after = l.tail(x, exact, v, True)
            metrics.append(
                torch.stack([
                    *compare_front(baseline, stock), *compare_front(baseline, exact),
                    diff(u, v), diff(before, after), _counter.count_nonzero(),
                    diff(gate[:, 0].contiguous(), exact[-1]),
                ])
            )
    data = torch.stack(metrics).cpu()
    dist.all_reduce(data, group=tp.cpu_group)
    totals = data.sum(0).tolist()
    fields = ["logits", "shared", "weights", "ids", "gids", "offsets"]
    result = dict(
        rank=tp.rank_in_group, trials=len(metrics), world=tp.world_size,
        stock=dict(zip(fields, totals[:6])), custom=dict(zip(fields, totals[6:12])),
        middle=totals[12], tail=totals[13], counter=totals[14], gate=totals[15],
        selected=not any(totals[6:]),
    )
    print("[island_moe] " + json.dumps(result), flush=True)
    assert result["selected"]
    print(f"[rill] rank={tp.rank_in_group} peak={peak} mode={MODE} scales_max={maximum}", flush=True)
    return result["selected"]


def prepare(model):
    global _front, _w2, _counter, enabled
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    front_lib = load_lib("front.so")
    _front, _w2 = front_lib.start_front, front_lib.start_w2
    _front.argtypes = _w2.argtypes = [ct.c_void_p] * 13
    _counter = torch.zeros(1, device="cuda", dtype=torch.int32)
    _layers.extend(Layer(l.mlp) for l in model.layers)
    assert tp.world_size == 4 and len(_layers) == 40
    enabled = verify(tp)


@torch.library.custom_op("v1002x2::spark_moe", mutates_args=())
def decode(x: torch.Tensor, idx: int) -> torch.Tensor:
    layer = _layers[idx]
    if x.shape[0] != 8 or not enabled:
        return layer.block(x)
    if __package__:
        from .hc_bridge import tp_handle
    else:
        from hc_bridge import tp_handle
    import sm70_2x2_ar as ar

    plan = layer.front(x, 2)
    inter = tiled(layer, x, plan)
    summed = layer.tail(x, plan, inter, True)
    if 1 <= idx < 39:
        return summed
    out = torch.empty_like(x)
    ar.all_reduce_out(tp_handle(), summed, out)
    return out


@decode.register_fake
def fake(x, idx):
    return torch.empty_like(x)
