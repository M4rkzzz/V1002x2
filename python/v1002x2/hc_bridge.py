"""Cut-through TP4 HC for prefill blocks (Waves 3–11A: full 8K, variable 4K–8K, and small-tail 256–768)."""
import torch
import sm70_2x2_ar as ar


def bridge(h, residual, first, second, injection, norm, down, up, eps):
    reduced = first.new_empty((2048, 2048))
    local = torch.empty_like(reduced)
    gathered = torch.empty_like(first)
    hidden = torch.empty_like(residual)
    next_inj = injection.new_empty((2048, 4))
    normalized = residual.new_empty((1024, 8192))
    tmp = first.new_empty(8519680, dtype=torch.uint8)
    raw = first.new_empty((1024, 272))
    lora = first.new_empty((1024, 256))
    ops = torch.ops.vllm_sm70_fn_prefill
    ar.hc_begin(h, first, first if second is None else second, reduced, second is not None)
    for start in (0, 1024):
        if start:
            ar.hc_midpoint(h, reduced, local)
        part = slice(start, start + 1024)
        ops.hc_combine_norm_h2048(
            hidden[part], normalized, residual[part], reduced[part],
            injection[part], norm, float(eps),
        )
        ar.hc_mm(normalized, down, raw, tmp)
        ops.hc_split_silu_h256(lora, next_inj[part], raw)
        ops.hc_up_gate_mix_h2048(local[part], normalized, lora, up)
    ar.hc_finish(h, local, gathered)
    return hidden, gathered, next_inj


def tp_handle():
    from vllm.distributed import get_tp_group
    return get_tp_group().device_communicator._sm70_2x2_handle


@torch.library.custom_op("v1002x2::hc_sequence", mutates_args=())
def hc_sequence(
    residual: torch.Tensor, first: torch.Tensor, second: torch.Tensor | None,
    injection: torch.Tensor, norm: torch.Tensor, down: torch.Tensor, up: torch.Tensor,
    eps: float, packed: bool, defer_min_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import hc_bridge_var as va
    import hc_bridge_w9 as wb

    m = first.shape[0] // (2 if packed else 1)
    if (m == 8192 and wb.ORD != "off") or (va.eligible(m) and va.ORD != "off"):
        if packed:
            first, second = first.chunk(2, dim=0)
        plan = wb if m == 8192 else va
        return plan.run(tp_handle(), residual, first, second, injection, (norm, down, up, float(eps)), plan.ORD)
    if first.shape[0] == (16384 if packed else 8192):
        if packed:
            first, second = first.chunk(2, dim=0)
        return bridge(tp_handle(), residual, first, second, injection, norm, down, up, eps)
    import trail

    if trail.active:
        return trail.bridge(residual, first, second, injection, norm, down, up, eps, packed)
    hidden, x = torch.ops.vllm.qwen38_hc_sequence_combine_norm(
        residual, first, injection, norm, eps, packed, True, True, second,
    )
    block, next_inj = torch.ops.vllm.qwen4_hc_project_h2048_fused(
        x, down, up, True, True, defer_min_m,
    )
    return hidden, block, next_inj


@hc_sequence.register_fake
def fake(residual, first, second, injection, norm, down, up, eps, packed, defer_min_m):
    rows = residual.shape[0]
    return (
        torch.empty_like(residual),
        residual.new_empty((4 * rows, 2048)),
        residual.new_empty((rows, 4)),
    )
