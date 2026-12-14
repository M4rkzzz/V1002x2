"""Whole MLP islands for TP4 prefill (2+2 NV6 owner pairs [0,1] and [2,3]; Waves 3–11A)."""
from copy import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.functional import linear
import sm70_2x2_ar as ar

if __package__:
    from .hc_bridge import tp_handle
    from . import brook_pipeline
else:
    from hc_bridge import tp_handle
    import brook_pipeline

FIRST, STOP = 2, 26
_blocks = {}
_brook = int(os.environ.get("BROOK_MODE", "2"))
_verified = set()
_diag_env = os.environ.get("MIRROR_DIAG", "").strip()
_out = Path(_diag_env) if _diag_env else None
_tag_env = os.environ.get("MIRROR_TAG", "").strip()
_marker = ("mirror-" + _tag_env + "-") if _tag_env else ""
_phase = os.environ.get("V1002X2_MIRROR_PHASE", "trial")


def copy_shard(t, group, peer):
    src = t.detach().contiguous().view(torch.uint8).cpu()
    dst = torch.empty_like(src)
    send = dist.isend(src, peer, group)
    dist.recv(dst, peer, group)
    send.wait()
    return dst.view(t.dtype).to(t.device)


class Shards:
    def __init__(self, mlp, group, peer):
        def mirror(t):
            return copy_shard(t, group, peer)

        experts = mlp.experts
        fe = experts.quant_method.moe_kernel.fused_experts
        s = fe._get_scale_caches()
        replica = copy(fe)
        replica._scale_caches = replace(
            s,
            w1_scales_u8=mirror(s.w1_scales_u8),
            w2_scales_u8=mirror(s.w2_scales_u8),
            g1_t=mirror(s.g1_t),
            g2_t=mirror(s.g2_t),
        )
        sh = mlp.shared_expert
        gu = sh.gate_up_proj.weight.as_strided((264, 2048), (2048, 1))
        assert gu[256].data_ptr() == sh.expert_gate.weight.data_ptr()
        dn = sh.down_proj.weight
        w13, w2 = experts.w13_weight, experts.w2_weight
        self.original = (fe, w13, w2, gu, dn)
        self.remote = (replica, mirror(w13), mirror(w2), mirror(gu), mirror(dn))
        self.mlp = mlp
        self.bytes = sum(t.nbytes for t in (*self.remote[1:], s.w1_scales_u8, s.w2_scales_u8, s.g1_t, s.g2_t))

    def __call__(self, x, work=None):
        if work is not None:
            from pair_api import gate as project_gate

            logits = project_gate(x, self.mlp.gate.weight, work)
        else:
            logits = self.mlp.gate(x)[0]
        weights, ids = self.mlp.experts.runner.router.select_experts(
            hidden_states=x, router_logits=logits, input_ids=None,
        )
        ops = torch.ops.vllm_sm70_fn_prefill

        def run(fe, w13, w2, gu, down):
            active = x.new_empty((len(x), 128))
            gate = x.new_empty((len(x), 1))
            ops.silu_mul_split_gate_gen(active, gate, linear(x, gu) if work is None else project_gate(x, gu, work))
            shared = linear(active, down)
            ops.shared_gate_mul_inplace(shared, gate)
            routed = torch.empty_like(x)
            fe._apply_prefill(routed, x, w13, w2, weights, ids, 128)
            return routed, shared

        return *run(*self.original), *run(*self.remote)


def prepare(model):
    import trail

    trail.prepare(model)
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    r = tp.rank_in_group
    used = 0
    for i in range(FIRST, STOP):
        layer = model.layers[i]
        layer.mlp.experts.runner._sm70_compiled_graph_keeps_shared_add = True
        shard = Shards(layer.mlp, tp.cpu_group, tp.ranks[r ^ 2])
        _blocks[i] = layer, model.layers[i + 1].attn_hyper_connection, shard
        used += shard.bytes
    print(f"[mirror_weights] rank={r} layers={len(_blocks)} bytes={used}", flush=True)


def project(h, hc, hidden, residual, reduced, injection, first):
    ops = torch.ops.vllm_sm70_fn_prefill
    out = torch.empty_like(reduced)
    next_inj = torch.empty_like(injection)
    normalized = residual.new_empty((1024, 8192))
    raw = reduced.new_empty((1024, 272))
    lora = reduced.new_empty((1024, 256))
    scratch = reduced.new_empty(8519680, dtype=torch.uint8)
    for start in (0, 1024):
        if start:
            if first:
                ar.mirror_tail(h, reduced)
            else:
                ar.mirror_prefix(h, out)
        p = slice(start, start + 1024)
        ops.hc_combine_norm_h2048(
            hidden[p], normalized, residual[p], reduced[p],
            injection[p], hc.hc_norm.weight, float(hc.config.rms_norm_eps),
        )
        ar.hc_mm(normalized, hc.input_mix_weight_down_block_inject.weight, raw, scratch)
        ops.hc_split_silu_h256(lora, next_inj[p], raw)
        ops.hc_up_gate_mix_h2048(out[p], normalized, lora, hc.input_mix_weight_up.weight)
    return out, next_inj


def local_moe(h, x, shards):
    pair = x.new_empty((len(x) * 2, 2048))
    ar.mirror_gather(h, x, pair)
    pieces = shards(pair)
    reduced = torch.empty_like(x)
    ar.mirror_reduce(h, *pieces, reduced)
    return reduced


def whole(h, a, b, shards, residual, attn, inj):
    y = attn.new_empty((2048, 2048))
    ar.hc_begin(h, attn, attn, y, False)
    h1 = torch.empty_like(residual)
    x, gate = project(h, a, h1, residual, y, inj, True)
    combined = local_moe(h, x, shards)
    h2 = torch.empty_like(residual)
    full = torch.empty_like(attn)
    local, gate2 = project(h, b, h2, h1, combined, gate, False)
    ar.hc_finish(h, local, full)
    return h2, full, gate2


def tail(h, a, b, shards, residual, attn, inj):
    import hc_bridge_var as va

    if va.MIRROR != "off" and va.eligible(len(attn)):
        return va.mirror(h, a, b, shards, residual, attn, inj, local_moe)
    ops = torch.ops.vllm
    h1, norm = ops.qwen38_hc_sequence_combine_norm(
        residual, attn, inj, a.hc_norm.weight,
        float(a.config.rms_norm_eps), False, True, True, None,
    )
    x, gate = ops.qwen4_hc_project_h2048_fused(
        norm, a.input_mix_weight_down_block_inject.weight,
        a.input_mix_weight_up.weight, True, False, 0,
    )
    combined = local_moe(h, x, shards)
    h2, norm = ops.qwen4_exp_hc_combine_norm(h1, combined, gate, b.hc_norm.weight, float(b.config.rms_norm_eps), 4)
    full, gate2 = ops.qwen4_hc_project_h2048_fused(
        norm, b.input_mix_weight_down_block_inject.weight,
        b.input_mix_weight_up.weight, True, True, b._prefill_peer_pull_threshold(),
    )
    return h2, full, gate2


def plain(layer, b, residual, attn, inj):
    h1, block, gate = layer.mlp_hyper_connection.sequence_parallel_combine_and_mix(residual, attn, inj)
    mlp = layer.mlp.forward_partials(block[: len(attn)], hc_sequence_parallel=True)
    return b.sequence_parallel_combine_and_mix(h1, mlp, gate)


def _brook_run(mode, h, a, b, shards, res, attn, inj):
    import hc_bridge_w9 as wb

    if mode == 2 and wb.BROOK != "off":
        return wb.run(h, res, attn, None, inj, wb.weights(a), wb.BROOK, (wb.weights(b), shards))
    return brook_pipeline.run(mode, h, a, b, shards, res, attn, inj)


@torch.library.custom_op("v1002x2::mirror_mlp", mutates_args=())
def segment(
    residual: torch.Tensor, attn: torch.Tensor, injection: torch.Tensor, layer_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layer, b, shards = _blocks[layer_id]
    n = len(attn)
    if n < 4096 or n % 4:
        return plain(layer, b, residual, attn, injection)
    fn = whole if n == 8192 else tail
    if _phase == "shadow":
        return shadow(fn, layer, b, shards, residual, attn, injection)
    if _phase == "control":
        return plain(layer, b, residual, attn, injection)
    args = tp_handle(), layer.mlp_hyper_connection, b, shards, residual, attn, injection
    import w7ops
    import hc_bridge_var as va

    if n == 6144 and w7ops.active == n and _phase == "trial" and va.link is not None:
        return va.pipeline(*args, local_moe)
    if n != 8192 or _phase == "whole":
        return fn(*args)
    if layer_id not in _verified:
        want = whole(*args)
        got = _brook_run(_brook, *args)
        errors = [(x.view(torch.int16) != y.view(torch.int16)).count_nonzero().item() for x, y in zip(want, got, strict=True)]
        assert not any(errors), (layer_id, errors)
        _verified.add(layer_id)
        if _verified == set(range(FIRST, STOP)):
            print(f"[brook] rank={torch.cuda.current_device()} mode={_brook} exact_layers={len(_verified)}", flush=True)
        return got
    return _brook_run(_brook, *args)


@segment.register_fake
def fake(residual, attn, injection, layer_id):
    return (
        torch.empty_like(residual),
        residual.new_empty((4 * residual.shape[0], 2048)),
        torch.empty_like(injection),
    )


def set_step(scheduled):
    global _phase
    if _out is not None:
        _phase = "trial" if (_out / "admitted").exists() else "control"
        if _marker and len(scheduled) == 1:
            (rid,) = scheduled
            if _marker in rid:
                _phase = rid.split(_marker)[1].split("-")[0]
    else:
        _phase = os.environ.get("V1002X2_MIRROR_PHASE", "trial")


def shadow(fn, layer, b, shards, residual, attn, injection):
    h = tp_handle()
    a = layer.mlp_hyper_connection
    got = fn(h, a, b, shards, residual.clone(), attn.clone(), injection.clone())
    ref = plain(layer, b, residual, attn, injection)
    if _out is not None:
        rank = torch.cuda.current_device()
        errors = [(u.view(torch.int16) != v.view(torch.int16)).count_nonzero().item() for u, v in zip(got, ref, strict=True)]
        with (_out / f"live-{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps({"rank": rank, "layer": layer.layer_idx, "n": len(attn), "diff": errors}) + "\n")
    return ref
