"""Wave 9A + Wave 11A: Variable-M (4096..8192) FP16 row-owner HC bridge and 6144 locked-algo Brook pipeline."""
import os
import torch

try:
    import w9_link as link
except ImportError:
    link = None

if __package__:
    from .hc_bridge_w9 import weights
else:
    from hc_bridge_w9 import weights

ORD = os.getenv("W9A", "split") if link is not None else "off"
MIRROR = os.getenv("W9A_MIRROR", "split") if link is not None else "off"


def eligible(m):
    return link is not None and 4096 <= m < 8192 and m % 4 == 0


def combine(h, res, first, second, inj, p):
    n = len(res)
    mid = n // 2
    y = first.new_empty((n, 2048))
    hidden = torch.empty_like(res)
    xn = torch.empty_like(res)
    link.hc_begin_var(h, first, first if second is None else second, y, second is not None, False)
    for part in (slice(0, mid), slice(mid, n)):
        if part.start:
            link.hc_midpoint_var(h, y, False, False)
        torch.ops.vllm_sm70_fn_prefill.hc_combine_norm_h2048(
            hidden[part], xn[part], res[part], y[part], inj[part], p[0], p[3]
        )
    return hidden, xn


def project(h, xn, p, mode):
    n = len(xn)
    ops = torch.ops.vllm_sm70_fn_prefill
    raw = torch.nn.functional.linear(xn, p[1])
    low = xn.new_empty((n, 256))
    gate = xn.new_empty((n, 4))
    ops.hc_split_silu_h256(low, gate, raw)
    del raw
    local = xn.new_empty((n, 2048))
    full = xn.new_empty((4 * n, 2048))
    if mode == "split":
        # Preserve original 64-row up CTAs; publish only floor(n/2) rows.
        mid = ((n // 2 + 63) // 64) * 64
        ops.hc_up_gate_mix_h2048(local[:mid], xn[:mid], low[:mid], p[2])
        link.hc_prefix_var(h, local, full, 0)
        ops.hc_up_gate_mix_h2048(local[mid:], xn[mid:], low[mid:], p[2])
    else:
        ops.hc_up_gate_mix_h2048(local, xn, low, p[2])
        link.hc_prefix_var(h, local, full, 0)
    link.hc_finish_var(h, local, full)
    return full, gate


def run(h, res, first, second, inj, p, mode):
    hidden, xn = combine(h, res, first, second, inj, p)
    full, gate = project(h, xn, p, mode)
    return hidden, full, gate


def mirror(h, a, b, shards, res, attn, inj, local_moe):
    pa, pb = weights(a), weights(b)
    ops = torch.ops.vllm
    h1, xn = combine(h, res, attn, None, inj, pa)
    x, gate = ops.qwen4_hc_project_h2048_fused(xn, pa[1], pa[2], True, False, 0)
    z = local_moe(h, x, shards)
    h2, xn = ops.qwen4_exp_hc_combine_norm(h1, z, gate, pb[0], pb[3], 4)
    full, g2 = project(h, xn, pb, MIRROR)
    return h2, full, g2


def pipeline(h, a, b, shards, res, attn, inj, local_moe):
    """Wave 11A: 6144 half-split Brook pipeline with locked cuBLASLt split-K algorithms."""
    pa, pb = weights(a), weights(b)
    ops = torch.ops.vllm_sm70_fn_prefill
    m = len(res)
    k = m // 2
    y = attn.new_empty((m, 2048))
    local = torch.empty_like(y)
    hidden = torch.empty_like(res)
    full = torch.empty_like(attn)
    gate = torch.empty_like(inj)
    norm = res.new_empty((k, 8192))
    low = res.new_empty((k, 256))
    import pair_api

    raw = res.new_empty((k, 272))
    work = res.new_empty(8519680, dtype=torch.uint8)

    def _proj(x, z, prev, p, h_out, out, g):
        ops.hc_combine_norm_h2048(h_out, norm, x, z, prev, p[0], p[3])
        pair_api.mm(norm, p[1], raw, work)
        ops.hc_split_silu_h256(low, g, raw)
        ops.hc_up_gate_mix_h2048(out, norm, low, p[2])

    h1 = torch.empty_like(norm)
    x = torch.empty_like(local[:k])
    g = torch.empty_like(gate[:k])
    run_shards = (lambda pair: shards(pair, work)) if k == 768 else shards
    link.hc_begin_var(h, attn, attn, y, False, False)
    for part in (slice(0, k), slice(k, m)):
        if part.start:
            link.hc_midpoint_var(h, y, False, False)
            link.hc_prefix_var(h, local, full, 0)
        _proj(res[part], y[part], inj[part], pa, h1, x, g)
        z = local_moe(h, x, run_shards)
        _proj(h1, z, g, pb, hidden[part], local[part], gate[part])
    link.hc_finish_var(h, local, full)
    return hidden, full, gate
