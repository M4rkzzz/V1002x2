"""Wave 9B: Full-owner HC bridge with optional locked-512 split schedule."""
import os
import torch
import sm70_2x2_ar as ar

try:
    import w9_link as link
except ImportError:
    link = None

ORD = os.getenv("W9B", "off") if link is not None else "off"
BROOK = os.getenv("W9B_BROOK", "off") if link is not None else "off"
F = slice(0, 1024)
T = slice(1024, 2048)
Q = slice(0, 512)
S = slice(512, 1024)


def weights(layer):
    return (
        layer.hc_norm.weight,
        layer.input_mix_weight_down_block_inject.weight,
        layer.input_mix_weight_up.weight,
        float(layer.config.rms_norm_eps),
    )


def run(h, residual, first, second, inj, params, mode, brook=None):
    ops = torch.ops.vllm_sm70_fn_prefill
    reduced = first.new_empty((2048, 2048))
    local = torch.empty_like(reduced)
    full = torch.empty_like(first)
    hidden = torch.empty_like(residual)
    gate = torch.empty_like(inj)
    norm = residual.new_empty((1024, 8192))
    raw = first.new_empty((1024, 272))
    low = first.new_empty((1024, 256))
    work = first.new_empty(8519680, dtype=torch.uint8)
    if brook:
        params2, shards = brook
        last = torch.empty_like(hidden)
        gate2 = torch.empty_like(gate)
        x = torch.empty_like(local)
    else:
        x = local

    def combine(part, z, at=0):
        length = part.stop - part.start
        ops.hc_combine_norm_h2048(
            hidden[part], norm[at : at + length], residual[part], z, inj[part], params[0], params[3]
        )

    def project(part, output, nxt, p):
        n = part.stop - part.start
        mm = link.hc_mm512 if n == 512 else ar.hc_mm
        mm(norm[:n], p[1], raw[:n], work)
        ops.hc_split_silu_h256(low[:n], nxt[part], raw[:n])
        ops.hc_up_gate_mix_h2048(output[part], norm[:n], low[:n], p[2])

    def end(part):
        pair = x.new_empty((2048, 2048))
        ar.mirror_gather(h, x[part], pair)
        planes = shards(pair)
        z = torch.empty_like(x[part])
        ar.mirror_reduce(h, *planes, z)
        ops.hc_combine_norm_h2048(last[part], norm, hidden[part], z, gate[part], params2[0], params2[3])
        project(part, local, gate2, params2)

    early = mode != "pull"
    link.hc_begin_var(h, first, first if second is None else second, reduced, second is not None, early)
    if not early:
        combine(F, reduced[F])
        project(F, x, gate, params)
    elif mode == "combine":
        combine(Q, reduced[Q])
        link.hc_midpoint_var(h, reduced, True, False)
        combine(S, reduced[S], 512)
        project(F, x, gate, params)
    else:  # locked: two 512 projections using whole.pick.algo
        combine(Q, reduced[Q])
        project(Q, x, gate, params)
        link.hc_midpoint_var(h, reduced, True, False)
        if not brook:
            link.hc_prefix_var(h, local, full, 1)
        combine(S, reduced[S])
        project(S, x, gate, params)
    if brook:
        end(F)
        link.hc_midpoint_var(h, reduced, False, False)
        link.hc_prefix_var(h, local, full, 0)
    else:
        link.hc_prefix_var(h, local, full, 2 if mode == "locked" else 0)
        link.hc_midpoint_var(h, reduced, False, True)
    combine(T, reduced[T])
    project(T, x, gate, params)
    if brook:
        end(T)
    link.hc_finish_var(h, local, full)
    return (last, full, gate2) if brook else (hidden, full, gate)
