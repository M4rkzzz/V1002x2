"""Wave 10T: TP4 small-tail (256..768 tokens) continuation fast path skipping generic dispatch."""
from functools import wraps

active = False
layers = {}


def eligible(s):
    return (
        256 <= s.total_num_scheduled_tokens <= 768
        and len(s.num_scheduled_tokens) == 1
        and not s.scheduled_new_reqs
        and not s.scheduled_spec_decode_tokens
        and not s.scheduled_encoder_inputs
    )


def prepare(model):
    global torch, ar, ops, handle
    import torch
    import sm70_2x2_ar as ar
    from vllm.distributed import get_tp_group

    ops = torch.ops.vllm_sm70_fn_prefill
    handle = get_tp_group().device_communicator._sm70_2x2_handle
    for i, layer in enumerate(model.layers):
        layers[f"language_model.model.layers.{i}.mlp.experts"] = layer.mlp


def bridge(res, first, second, inj, norm, down, up, eps, packed):
    if packed:
        first, second = first.chunk(2, 0)
    n = res.shape[0]
    pad = 4 * n - first.shape[0]
    if pad:
        first = torch.nn.functional.pad(first, (0, 0, 0, pad))
        if second is not None:
            second = torch.nn.functional.pad(second, (0, 0, 0, pad))
    y = first.new_empty((n, 2048))
    if second is None:
        ar.reduce_scatter_dim0_out(handle, first, y, False)
    else:
        ar.reduce_scatter_sum2_dim0_out(handle, first, second, y, False)
    hidden, xn = torch.empty_like(res), torch.empty_like(res)
    ops.hc_combine_norm_h2048(hidden, xn, res, y, inj, norm, eps)
    raw = torch.nn.functional.linear(xn, down)
    low, gate = xn.new_empty((n, 256)), xn.new_empty((n, 4))
    ops.hc_split_silu_h256(low, gate, raw)
    local, full = xn.new_empty((n, 2048)), xn.new_empty((4 * n, 2048))
    ops.hc_up_gate_mix_h2048(local, xn, low, up)
    ar.all_gather_dim0_out(handle, local, full, False)
    return hidden, full, gate


def experts(x, mlp):
    e, sh = mlp.experts, mlp.shared_expert
    logits = mlp.gate(x)[0]
    weights, ids = e.runner.router.select_experts(
        hidden_states=x, router_logits=logits, input_ids=None
    )
    shared = torch.ops.vllm.qwen38_fn_shared_expert_prefill(
        x, sh.gate_up_proj.weight, sh.down_proj.weight, sh.expert_gate.weight, False, False
    )
    routed = torch.empty_like(x)
    e.quant_method.moe_kernel.fused_experts._apply_prefill(
        routed, x, e.w13_weight, e.w2_weight, weights, ids, 128
    )
    return shared, routed


def bind(mod):
    register = mod.library.Library.impl

    def install(lib, op_name, fn, dispatch_key="", **kw):
        if lib.ns == "vllm" and op_name == "moe_forward_shared" and dispatch_key == "CUDA":
            original = fn

            @wraps(original)
            def fn(x, router, sh, ids, name, dim):
                if not active:
                    return original(x, router, sh, ids, name, dim)
                from vllm.model_executor.layers.fused_moe.runner.moe_runner import _resolve_layer_name

                return experts(x, layers[_resolve_layer_name(name)])

        return register(lib, op_name, fn, dispatch_key, **kw)

    mod.library.Library.impl = install
