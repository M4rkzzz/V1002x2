"""Waves 7–12A: Single aligned TP4 text prefill owner graph, halo exchange, and 128 MiB bucketing."""
if __package__:
    from .halo import halo, eligible, LAYER
    from . import qsa_u16, qsa17
else:
    from halo import halo, eligible, LAYER
    import qsa_u16
    import qsa17

active = False
text = False
bucket12 = False


def enter(s):
    global active, bucket12
    m = s.total_num_scheduled_tokens
    active = (
        m
        if (
            m in (2048, 4096, 6144, 8192)
            and len(s.num_scheduled_tokens) == 1
            and not s.scheduled_spec_decode_tokens
            and (m == 8192 or not s.scheduled_encoder_inputs)
        )
        else 0
    )
    bucket12 = active == 6144 and not s.scheduled_new_reqs


def leave():
    global bucket12, active
    bucket12 = False
    active = False


def patch_model(mod):
    cls = mod.Qwen4ExpForConditionalGeneration
    prev = cls.embed_input_ids

    def embed(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        global text
        text = (
            active
            and not multimodal_embeddings
            and input_ids.shape == (active,)
            and self.language_model._hc_prefill_sequence_qualified
            and not mod.cublas_fp16_accumulation()
        )
        result = prev(self, input_ids, multimodal_embeddings, is_multimodal=is_multimodal)
        text = False
        return result

    cls.embed_input_ids = embed


def owner(ar, h, r, x, out):
    # Replace full-block AllReduce immediately followed by owner slice with ReduceScatter.
    m = active
    n = m // 4
    if m == 6144:
        return None
    if not ((text and x.shape == (m, 2048)) or x.shape == (m, 16, 128)):
        return None
    rows = out.reshape(m, 2048).narrow(0, r * n, n)
    ar.reduce_scatter_dim0_out(h, x.view(m, 2048), rows, False)
    return out


def bind(torch):
    register = torch.library.Library.impl

    def install(lib, op_name, fn, dispatch_key="", **kw):
        if lib.ns == "vllm" and op_name == "qwen38_hc_sequence_allgather_rows" and dispatch_key == "CUDA":
            original = fn

            def fn(local, tokens):
                if not active or tokens != active or local.shape != (tokens // 4, 8192):
                    return original(local, tokens)
                from vllm.forward_context import get_forward_context

                ctx = get_forward_context()
                if ctx.attn_metadata is None or not eligible(ctx.attn_metadata[LAYER], tokens):
                    return original(local, tokens)
                from vllm.distributed import get_tp_group
                import sm70_2x2_ar as ar

                group = get_tp_group()
                r = group.rank_in_group
                h = group.device_communicator._sm70_2x2_handle
                return halo(local, r, lambda x, y: ar.all_gather_dim0_out(h, x, y, False))

        return register(lib, op_name, fn, dispatch_key, **kw)

    torch.library.Library.impl = install


def blocks(x, out, group, seq, ratio, folded, native):
    if active not in (4096, 6144, 8192) or len(out) != active:
        return None
    codec = qsa_u16 if qsa_u16.bounded(seq, ratio) else qsa17
    return codec.try_gather(x, out, group, seq, ratio, folded, native)
