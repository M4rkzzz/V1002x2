"""SM70 INT8 QSA prefill attention dispatcher (mode 4 strided index support via dsh_qsa_next)."""
from functools import cache
import os


def bind(mod):
    import torch
    from vllm.logger import init_logger

    mode = os.environ.get("DSH_QSA_PREFILL_MODE", "4")
    if mode not in ("3", "4"):
        return False
    try:
        import dsh_qsa_next  # noqa: F401
    except ImportError:
        return False
    candidate = torch.ops.dsh_qsa_next.run_int8_prefill
    original = mod._get_sm70_qsa_gpu_kv_int8_op
    logger = init_logger(mod.__name__)

    @cache
    def record_layout(arm, rows, width, page, keys, values, key_scales, value_scales):
        logger.info(
            "QSA prefill mode=%s rows=%d width=%d page=%d data_strides=%s/%s scale_strides=%s/%s",
            arm, rows, width, page, keys, values, key_scales, value_scales,
        )

    def dispatch(q, k, v, ks, vs, indices, table, req, pos, lens, out, gate, lse, partial, state):
        if q.shape[0] <= 32 or q.shape[1] != 8:
            return original()(
                q, k, v, ks, vs, indices, table, req, pos, lens, out, gate, lse, partial, state
            )
        record_layout(
            mode, q.shape[0], indices.shape[1], k.shape[1], k.stride(), v.stride(), ks.stride(), vs.stride()
        )
        return candidate(q, k, v, ks, vs, indices, table, req, pos, lens, out, gate, lse, int(mode))

    def get_op():
        return dispatch if original() is not None else None

    mod._get_sm70_qsa_gpu_kv_int8_op = get_op
    return True
