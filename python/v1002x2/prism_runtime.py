"""FULL decode QSA transaction, SM70 Qwen4 H2048 TP4 INT8 PTH."""
import ctypes as ct
import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

_lib = load_lib("prism.so")
_launch = _lib.launch
_launch.argtypes = [ct.c_void_p] * 3
_attend = _lib.attend
_attend.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
_logged = set()


def launch(qkv, qw, kw, cs, q, gate, slot, kv, side, iqw, ikw, ics, iq, pos, state, raw, compressed, comp, selected, short):
    kc, vc, ks, vs = kv
    tensors = (
        qkv, qw, kw, cs, q, gate, slot, kc, vc, ks, vs, side, iqw, ikw, ics, iq, pos, state,
        raw.slot_mapping, raw.block_table, raw.query_start_loc, raw.logical_positions,
        compressed, comp.slot_mapping, comp.k_work_metadata, comp.logical_positions,
        comp.token_to_req, comp.seq_lens, selected,
    )
    dims = (
        qkv.stride(0), kc.shape[0], kc.shape[1], kc.stride(0), ks.stride(0), selected.stride(0),
        q.shape[0], side.stride(0), ics.shape[0], pos.stride(0), state.stride(0), state.stride(1),
        state.shape[0], state.shape[1], raw.block_table.stride(0), compressed.stride(0),
        compressed.stride(1), compressed.shape[0], compressed.shape[1], comp.k_work_metadata.shape[0], short,
    )
    status = _launch(
        (ct.c_void_p * 29)(*(t.data_ptr() for t in tensors)),
        (ct.c_int64 * 21)(*dims),
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"prism prepare: CUDA status {status}")


def transaction(layer, qkv, side, pos, meta, bucket):
    idx = layer.indexer
    raw, comp = idx._metadata()
    m = meta.num_actual_tokens
    kv = layer.impl._get_pth_views(layer.kv_cache)
    state = idx.raw_key_cache.kv_cache
    compressed = idx.compressed_key_cache.kv_cache
    q = qkv.new_empty(m, 4, 256)
    gate = torch.empty_like(q)
    iq = qkv.new_empty(m, 4, 128)
    selected = layer.topk_indices_buffer[:m]
    short = bucket == 2048 and m == 8 and comp.seq_lens.shape[0] == 1
    if short not in _logged:
        contract = (qkv.shape, side.shape, pos.shape, meta.slot_mapping.dtype, kv[0].stride(), state.shape, compressed.shape)
        print(f"[prism] rank={torch.cuda.current_device()} short={short} bucket={bucket} contract={contract}", flush=True)
        assert idx.use_fused_pre_indexer and idx.shared_key_scoring and not idx.skip_topk
        assert qkv.shape[1] == 2560 and side.shape[1] == 640 and state.shape[3] == 140
        assert pos.shape[0] == 3 and pos.stride(1) == 1 and selected.shape[1] == 2051
        assert idx.compress_ratio == 4 and idx.token_topk == 2048
        assert layer.q_norm.variance_epsilon == idx.q_layernorm.variance_epsilon == 1.0e-6
        assert all(
            x.dtype == torch.int64
            for x in (pos, meta.slot_mapping, raw.slot_mapping, raw.logical_positions, comp.slot_mapping, comp.logical_positions)
        )
        assert all(
            x.dtype == torch.int32
            for x in (raw.block_table, raw.query_start_loc, comp.k_work_metadata, comp.token_to_req, comp.seq_lens, selected)
        )
        assert all(
            x.dtype == torch.float16
            for x in (
                qkv, side, layer.q_norm.weight, layer.k_norm.weight,
                idx.q_layernorm.weight, idx.k_layernorm.weight,
                layer.rotary_emb.cos_sin_cache, idx.rotary_emb.cos_sin_cache,
            )
        )
        _logged.add(short)
    launch(
        qkv, layer.q_norm.weight, layer.k_norm.weight, layer.rotary_emb.cos_sin_cache,
        q, gate, meta.slot_mapping, kv, side, idx.q_layernorm.weight, idx.k_layernorm.weight,
        idx.rotary_emb.cos_sin_cache, iq, pos, state, raw, compressed, comp, selected, short,
    )
    if not short:
        idx.select_from_prepared_q(iq, selected, allow_direct_union=False)
    return q, gate, selected


def tiles(q, kv, indices, table, requests, positions, lengths, out, gate, partial, state, paired):
    p = (q, *kv, indices, table, requests, positions, lengths, out, gate, partial, state)
    rc = _attend(
        (ct.c_void_p * 14)(*(t.data_ptr() for t in p)),
        kv[0].shape[0], table.shape[1], indices.stride(0), paired,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"prism tiles: CUDA status {rc}")


def attend(layer, q, gate, indices, out, meta, side, bucket):
    kv = layer.impl._get_pth_views(layer.kv_cache)
    assert kv[0].shape[1] == 64 and kv[0].stride() == kv[1].stride() == (33280, 256, 256, 1)
    assert kv[2].stride() == kv[3].stride() == (8320, 1, 1) and out.is_contiguous()
    partial = q.new_empty(32, 33, 256, dtype=torch.float32)
    state = q.new_empty(32, 33, 2, dtype=torch.float32)
    tiles(
        q, kv, indices, meta.block_table, side.token_to_req, side.logical_positions, side.seq_lens,
        out, gate, partial, state, bucket == 2048,
    )
