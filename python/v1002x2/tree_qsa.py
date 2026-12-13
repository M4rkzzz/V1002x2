"""Opaque M8 QSA op. One persistent bank per target layer, one stream per rank."""
import ctypes as ct
from pathlib import Path

import torch

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib
_lib = load_lib('libtree_qsa.so')
_lib.run.argtypes = [ct.c_void_p] * 3
_banks = {}


def _run(tensors, dims):
    rc = _lib.run((ct.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors)),
                  (ct.c_int64 * len(dims))(*dims), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f'Tree7 QSA: CUDA status {rc}')


class Bank:
    def __init__(self, kv, raw, compressed, committed=False):
        self.committed = committed
        self.data = raw.new_empty((_lib.bank_bytes(),), dtype=torch.uint8)
        self.tensors = (self.data, *kv, raw, compressed)
        self.dims = (*raw.stride()[:2], *compressed.stride()[:2], compressed.shape[1])

    def publish(self, s):
        _run((*self.tensors, s.path, s.count), (*self.dims, 0))

    def step(self, s, table, raw, comp, pos, qkv, side, weights, selected, output, short):
        q = qkv.new_empty(8, 4, 256)
        gate = torch.empty_like(q)
        iq = qkv.new_empty(0 if short else 8, 4, 128)
        partial = qkv.new_empty(32, 33, 256, dtype=torch.float32)
        stats = qkv.new_empty(32, 33, 2, dtype=torch.float32)
        qw, kw, cs, iqw, ikw, ics = weights
        tensors = (*self.tensors, s.path, s.count, table, raw.block_table, comp.block_table,
                   comp.token_to_req, comp.seq_lens, raw.logical_positions, pos, s.plan,
                   qkv, qw, kw, cs, q, gate, selected, side, iqw, ikw, ics, iq, output, partial, stats)
        dims = (*self.dims, (1 if short else 2)+2*self.committed, pos.stride(0), table.shape[1], comp.block_table.shape[1],
                self.tensors[1].shape[0], self.tensors[-1].shape[0], qkv.stride(0),
                selected.stride(0), side.stride(0), ics.shape[0])
        extra = ()
        if not short:
            columns = self.dims[-1] * comp.block_table.shape[1]
            blocks = selected.new_empty(8, 512)
            visible = selected.new_empty(8)
            scores = qkv.new_empty(8, columns, dtype=torch.float32)
            ws = (selected.new_zeros(8, 512), selected.new_empty(8, 512),
                  selected.new_empty(8, 8192), selected.new_empty(8, 8192), selected.new_zeros(8, 8))
            tensors += (blocks, visible, scores, *ws)
            extra = (iq, blocks, visible, scores)
        _run(tensors, dims)
        return (q, gate, partial, stats, *extra)


def forward(layer, qkv, side, positions, meta, output, bucket):
    if __package__:
        from .branch_runtime import state
    else:
        from branch_runtime import state

    idx = layer.indexer
    raw, comp = idx._metadata()
    if layer.layer_name not in _banks:
        bank = Bank(layer.impl._get_pth_views(layer.kv_cache),
                    idx.raw_key_cache.kv_cache, idx.compressed_key_cache.kv_cache, committed=True)
        _register(layer.layer_name, bank)
    weights = (layer.q_norm.weight, layer.k_norm.weight, layer.rotary_emb.cos_sin_cache,
               idx.q_layernorm.weight, idx.k_layernorm.weight, idx.rotary_emb.cos_sin_cache)
    _banks[layer.layer_name].step(state(), meta.block_table, raw, comp, positions, qkv, side,
                                  weights, layer.topk_indices_buffer[:8], output, bucket == 2048)


class _Binding(ct.Structure):
    _fields_ = [('addresses', ct.c_void_p * 7), ('dims', ct.c_int * 5)]


_bindings = (_Binding * 10)()
_lib.commit10.argtypes = [ct.c_void_p] * 4


def _register(name, bank):
    # Same lifetime as the forward graphs. _banks owns all seven tensors.
    _bindings[len(_banks)] = _Binding(tuple(t.data_ptr() for t in bank.tensors), bank.dims)
    _banks[name] = bank


def publish10(s):
    rc = _lib.commit10(_bindings, s.path.data_ptr(), s.count.data_ptr(),
                       torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f'Tree7 QSA commit10: CUDA status {rc}')


def commit():
    if __package__:
        from .branch_runtime import state
    else:
        from branch_runtime import state
    publish10(state())
