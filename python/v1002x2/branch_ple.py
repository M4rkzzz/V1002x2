"""Tree7 PLE for the single M8 target; import as branch_ple in the overlay.

There are two distinct moments:
 * target: read the native accepted offset, stage the 8 physical inputs,
   leave the live cache untouched;
 * commit: after verify/truncation, before mamba_align postprocess, publish
   the winning path. This is the previous round's path at the next target.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _pairs(Plan, Tokens, Context, Pairs, Starts):
    # Word y = (great-grandparent, grandparent, parent, self).
    i = tl.arange(0, 16)
    ref = tl.load(Plan + (i // 2) * 16 + 5 + i % 2).to(tl.int32)
    token = tl.load(Tokens + ref, ref >= 0, other=0)
    past = tl.load(Context + 2 + ref, ref < 0, other=0)
    tl.store(Pairs + i, tl.where(ref < 0, past, token))
    tl.store(Starts + i, i, i < 9)


def ngram_ids(embedding, tokens, context):
    from vllm.model_executor.kernels.ple.ngram import sm70_ple_ngram_ids
    if __package__:
        from .branch_runtime import state
    else:
        from branch_runtime import state

    s = state()
    s.route("ple:ngram")
    pairs = context.new_empty((8, 2))
    starts = context.new_empty((9,), dtype=torch.int32)
    _pairs[(1,)](s.plan.view(torch.int8), tokens, context, pairs, starts, num_warps=1)
    return sm70_ple_ngram_ids(
        tokens,
        starts,
        pairs,
        embedding.layer_multipliers,
        embedding.ngram_heads_vocab_sizes,
        embedding.ngram_heads_offsets,
        embedding.eos_token_id,
    )


@triton.jit
def _stage(
    Plan, X, Cache, Id, Accepted, Private, Pending, Owner,
    S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
    H: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    h = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Id).to(tl.int64)
    bias = tl.load(Accepted) - 1
    base = Cache + slot * S0 + h * S1 + bias * S2
    for tap in tl.static_range(3):
        ref = tl.load(Plan + row * 16 + 8 + tap).to(tl.int32)
        past = tl.load(base + (9 + ref) * S2, (ref < 0) & (slot != 0), other=0)
        here = tl.load(X + ref * H + h, ref >= 0, other=0)
        tl.store(
            Private + ((row + 1) * 16 + 3 * tap) * H + h,
            tl.where(ref < 0, past, here),
        )

    retained = tl.load(base + (row + 1) * S2, slot != 0, other=0)
    tl.store(Pending + row * H + h, retained)
    tl.store(Pending + (8 + row) * H + h, tl.load(X + row * H + h))
    if (row == 0) & (tl.program_id(0) == 0):
        tl.store(Owner, slot)


@triton.jit
def _publish(
    Cache, Pending, Owner, Path, Count,
    S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
    H: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(1)
    slot = tl.load(Owner).to(tl.int64)
    n = tl.load(Count)
    if (slot != 0) & (n > 0) & (row < 8 + n):
        h = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        winner = tl.load(Path + (row - 8), row >= 8, other=0)
        src = tl.where(row < 8, row, 8 + winner)
        value = tl.load(Pending + src * H + h)
        tl.store(Cache + slot * S0 + h * S1 + row * S2, value)


class _Bank:
    """One persistent bank per PLE layer, shared by graph replay and commit."""

    def __init__(self, cache):
        self.cache = cache
        h = cache.shape[1]
        self.pending = cache.new_empty((16, h), dtype=torch.float16)
        self.owner = cache.new_zeros(1, dtype=torch.int32)
        self.private = cache.new_zeros((9, 16, h)).transpose(1, 2)
        self.starts = torch.arange(9, device=cache.device, dtype=torch.int32)
        self.ones = self.starts.new_ones(8)

    def publish(self, path, count):
        h = self.cache.shape[1]
        _publish[(h // 128, 16)](
            self.cache, self.pending, self.owner, path, count,
            *self.cache.stride(), h, 128,
        )


_banks = {}


def conv_add(layer_name, residual, cache, inputs, weights, ids, accepted):
    if __package__:
        from .branch_runtime import state
    else:
        from branch_runtime import state

    s = state()
    if layer_name not in _banks:
        _banks[layer_name] = _Bank(cache)
    bank = _banks[layer_name]
    h = inputs.shape[1]
    _stage[(h // 128, 8)](
        s.plan.view(torch.int8), inputs, cache, ids, accepted,
        bank.private, bank.pending, bank.owner, *cache.stride(), h, 128,
    )
    torch.ops._C.qwen38_ple_spec_add_sm70_out(
        residual, bank.private, inputs, weights, bank.starts[1:], bank.starts, bank.ones,
    )


def commit():
    """On the verify stream, after the final path/count and before align."""
    if __package__:
        from .branch_runtime import state
    else:
        from branch_runtime import state

    s = state()
    for bank in _banks.values():
        bank.publish(s.path, s.count)
