"""Wave 7B + Wave 12A: 9-row causal halo exchange for Layer-1 PLE conv1d with 128 MiB bucket alignment."""
LAYER = "language_model.model.layers.1.ple"


def eligible(meta, m):
    return (
        meta.num_reqs == meta.num_prefills == 1
        and meta.num_spec_decodes == 0
        and meta.num_decodes == 0
        and meta.num_prefill_tokens == m
        and meta.num_actual_tokens == m
        and meta.spec_sequence_masks is None
    )


def halo(local, rank, gather_into):
    # Disjoint 36-row scratch inside the original output; no retained storage.
    n = len(local)
    import w7ops

    # Wave 12A: Match W2's 128 MiB allocator size class on 6144 continuation chunks
    # to eliminate cross-bucket fragmentation and driver memory reclaims.
    out = local.new_empty((8192 if w7ops.bucket12 else 4 * n, 8192))[: 4 * n]
    scratch = 2 * n if rank == 0 else 0
    tails = out[scratch : scratch + 36]
    gather_into(local[-9:], tails)
    start = rank * n
    out[start : start + n].copy_(local)
    if rank:
        out[start - 9 : start].copy_(tails[(rank - 1) * 9 : rank * 9])
    if rank != 3:
        out[-9:].copy_(tails[-9:])
    return out
