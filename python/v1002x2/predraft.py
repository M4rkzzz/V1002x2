"""Wave 5 (4H): Fused pre-draft context, state update, embedding, and entry glue."""
import ctypes as C

try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib

P, I, F = C.c_void_p, C.c_int, C.c_float
lib = load_lib("libpredraft_fuse.so")
lib.context.argtypes = [P] * 6 + [F, P]
lib.update.argtypes = [P, P, I, P]
lib.embed.argtypes = [P, I, I, I, P]
lib.entry.argtypes = [P] * 4 + [F, F, P]


def ptrs(xs):
    return (P * len(xs))(*(x.data_ptr() for x in xs))


def context(raw, path, count, w, hidden, norm, eps, stream):
    return lib.context(*ptrs((raw, path, count, w, hidden, norm)), eps, stream)


def update(inputs, state, outputs, bs, limit, mask, commit, stream):
    b = (I * 7)(bs, inputs[4].stride(0), limit, outputs[3].numel(), outputs[4].numel(), mask, state[2].stride(0))
    return lib.update(ptrs([*inputs, *state, *outputs]), b, commit, stream)


def embed(bt, sl, qsl, ids, w, draft, smallq, local, first, stream):
    return lib.embed(ptrs([bt, sl, qsl, ids, w, *draft, *smallq, local]), bt.shape[1], smallq[0].stride(0), first, stream)


def entry(reduced, w, res, norm, scale, eps, stream):
    return lib.entry(*ptrs((reduced, w, res, norm)), scale, eps, stream)
