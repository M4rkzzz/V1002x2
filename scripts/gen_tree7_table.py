"""Generate and verify the Tree7 topology lookup table offline."""
import argparse
import hashlib
from typing import NamedTuple
from itertools import product
from math import factorial
from pathlib import Path
import numpy as np

class Tree(NamedTuple):
    tokens: tuple
    parent: tuple
    depth: tuple
    mask: tuple
    children: tuple


def layout(tokens, parent):
    depth, mask = [0], [1]
    children = [{} for _ in parent]
    for j, p in enumerate(parent[1:], 1):
        children[p][tokens[j]] = j
        depth.append(depth[p] + 1)
        mask.append(mask[p] | (1 << j))
    return Tree(tuple(tokens), tuple(parent), tuple(depth), tuple(mask), tuple(children))


class Step(NamedTuple):
    row: int
    restore: int  # -1: continue from current state
    save: int     # -1: no checkpoint after evaluating this row


def schedule(tree):
    """Visit subtrees with the heaviest last. Do NOT renumber physical rows.

    Earlier children hold their parent's slot. The last child restores it
    and can immediately overwrite it. Unary chains need no slot at all.
    """
    order = [None] * 8
    need = [0] * 8
    for r in reversed(range(8)):
        kids = sorted(tree.children[r].values(), key=need.__getitem__)
        order[r] = kids
        if kids:
            need[r] = need[kids[-1]]
        if len(kids) > 1:
            need[r] = max(need[r], 1 + need[kids[-2]])

    def visit(r, free, restore):
        kids = order[r]
        yield Step(r, restore, free if len(kids) > 1 else -1)
        for i, child in enumerate(kids):
            yield from visit(child, free + (i < len(kids) - 1), free if i else -1)

    return tuple(visit(0, 0, -1))


def symbolic_states(steps):
    """Append row identities in place of GDN arithmetic. Branch slots are per layer."""
    state = ()
    rows = [None] * 8
    slots = [None, None]
    for row, load, save in steps:
        if load != -1:
            state = slots[load]
        state += (row,)
        rows[row] = state
        if save != -1:
            slots[save] = state
    return rows


class InputRefs(NamedTuple):
    position: int
    ngram: tuple
    ple: tuple
    gdn_conv: tuple
    group: tuple


def addresses(root_pos, path):
    """Row dependencies. Negative IDs reference pre-root history, not padding."""
    pos = root_pos + len(path) - 1
    chain = tuple(range(-9, 0)) + path
    return InputRefs(pos, chain[-3:], chain[-10::3], chain[-4:],
                     chain[-4:] if pos % 4 == 3 else ())


# Word x is indexed by physical row, y/z are signed input references into the
# physical rows or pre-root history. Word w is indexed by GDN execution step.
# There are exactly 1*2*...*7 legal parent vectors in insertion order.
COUNT = factorial(7)


def index(parent):
    return sum(p * factorial(i) for i, p in enumerate(parent[1:]))


def table():
    plans = np.empty((COUNT, 8, 4, 4), dtype=np.uint8)
    for edges in product(*(range(i) for i in range(1, 8))):
        tree = layout(range(8), (-1, *edges))
        plan = schedule(tree)
        record = plans[index(tree.parent)]
        for row, path in enumerate(symbolic_states(plan)):
            refs = addresses(0, path)
            record[row, 0] = (tree.parent[row] & 255, tree.depth[row], tree.mask[row], len(tree.children[row]))
            record[row, 1] = [r & 255 for r in refs.gdn_conv]
            record[row, 2] = [r & 255 for r in refs.ple]
        for i, step in enumerate(plan):
            record[i, 3] = step.row, step.restore & 255, step.save & 255, tree.mask[step.row]
    return plans


EXPECTED = "fe0a2efc1dd71ea5122097ac3e03c87ec211bad0566f4420619abd9fdee968da"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('build/table.u8'))
    dest = parser.parse_args().output
    data = table().tobytes()
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != 645120 or digest != EXPECTED:
        raise ValueError(f'unexpected Tree7 table: {len(data)} bytes, {digest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(digest, dest)


if __name__ == '__main__':
    main()
