"""CPU-only unit tests for Tree7 Stochastic Top-K v1.3 (late_bind & tree_topk_tp4 policy)."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
PY_DIR = ROOT / "python" / "v1002x2"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import late_bind
import tree_topk_tp4


class FakeTensor:
    def __init__(self, value, log, name):
        self.value = value
        self.log = log
        self.name = name

    def fill_(self, v):
        self.value = v
        self.log.append(("fill", self.name, v))

    def copy_(self, src):
        self.value = src.value if isinstance(src, FakeTensor) else src
        self.log.append(("copy", self.name))

    def zero_(self):
        self.value = 0
        self.log.append(("zero", self.name))


class FakeDrafts:
    def __init__(self, rows, log):
        self.rows = rows
        self.log = log

    def __getitem__(self, key):
        slot, _ = key
        return FakeTensor(self.rows[slot], self.log, f"draft[{slot}]")


class FakeBranch:
    def __init__(self):
        self.log = []
        self.active = FakeTensor(False, self.log, "active")
        self.defer_flag = FakeTensor(0, self.log, "defer")
        self.plan = FakeTensor("init", self.log, "plan")
        self.path = FakeTensor("linear", self.log, "path")
        self.count = FakeTensor(0, self.log, "count")
        self.code = FakeTensor(5039, self.log, "code")
        self.private_ids = FakeTensor([10, 11, 12, 13, 14, 15, 16], self.log, "private_ids")
        self.table = [None, FakeTensor("identity", self.log, "identity")]
        self.linear = FakeTensor("linear_const", self.log, "linear_const")
        self.enabled = False
        self.stochastic = None
        self.dynamic_ok = True


def make_params(**overrides):
    base = dict(
        temperature=1.0,
        top_p=0.95,
        top_k=20,
        seed=None,
        prompt_logprobs=None,
        min_p=0.0,
        min_tokens=0,
        allowed_token_ids=None,
        structured_outputs=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class Tree7V13Test(unittest.TestCase):
    def test_policy_admission_and_deterministic_seed(self):
        p1 = tree_topk_tp4.policy(make_params(), True, "req-42")
        p2 = tree_topk_tp4.policy(make_params(), True, "req-42")
        self.assertIsNotNone(p1)
        self.assertEqual(p1, p2)
        self.assertEqual((p1.temperature, p1.top_p, p1.top_k), (1.0, 0.95, 20))

        # Explicit seed preserved
        p_seed = tree_topk_tp4.policy(make_params(seed=12345), True, "req-42")
        self.assertEqual(p_seed.seed, 12345)

        # Rejected cases
        for kwargs, clean in [
            ({}, False),
            ({"temperature": 0.0}, True),
            ({"top_k": 0}, True),
            ({"top_k": 33}, True),
            ({"min_p": 0.05}, True),
            ({"min_tokens": 4}, True),
            ({"prompt_logprobs": 1}, True),
            ({"allowed_token_ids": [1, 2]}, True),
            ({"structured_outputs": object()}, True),
        ]:
            self.assertIsNone(tree_topk_tp4.policy(make_params(**kwargs), clean, "req-x"))

    def test_wire_bytes(self):
        self.assertEqual(tree_topk_tp4.wire_bytes(20, raw=False), 64 * 20)
        self.assertEqual(tree_topk_tp4.wire_bytes(32, raw=False), 64 * 32)
        self.assertEqual(tree_topk_tp4.wire_bytes(10, raw=True), 64 * 20)
        self.assertEqual(tree_topk_tp4.wire_bytes(20, raw=True), 64 * 21)

    def test_late_bind_greedy_zero_overhead_and_stochastic_transitions(self):
        lb = late_bind.LateBind()
        s = FakeBranch()
        drafts = FakeDrafts([[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]], s.log)

        # Native greedy path incurs zero extra copies/fills once active
        lb.begin_native("g1", True)
        self.assertEqual(s.log, [])
        self.assertEqual(lb.direct_owner, "g1")

        # Admitting a second request interrupts native greedy, restores original chain once, resets linear
        lb.admit(s, {"g1": 0, "r1": 1}, drafts)
        self.assertIn(("copy", "draft[0]"), s.log)
        self.assertFalse(s.enabled)
        self.assertEqual(s.code.value, 5039)

        # Stage & bind stochastic request r1
        s.log.clear()
        opts = tree_topk_tp4.Policy(1.0, 0.95, 20, 777)
        lb.stage(s, "r1", "random", opts)
        lb.bind(s, {"r1": 8}, {"r1": [1] * 7}, True, {"r1": 1}, drafts)
        self.assertTrue(s.enabled)
        self.assertEqual(s.stochastic, opts)
        self.assertTrue(lb._defer_host)
        self.assertIsNone(lb.discarded)

        # Mixed batch discards staged ticket cleanly and returns to linear
        lb.stage(s, "r1", "random", opts)
        lb.bind(s, {"r1": 8, "g1": 64}, {"r1": [1] * 7}, False, {"r1": 1, "g1": 0}, drafts)
        self.assertEqual(lb.discarded, ("r1", "random"))
        self.assertFalse(s.enabled)
        self.assertIsNone(s.stochastic)

        # Removing last stochastic request clears defer and schedules survivor greedy resume
        lb.remove(s, "r1", {}, {"g1": 0}, [True, False])
        self.assertFalse(lb._defer_host)
        self.assertEqual(lb.pending, ("g1", "resume", None))

        # Survivor resume re-arms native greedy cleanly
        lb.bind(s, {"g1": 8}, {"g1": [1] * 7}, True, {"g1": 0}, drafts)
        self.assertTrue(s.enabled)
        self.assertEqual(lb.direct_owner, "g1")

    def test_v13_cuda_sources_present(self):
        for rel in ("csrc/tree7/branch_v13.cu", "csrc/tree7/tree_verify_topk_tp4.cu"):
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"Missing {rel}")
            text = p.read_text(encoding="utf-8")
            self.assertIn('extern "C"', text)


if __name__ == "__main__":
    unittest.main()
