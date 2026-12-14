"""Single-request greedy & stochastic Top-K Tree7 runtime. All capture-visible storage is process-local and persistent."""
import ctypes as C
import os
from pathlib import Path
import numpy as np
import torch

try:
    from ._loader import load_lib, resolve_artifact
except ImportError:
    from _loader import load_lib, resolve_artifact

lib = load_lib("branch.so")
P = C.c_void_p
I = C.c_int
lib.make_plan.argtypes = [I] + [P] * 8
lib.verify_ids.argtypes = [I] * 3 + [P] * 8
lib.collect_rows.argtypes = [I, I] + [P] * 5


def run(fn, *args):
    err = fn(1, *(t.data_ptr() for t in args), torch.cuda.current_stream().cuda_stream)
    assert err == 0, err


class Branch:
    def __init__(self, device):
        table_file = resolve_artifact("table.u8", required=True)
        self.table = torch.from_numpy(np.fromfile(table_file, np.uint8).reshape(5040, 8, 4, 4)).to(device)
        self.plan = self.table[-1].clone()
        self.records = self.plan.new_zeros((30, 64))
        self.layers = {}
        self.active = self.plan.new_zeros((), dtype=torch.bool)
        self.count = self.plan.new_zeros(1, dtype=torch.int32)
        self.limit = self.count.new_full((1,), 8)
        self.linear = torch.arange(8, device=device, dtype=torch.int32)
        # Compact diagnostic packet: topology/count/path/emitted/targets/draft/root-position.
        self.packet = self.count.new_zeros(34)
        self.code = self.packet[:1]
        self.path = self.packet[2:10]
        self.emitted = self.packet[10:18]
        self.stochastic = None
        self.dynamic = os.environ.get("TREE7_STOCHASTIC_TOPK") == "1"
        try:
            from . import late_bind
        except ImportError:
            import late_bind
        self.late = late_bind.LateBind()
        if self.dynamic:
            selector = load_lib("libbranch_v13.so")
            self._make_plan_v13 = selector.make_plan_v13
            self._make_plan_v13.argtypes = [I] + [P] * 10
            self._make_plan_v13.restype = I
        adaptive_on = os.environ.get("V1002X2_TREE7_ADAPTIVE", "1") != "0"
        cut_env = os.environ.get("V1002X2_TREE7_CUT", "").strip()
        rec_name = os.environ.get("V1002X2_TREE7_RECORD", "").strip()
        self.dynamic_ok = bool(self.dynamic and adaptive_on and not cut_env and not rec_name)
        # 14 retired diagnostic int32 words = seven aligned int64 candidates.
        self.defer_flag = self.packet[33:34]
        self.private_ids = self.packet[18:32].view(torch.int64)
        self.output = self.count.new_empty((1, 8), dtype=torch.int64)
        self.path.copy_(self.linear)
        self.rounds = 0
        self.enabled = False
        self.trace = None
        self.trace_dir = Path(os.environ.get("V1002X2_TRACE_DIR", "."))
        self.started = set()
        self.route("init")

    def route(self, name):
        phase = int(torch.cuda.is_current_stream_capturing())
        if (name, phase) not in self.started:
            self.started.add((name, phase))
            print(f"[canopy] rank={torch.cuda.current_device()} capture={phase} route={name}", flush=True)

    def layer(self, buf):
        i = self.layers.setdefault(buf.data_ptr(), len(self.layers))
        if i == 29:
            self.route("twine30")
        return i

    def begin(self, batch, greedy):
        # Evaluated at prefill boundaries only; defaults to adaptive Tree7 enabled.
        if self.trace is not None:
            self.trace[: self.rounds].cpu().numpy().tofile(self.trace_dir / (self.trace_name + ".i32"))
            self.trace = None
        adaptive_on = os.environ.get("V1002X2_TREE7_ADAPTIVE", "1") != "0"
        self.enabled = bool(greedy and batch.num_reqs == 1 and adaptive_on)
        cut_env = os.environ.get("V1002X2_TREE7_CUT", "").strip()
        self.split = int(cut_env) if cut_env else 0
        self.limit.fill_(self.split or 8)
        if self.dynamic and self.late._defer_host:
            self.enabled = False  # stage owns selector activation in deferred mode
        else:
            self.active.fill_(self.enabled)
            if self.dynamic:
                self.late.begin_native(batch.req_ids[0], self.enabled)
        self.count.zero_()
        self.rounds = 0
        if self.enabled:
            self.route("adaptive")
        rec_name = os.environ.get("V1002X2_TREE7_RECORD", "").strip()
        if torch.cuda.current_device() == 0 and rec_name:
            self.trace = self.packet.new_empty((8192, len(self.packet)))
            self.trace_name = rec_name

    def propose(self, ids, scores, chain):
        self.route("selector")
        assert ids.shape == (1, 7, 16) and ids.dtype == torch.int64 and scores.dtype == torch.float32
        assert scores.shape == (1, 7, 16, 16)
        assert chain.dtype == torch.int64 and chain.is_contiguous()
        if self.dynamic:
            run(
                self._make_plan_v13,
                ids.contiguous(),
                scores.contiguous(),
                self.table,
                chain,
                self.plan,
                self.code,
                self.active,
                self.private_ids,
                self.defer_flag,
            )
            return
        run(lib.make_plan, ids.contiguous(), scores.contiguous(), self.table, chain, self.plan, self.code, self.active)

    def verify(self, target, inputs):
        self.route("verify")
        assert inputs.is_contiguous() and target.is_contiguous()
        args = (inputs, self.plan, target, self.limit, self.packet, self.output, self.count)
        err = lib.verify_ids(
            1,
            inputs.element_size(),
            target.element_size(),
            *(t.data_ptr() for t in args),
            torch.cuda.current_stream().cuda_stream,
        )
        assert err == 0, err
        return self.output, self.count

    def capture_publish(self, stream):
        if __package__:
            from .twine_op import commit
            from . import branch_ple, tree_qsa
        else:
            from twine_op import commit
            import branch_ple
            import tree_qsa

        assert len(self.layers) == 30 and len(branch_ple._banks) == 1 and len(tree_qsa._banks) == 10
        self.publish = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.publish, stream=stream):
            commit(self.records, self.path, self.count)
            branch_ple.commit()
            tree_qsa.commit()
        self.route("publish-graph")

    def commit(self, n, positions):
        if not self.rounds:
            self.route("publish30+1+10")
            if self.split:
                self.limit.fill_(8)
        if not self.enabled:
            self.count.copy_(n)
            self.path.copy_(self.linear)
        self.publish.replay()
        if self.trace is not None:
            self.packet[1:2].copy_(n)
            row = self.trace[self.rounds]
            row.copy_(self.packet)
            row[-1:].copy_(positions[:1])
        self.rounds += 1

    def context(self, x):
        self.route("context")
        assert x.shape == (8, 2048) and x.is_contiguous() and x.dtype == torch.float16
        err = lib.collect_rows(
            1, 256, x.data_ptr(), x.data_ptr(), self.path.data_ptr(), self.count.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
        )
        assert err == 0, err


_state = None


def init(device):
    global _state
    _state = Branch(device)


def state():
    return _state
