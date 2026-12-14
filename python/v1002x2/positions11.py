"""Wave 11B + Wave 12A: Vectorized UVA RoPE position staging and single-pass C int32 token packing."""
from dataclasses import replace
import numpy as np

try:
    import ids12
except ImportError:
    ids12 = None


def install(cls):
    original = cls.add_requests

    def add_requests(self, scheduler_output):
        s = scheduler_output
        if (
            s.total_num_scheduled_tokens != 8192
            or len(s.num_scheduled_tokens) != 1
            or not s.scheduled_new_reqs
            or s.scheduled_encoder_inputs
            or s.scheduled_spec_decode_tokens
            or s.scheduled_new_reqs[0].mm_features
        ):
            return original(self, s)
        rope = self.model_state.rope_state
        init, commit = rope.init_prefill_positions, rope.apply_staged_writes
        region = None

        def stage(req_idx, model, prefill_token_ids, mm_features):
            nonlocal region
            region = (3 * req_idx, len(prefill_token_ids))
            rope.prefill_delta.np[req_idx] = 0

        def apply():
            row, n = region
            rope.prefill_positions.get_cpu_view().numpy()[row : row + 3, :n] = np.arange(n, dtype=np.int32)
            return commit()

        rope.init_prefill_positions, rope.apply_staged_writes = stage, apply
        try:
            return original(self, s)
        finally:
            rope.init_prefill_positions, rope.apply_staged_writes = init, commit

    cls.add_requests = add_requests


def install_tokens(cls):
    if ids12 is None:
        return
    original = cls.add_requests

    def add_requests(self, scheduler_output):
        s = scheduler_output
        if (
            s.total_num_scheduled_tokens != 8192
            or len(s.num_scheduled_tokens) != 1
            or len(s.scheduled_new_reqs) != 1
            or s.scheduled_encoder_inputs
            or s.scheduled_spec_decode_tokens
        ):
            return original(self, s)
        (req,) = s.scheduled_new_reqs
        state = self.model_state
        if (
            req.mm_features
            or req.prompt_embeds is not None
            or req.num_computed_tokens
            or state._ple_early_tokens is None
        ):
            return original(self, s)
        buf = self.req_states.all_token_ids
        old_stage, old_apply, old_add = buf.stage_write, buf.apply_write, state.add_request

        def stage(index, start, x):
            nonlocal row, packed
            row = index
            packed = np.frombuffer(ids12.pack(x), dtype=np.int32)

        def add(index, data):
            return old_add(index, replace(data, prefill_token_ids=packed))

        def apply():
            buf.get_cpu_view().numpy()[row, : packed.size] = packed

        row = packed = None
        buf.stage_write, buf.apply_write, state.add_request = stage, apply, add
        try:
            return original(self, s)
        finally:
            buf.stage_write, buf.apply_write, state.add_request = old_stage, old_apply, old_add

    cls.add_requests = add_requests
