"""Runtime hooks for the generated sparse 1Cat-vLLM overlay (Linux, TP4)."""
from importlib.machinery import PathFinder
from pathlib import Path
import atexit
import collections
import importlib.abc
import importlib.util
import json
import os
import sys
import time
import uuid

_HERE = Path(__file__).resolve().parent
_OVERLAY = Path(os.environ.get('V1002X2_OVERLAY_DIR', _HERE)).resolve()
_ROOT = _HERE.parents[1] if _HERE.name == 'v1002x2' else _HERE.parent
_PYTHON = Path(os.environ.get('V1002X2_PYTHON_DIR', _ROOT / 'python/v1002x2')).resolve()
_BUILD = Path(os.environ.get('V1002X2_BUILD_DIR', _ROOT / 'build')).resolve()
for directory in (_PYTHON, _BUILD):
    if str(directory) not in sys.path:
        sys.path.insert(1, str(directory))
os.environ.setdefault('V1002X2_BUILD_DIR', str(_BUILD))
os.environ.setdefault('RADIANT_COLLECTIVES', '2')
os.environ.setdefault('TAGWIRE_PATH', '5')
os.environ.setdefault('AR2X2_HC_FUSE', '0')
os.environ.setdefault('AR2X2_QSA_FUSE_QG', '0')
os.environ.setdefault('W9A', 'split')
os.environ.setdefault('W9A_MIRROR', 'split')
os.environ.setdefault('W9B', 'off')
os.environ.setdefault('W9B_BROOK', 'off')
os.environ.setdefault('W10_STRIDE', '1')
os.environ.setdefault('W10D', 'on')
os.environ.setdefault('W12_GATES', '1,0,1,0')
os.environ.setdefault('W12_BANDS', '32,32,48,48')
os.environ.setdefault('DSH_QSA_ADDRESS', '1')
os.environ.setdefault('DSH_QSA_PREFILL_MODE', '4')
_NUMA_BOUND = False


def _parse_cpus(text):
    cpus = set()
    for item in text.strip().split(','):
        lo, _, hi = item.partition('-')
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def _bind_numa_for_device(dev):
    global _NUMA_BOUND
    if _NUMA_BOUND or os.environ.get('V1002X2_NUMA_PIN') == '0':
        return
    idx = dev if isinstance(dev, int) else getattr(dev, 'index', None)
    if idx not in (0, 1, 2, 3):
        return
    node = idx // 2
    try:
        cpulist = Path(f'/sys/devices/system/node/node{node}/cpulist').read_text()
        cpus = _parse_cpus(cpulist) & os.sched_getaffinity(0)
        if not cpus:
            return
        os.sched_setaffinity(0, cpus)
    except OSError:
        return
    _NUMA_BOUND = True


# Hook torch.cuda.set_device & torch.accelerator.set_device_index lazily when torch is imported
_FRAC_STR = os.environ.get("VLLM_TORCH_MEM_FRACTION", "").strip()
_FRAC = 0.0
if _FRAC_STR:
    try:
        _FRAC = float(_FRAC_STR)
    except ValueError:
        _FRAC = 0.0

if os.environ.get("AR2X2_ENABLE", "1") == "1" or (0.1 <= _FRAC < 1.0):
    _APPLIED_FRAC = set()

    def _patch_torch_device_hooks(torch_mod):
        if getattr(torch_mod, "_ar2x2_dev_hooked", False):
            return
        torch_mod._ar2x2_dev_hooked = True
        import trail
        import w7ops
        trail.bind(torch_mod)
        w7ops.bind(torch_mod)

        def _on_dev(device):
            _bind_numa_for_device(device)
            if 0.1 <= _FRAC < 1.0:
                try:
                    idx = device.index if hasattr(device, "index") and device.index is not None else int(device)
                    if idx not in _APPLIED_FRAC and torch_mod.cuda.is_available():
                        torch_mod.cuda.set_per_process_memory_fraction(_FRAC, idx)
                        _APPLIED_FRAC.add(idx)
                except Exception:
                    pass

        _orig_set_device = torch_mod.cuda.set_device

        def _wrapped_set_device(device):
            _on_dev(device)
            return _orig_set_device(device)

        torch_mod.cuda.set_device = _wrapped_set_device

        if hasattr(torch_mod, "accelerator") and hasattr(torch_mod.accelerator, "set_device_index"):
            _orig_acc_set = torch_mod.accelerator.set_device_index

            def _wrapped_acc_set(device):
                _on_dev(device)
                return _orig_acc_set(device)

            torch_mod.accelerator.set_device_index = _wrapped_acc_set


_STAGE_EVENTS = collections.deque(maxlen=300)
_PROFILE_TRIGGER = os.environ.get('V1002X2_PROFILE_TRIGGER')


def _is_prof_on():
    return bool(_PROFILE_TRIGGER and os.path.isfile(_PROFILE_TRIGGER))


# 2. SM70 2x2 Hierarchical Collectives v3 + Stage Profiler
if __name__ == "sitecustomize" and os.environ.get("AR2X2_ENABLE", "1") == "1":
    _RADIANT = os.environ["RADIANT_COLLECTIVES"] == "2"
    _RADIANT_AG = {(0,(8,2),"torch.float32"),(0,(8,3),"torch.float32"),(0, (8, 512), "torch.float16"), (1, (8, 3), "torch.float32"),
                   (1, (8, 2), "torch.float32"), (1, (7, 32), "torch.int32"), (0, (7, 32), "torch.int32")}
    _SMALL_PUSH_BLOCKS = int(os.environ.get("AR2X2_SMALL_PUSH_BLOCKS", "0"))
    _MAX_2X2_BYTES = int(os.environ.get("AR2X2_MAX_BYTES", str(36 * 1024 * 1024)))
    _PF_MAX_CHUNK_BYTES = 16 * 1024 * 1024
    _ACTIVE_2X2 = {"handle": None, "rank": -1}

    def _read_pf_mode():
        return os.environ.get('AR2X2_FIXED_PREFILL', 'fp16')

    def _read_qsa_enabled():
        return os.environ.get('V1002X2_QSA', '1') != '0'

    def _patch_cuda_communicator(mod):
        if getattr(mod, "_sm70_2x2_patched", False):
            return
        mod._sm70_2x2_patched = True

        import torch
        import torch.distributed as dist

        import sm70_2x2_ar
        import w7ops

        Cls = mod.CudaCommunicator
        _orig_init = Cls.__init__
        _orig_ar = Cls.all_reduce
        _orig_ar_sum2 = Cls.all_reduce_sum2
        _orig_rs = Cls.reduce_scatter
        _orig_ag = Cls.all_gather
        _orig_agv = Cls.all_gatherv
        _orig_rsv = Cls.reduce_scatterv
        _orig_ar_norm = getattr(Cls, "all_reduce_gemma_rms_norm", None)

        def _record(self, method, t, path):
            try:
                capturing = torch.cuda.is_current_stream_capturing()
            except Exception:
                capturing = False
            key = f"{method}|{tuple(t.shape)}|{str(t.dtype).replace('torch.', '')}|{path}"
            if capturing:
                self._ar2x2_capture_stats[key] += 1
            else:
                self._ar2x2_eager_stats[key] += 1

        def _new_init(self, *args, **kwargs):
            _orig_init(self, *args, **kwargs)
            self._sm70_2x2_handle = None
            self._ar2x2_eager_stats = collections.Counter()
            self._ar2x2_capture_stats = collections.Counter()
            try:
                if (
                    getattr(self, "world_size", 0) == 4
                    and "tp" in str(getattr(self, "unique_name", ""))
                    and torch.cuda.is_available()
                ):
                    rank = int(self.rank_in_group)
                    _bind_numa_for_device(self.device)
                    grp = self.cpu_group
                    src0 = dist.get_global_rank(grp, 0)
                    paths = [f"/dev/shm/vllm_2x2_ar_{uuid.uuid4().hex}"]
                    dist.broadcast_object_list(paths, src=src0, group=grp)
                    shm_path = paths[0]

                    numa_staging = os.environ.get("AR2X2_NUMA_STAGING", "legacy")
                    chosen_staging = [None] * 4
                    dist.all_gather_object(chosen_staging, numa_staging, group=grp)
                    if len(set(chosen_staging)) != 1 or numa_staging not in ("legacy", "local", "peer"):
                        raise ValueError(f"invalid NUMA staging modes: {chosen_staging}")
                    defer_pinning = numa_staging != "legacy"
                    with torch.cuda.device(self.device):
                        if rank == 0:
                            handle = sm70_2x2_ar.create_handle_ex(rank, _MAX_2X2_BYTES, shm_path, False,
                                                                 defer_pinning, numa_staging == "peer")
                        dist.barrier(group=grp)
                        if rank != 0:
                            handle = sm70_2x2_ar.create_handle_ex(rank, _MAX_2X2_BYTES, shm_path, False,
                                                                 defer_pinning, numa_staging == "peer")
                        dist.barrier(group=grp)
                        if defer_pinning:
                            sm70_2x2_ar.register_host(handle)
                        print(f"[ar2x2] rank={rank} NUMA staging={numa_staging}", file=sys.stderr, flush=True)

                        my_ipc = sm70_2x2_ar.get_ipc_handle(handle)
                        all_ipcs = [None] * 4
                        # Agree once on the collective, even with missing symbols or mixed opt-ins.
                        qg_wanted = (os.environ.get("AR2X2_QSA_FUSE_QG", "0") == "1"
                                     and hasattr(sm70_2x2_ar, "nv6_qsa_split_q_gate_out"))
                        dist.all_gather_object(all_ipcs, (my_ipc, qg_wanted), group=grp)
                        qg_enabled = all(item[1] for item in all_ipcs)
                        sm70_2x2_ar.connect_peer(handle, all_ipcs[rank ^ 1][0])
                        sm70_2x2_ar.set_tuning(handle, 1, 4)
                        tagpath=int(os.environ['TAGWIRE_PATH'])
                        sm70_2x2_ar.set_tag_path(handle,tagpath)
                        print(f'[tagwire] rank={rank} path={tagpath} lib={sm70_2x2_ar.__file__}',file=sys.stderr,flush=True)
                        if os.environ.get("V1002X2_PIPELINE"):
                            owner_bytes, parts = map(int, os.environ["V1002X2_PIPELINE"].split(":"))
                            sm70_2x2_ar.set_pipeline(handle, owner_bytes, parts)
                            if os.environ.get('V1002X2_HC_LINK'):
                                mode,n=map(int,os.environ['V1002X2_HC_LINK'].split(':'))
                                sm70_2x2_ar.set_link(handle,mode,n)
                                print(f'[tile_link] rank={rank} mode={mode} parts={n}',file=sys.stderr,flush=True)
                            print(f"[wave] rank={rank} owner_bytes={owner_bytes} parts={parts}",file=sys.stderr,flush=True)
                        if os.environ.get("AR2X2_PREFILL_PARALLEL_H2D") == "1":
                            sm70_2x2_ar.set_prefill_parallel_h2d(handle, True)
                            print(f"[ar2x2] rank={rank} parallel prefill H2D enabled", file=sys.stderr, flush=True)
                        if _SMALL_PUSH_BLOCKS:
                            sm70_2x2_ar.set_small_push_blocks(handle, _SMALL_PUSH_BLOCKS)
                            if os.environ.get("AR2X2_SMALL_PUSH_REGISTER") == "1":
                                sm70_2x2_ar.set_small_push_register(handle, True)
                            print(f"[ar2x2] rank={rank} small push blocks={_SMALL_PUSH_BLOCKS}", file=sys.stderr, flush=True)
                        dist.barrier(group=grp)
                        if rank == 0 and os.path.exists(shm_path):
                            try:
                                os.unlink(shm_path)
                            except OSError:
                                pass

                    self._sm70_2x2_handle = handle
                    _ACTIVE_2X2["qg"] = qg_enabled
                    _ACTIVE_2X2["handle"] = handle
                    _ACTIVE_2X2["rank"] = rank
                    atexit.register(sm70_2x2_ar.destroy_handle, handle)
                    print(
                        f"[sm70_2x2_ar v4] pid={os.getpid()} rank={rank} ENABLED on {self.unique_name} (nb=1, P=4, hw_memop=1, qsa_nv6={int(_read_qsa_enabled())}, pf_mode={_read_pf_mode()})",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as e:
                print(
                    f"[sm70_2x2_ar v3] pid={os.getpid()} init skipped/failed: {e!r}",
                    file=sys.stderr,
                    flush=True,
                )
                self._sm70_2x2_handle = None

        def _can_use_ar(self, t):
            if self._sm70_2x2_handle is None:
                return False
            if t.dtype != torch.float16 or not t.is_cuda or not t.is_contiguous():
                return False
            nbytes = t.numel() * 2
            if nbytes == 0 or nbytes > _MAX_2X2_BYTES or (nbytes & 15) != 0:
                return False
            if (t.data_ptr() & 15) != 0:
                return False
            return True

        def _can_use_pf_rs(self, t):
            if self._sm70_2x2_handle is None or torch.cuda.is_current_stream_capturing():
                return False
            if t.dtype != torch.float16 or not t.is_cuda or not t.is_contiguous():
                return False
            if t.shape[0] % 4 != 0:
                return False
            nbytes = t.numel() * 2
            if nbytes < 65536 or (nbytes & 63) != 0 or (nbytes // 4) > _PF_MAX_CHUNK_BYTES:
                return False
            if (t.data_ptr() & 15) != 0:
                return False
            return True

        def _can_use_pf_ag(self, t):
            if self._sm70_2x2_handle is None or torch.cuda.is_current_stream_capturing():
                return False
            if t.dtype not in (torch.float16, torch.float32, torch.int32) or not t.is_cuda or not t.is_contiguous():
                return False
            chunk_bytes = t.numel() * t.element_size()
            if chunk_bytes < 16384 or (chunk_bytes & 15) != 0:
                return False
            if (t.data_ptr() & 15) != 0:
                return False
            return True

        def _new_ar(self, input_):
            if _can_use_ar(self, input_):
                nbytes = input_.numel() * 2
                if nbytes >= 1024 * 1024 and not torch.cuda.is_current_stream_capturing() and (nbytes & 31) == 0:
                    mode = _read_pf_mode()
                    if mode != "nccl":
                        use_int8 = (mode == "int8")
                        _record(self, "all_reduce", input_, f"2x2_dma_{mode}")
                        out = torch.empty_like(input_)
                        if w7ops.active and not use_int8:
                            owner = w7ops.owner(sm70_2x2_ar, self._sm70_2x2_handle, self.rank_in_group, input_, out)
                            if owner is not None:
                                return owner
                        sm70_2x2_ar.all_reduce_dma_out(self._sm70_2x2_handle, input_, out, use_int8)
                        return out
                _record(self, "all_reduce", input_, "2x2_ar")
                out = torch.empty_like(input_)
                sm70_2x2_ar.all_reduce_out(self._sm70_2x2_handle, input_, out)
                return out
            _record(self, "all_reduce", input_, "fallback_orig")
            return _orig_ar(self, input_)

        def _new_ar_sum2(self, input_a, input_b):
            if (
                _can_use_ar(self, input_a)
                and input_a.shape == input_b.shape
                and input_b.dtype == torch.float16
                and input_b.is_cuda
                and input_b.is_contiguous()
                and (input_b.data_ptr() & 15) == 0
            ):
                _record(self, "all_reduce_sum2", input_a, "2x2_ar_sum2")
                out = torch.empty_like(input_a)
                sm70_2x2_ar.all_reduce_sum2_out(self._sm70_2x2_handle, input_a, input_b, out)
                return out
            _record(self, "all_reduce_sum2", input_a, "fallback_orig")
            return _orig_ar_sum2(self, input_a, input_b)

        def _sm70_2x2_reduce_scatter_sum2(self, first, second):
            mode = _read_pf_mode()
            if (
                mode != "nccl"
                and _can_use_pf_rs(self, first)
                and second.shape == first.shape
                and second.dtype == torch.float16
                and second.is_cuda
                and second.is_contiguous()
                and (second.data_ptr() & 15) == 0
            ):
                use_int8 = (mode == "int8")
                _record(self, "rs_sum2_dim0", first, f"2x2_{mode}")
                out = torch.empty((first.shape[0] // 4,) + first.shape[1:], dtype=first.dtype, device=first.device)
                sm70_2x2_ar.reduce_scatter_sum2_dim0_out(self._sm70_2x2_handle, first, second, out, use_int8)
                return out
            return None

        def _sm70_2x2_all_gather_into(self, out_padded, local):
            mode = _read_pf_mode()
            if (
                mode != "nccl"
                and _can_use_pf_ag(self, local)
                and out_padded.is_cuda
                and out_padded.is_contiguous()
                and out_padded.dtype == local.dtype
                and (out_padded.data_ptr() & 15) == 0
                and out_padded.numel() == local.numel() * 4
            ):
                use_int8 = (mode == "int8") and (local.dtype == torch.float16)
                _record(self, "ag_into_dim0", local, f"2x2_{mode if use_int8 else 'fp16'}")
                sm70_2x2_ar.all_gather_dim0_out(self._sm70_2x2_handle, local, out_padded, use_int8)
                return True
            _record(self, "ag_into_dim0", local, "fallback_nccl")
            return False

        def _new_rs(self, input_, dim=-1):
            norm_dim = dim + input_.dim() if dim < 0 else dim
            if norm_dim == 0 and _can_use_pf_rs(self, input_):
                mode = _read_pf_mode()
                if mode != "nccl":
                    use_int8 = (mode == "int8")
                    _record(self, "reduce_scatter", input_, f"2x2_{mode}")
                    out = torch.empty((input_.shape[0] // 4,) + input_.shape[1:], dtype=input_.dtype, device=input_.device)
                    sm70_2x2_ar.reduce_scatter_dim0_out(self._sm70_2x2_handle, input_, out, use_int8)
                    return out
            _record(self, f"reduce_scatter_d{norm_dim}", input_, "fallback_nccl")
            return _orig_rs(self, input_, dim)

        def _new_ag(self, input_, dim=-1):
            norm_dim = dim + input_.dim() if dim < 0 else dim
            if self._sm70_2x2_handle is not None and input_.is_cuda and input_.dtype in (torch.float16, torch.float32, torch.int32):
                inp_c = input_.contiguous()
                cbytes = inp_c.numel() * inp_c.element_size()
                capturing = torch.cuda.is_current_stream_capturing()

                # 1. CUDA-Graph-safe small AllGather (<= 64 KB/rank, any dim)
                if cbytes > 0 and cbytes <= 65536 and (cbytes & 3) == 0 and (inp_c.data_ptr() & 3) == 0:
                    _record(self, f"all_gather_d{norm_dim}", inp_c, "2x2_small_ag")
                    gathered = torch.empty((4,) + tuple(inp_c.shape), dtype=inp_c.dtype, device=inp_c.device)
                    if (_RADIANT and capturing and
                            (norm_dim,tuple(inp_c.shape),str(inp_c.dtype)) in _RADIANT_AG):
                        print(f'[radiant] rank={self.rank_in_group} op=ag bytes={cbytes}',flush=True)
                        sm70_2x2_ar.neon_gather_out(self._sm70_2x2_handle, inp_c, gathered)
                    else:
                        sm70_2x2_ar.small_all_gather_out(self._sm70_2x2_handle, inp_c, gathered)
                    if norm_dim == 0:
                        return gathered.reshape((4 * inp_c.shape[0],) + tuple(inp_c.shape[1:]))
                    sz = inp_c.shape
                    return gathered.movedim(0, norm_dim).reshape(
                        sz[:norm_dim] + (4 * sz[norm_dim],) + sz[norm_dim + 1:]
                    )

                # 2. Eager large AllGather (>= 16 KB/rank, dim=0 or 2D dim=1)
                if not capturing and cbytes >= 16384 and (cbytes & 15) == 0 and (inp_c.data_ptr() & 15) == 0:
                    mode = _read_pf_mode()
                    if mode != "nccl":
                        if norm_dim == 0:
                            use_int8 = (mode == "int8") and (inp_c.dtype == torch.float16)
                            _record(self, "all_gather_d0", inp_c, f"2x2_{mode if use_int8 else 'lossless'}")
                            out = torch.empty((4 * inp_c.shape[0],) + tuple(inp_c.shape[1:]), dtype=inp_c.dtype, device=inp_c.device)
                            sm70_2x2_ar.all_gather_dim0_out(self._sm70_2x2_handle, inp_c, out, use_int8)
                            return out
                        elif norm_dim == 1 and inp_c.ndim == 2:
                            _record(self, "all_gather_d1", inp_c, "2x2_lossless")
                            gathered = torch.empty((4, inp_c.shape[0], inp_c.shape[1]), dtype=inp_c.dtype, device=inp_c.device)
                            sm70_2x2_ar.all_gather_dim0_out(self._sm70_2x2_handle, inp_c, gathered, False)
                            return gathered.transpose(0, 1).contiguous().reshape(inp_c.shape[0], 4 * inp_c.shape[1])

            _record(self, f"all_gather_d{norm_dim}", input_, "fallback_nccl")
            return _orig_ag(self, input_, dim)

        def _new_agv(self, input_, dim=0, sizes=None):
            t0 = input_[0] if isinstance(input_, list) and input_ else input_
            if isinstance(t0, torch.Tensor):
                _record(self, f"all_gatherv_d{dim}", t0, "orig")
            return _orig_agv(self, input_, dim=dim, sizes=sizes)

        def _new_rsv(self, input_, dim=-1, sizes=None):
            _record(self, f"reduce_scatterv_d{dim}", input_, "orig")
            return _orig_rsv(self, input_, dim=dim, sizes=sizes)

        Cls.__init__ = _new_init
        Cls.all_reduce = _new_ar
        Cls.all_reduce_sum2 = _new_ar_sum2
        Cls.reduce_scatter = _new_rs
        Cls.all_gather = _new_ag
        Cls.all_gatherv = _new_agv
        Cls.reduce_scatterv = _new_rsv
        Cls._sm70_2x2_reduce_scatter_sum2 = _sm70_2x2_reduce_scatter_sum2
        Cls._sm70_2x2_all_gather_into = _sm70_2x2_all_gather_into
        if _orig_ar_norm is not None:
            def _new_ar_norm(self, input_, residual, weight, epsilon, allow_shard_residual=False):
                _record(self, "all_reduce_gemma_rms_norm", input_, "orig")
                return _orig_ar_norm(self, input_, residual, weight, epsilon, allow_shard_residual)
            Cls.all_reduce_gemma_rms_norm = _new_ar_norm

    def _patch_model_runner(mod):
        if getattr(mod, "_ar2x2_prof_patched", False):
            return
        mod._ar2x2_prof_patched = True
        import torch

        Cls = getattr(mod, "GPUModelRunner", None)
        if Cls is None:
            return
        import trail
        _stock = Cls.execute_model

        def _orig_exec(self, sched, *args, **kwargs):
            if not trail.eligible(sched):
                return _stock(self, sched, *args, **kwargs)
            trail.active = True
            try:
                return _stock(self, sched, *args, **kwargs)
            finally:
                trail.active = False

        _orig_samp = Cls.sample_tokens
        _prof_state = {"active": None, "mode": None, "left": 0, "out": None}

        def _wrapped_exec(self, scheduler_output, *args, **kwargs):
            if scheduler_output.total_num_scheduled_tokens >= 320:
                import mirror_mlp
                mirror_mlp.set_step(scheduler_output.num_scheduled_tokens)
                import index_schedule
                index_schedule.set_step(scheduler_output.num_scheduled_tokens)
                if index_schedule.mode == 'diagnose' and torch.cuda.current_device() == 0:
                    return index_schedule.diagnose(_orig_exec, self, scheduler_output, *args, **kwargs)
                import w7ops
                w7ops.enter(scheduler_output)
                try:
                    return _run_exec(self, scheduler_output, *args, **kwargs)
                finally:
                    w7ops.leave()
            return _run_exec(self, scheduler_output, *args, **kwargs)

        def _run_exec(self, scheduler_output, *args, **kwargs):
            if getattr(self, "rank", 0) == 0:
                ntok = getattr(scheduler_output, "total_num_scheduled_tokens", -1)
                if _prof_state["active"] is None and _is_prof_on():
                    try:
                        spec = Path(_PROFILE_TRIGGER).read_text().strip()
                        parts = spec.split(":", 1)
                        pmode = parts[0]
                        pout = parts[1] if len(parts) > 1 else _PROFILE_TRIGGER + ".txt"
                        if (pmode == "decode" and 1 <= ntok <= 16) or (pmode == "prefill" and ntok >= 4096):
                            os.unlink(_PROFILE_TRIGGER)
                            p = torch.profiler.profile(
                                activities=[torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=False,
                            )
                            p.__enter__()
                            _prof_state["active"] = p
                            _prof_state["mode"] = pmode
                            _prof_state["left"] = 10 if pmode == "decode" else 2
                            _prof_state["out"] = pout
                    except Exception:
                        pass

                if _prof_state["active"] is not None:
                    res = _orig_exec(self, scheduler_output, *args, **kwargs)
                    _prof_state["left"] -= 1
                    if _prof_state["left"] <= 0:
                        torch.cuda.synchronize()
                        p = _prof_state["active"]
                        pout = _prof_state["out"]
                        _prof_state["active"] = None
                        p.__exit__(None, None, None)
                        with open(pout + '.kernels', 'w') as fp:
                            for event in p.events():
                                if event.device_type == torch.autograd.DeviceType.CUDA:
                                    fp.write(json.dumps([event.time_range.start, event.time_range.end,
                                                         event.device_index, event.name]) + '\n')
                        try:
                            tbl = p.key_averages().table(sort_by="cuda_time_total", row_limit=40)
                            with open(pout, "w") as f:
                                f.write(tbl + "\n")
                        except Exception as e:
                            with open(pout, "w") as f:
                                f.write(f"PROF ERROR: {e!r}\n")
                    return res

            if not _is_prof_on() or getattr(self, "rank", 0) != 0:
                return _orig_exec(self, scheduler_output, *args, **kwargs)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            ev0.record()
            res = _orig_exec(self, scheduler_output, *args, **kwargs)
            ev1.record()
            ev1.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            gpu_ms = ev0.elapsed_time(ev1)
            ntok = getattr(scheduler_output, "total_num_scheduled_tokens", -1)
            _STAGE_EVENTS.append({"stage": "execute_model", "ntok": ntok, "wall_ms": round(wall_ms, 3), "gpu_ms": round(gpu_ms, 3), "ts": round(t0, 4)})
            return res

        def _wrapped_samp(self, *args, **kwargs):
            if not _is_prof_on() or getattr(self, "rank", 0) != 0:
                return _orig_samp(self, *args, **kwargs)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            ev0.record()
            res = _orig_samp(self, *args, **kwargs)
            ev1.record()
            ev1.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            gpu_ms = ev0.elapsed_time(ev1)
            _STAGE_EVENTS.append({"stage": "sample_tokens", "wall_ms": round(wall_ms, 3), "gpu_ms": round(gpu_ms, 3), "ts": round(t0, 4)})
            return res

        Cls.execute_model = _wrapped_exec
        Cls.sample_tokens = _wrapped_samp
        import positions11
        positions11.install(Cls)
        positions11.install_tokens(Cls)

    def _patch_dflash2_speculator(mod):
        if getattr(mod, "_ar2x2_prof_patched", False):
            return
        mod._ar2x2_prof_patched = True
        import torch

        for name in dir(mod):
            obj = getattr(mod, name)
            if isinstance(obj, type) and hasattr(obj, "propose") and "Speculator" in name:
                _orig_prop = obj.propose

                def _make_wrap(orig_fn):
                    def _wrapped_prop(self, *args, **kwargs):
                        if not _is_prof_on() or torch.cuda.current_device() != 0:
                            return orig_fn(self, *args, **kwargs)
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        t0 = time.perf_counter()
                        ev0.record()
                        res = orig_fn(self, *args, **kwargs)
                        ev1.record()
                        ev1.synchronize()
                        wall_ms = (time.perf_counter() - t0) * 1000.0
                        gpu_ms = ev0.elapsed_time(ev1)
                        _STAGE_EVENTS.append({"stage": "propose", "wall_ms": round(wall_ms, 3), "gpu_ms": round(gpu_ms, 3), "ts": round(t0, 4)})
                        return res
                    return _wrapped_prop

                obj.propose = _make_wrap(_orig_prop)

    def _patch_qsa_ops(mod):
        if getattr(mod, "_ar2x2_qsa_patched", False):
            return
        mod._ar2x2_qsa_patched = True
        import torch
        import sm70_2x2_ar

        _qsa_bound = False
        if os.environ.get("DSH_QSA_ADDRESS", "1") == "1":
            import qsa_address_dispatch
            _qsa_bound = bool(qsa_address_dispatch.bind(mod))

        _orig_qsa = mod.qsa_sparse_paged_attention
        stride_indices = (
            os.getenv("W10_STRIDE", "1") == "1"
            and _qsa_bound
            and os.getenv("DSH_QSA_PREFILL_MODE", "4") == "4"
        )

        def _wrapped_qsa(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            out=None,
            output_gate=None,
            query_positions=None,
            sequence_lengths=None,
            kv_cache_dtype="auto",
            k_scale=1.0,
            v_scale=1.0,
            lse=None,
            k_scale_cache=None,
            v_scale_cache=None,
            max_seq_len=None,
        ):
            handle = _ACTIVE_2X2["handle"]
            rank = _ACTIVE_2X2["rank"]
            if (
                handle is not None
                and _read_qsa_enabled()
                and lse is None
                and not torch.cuda.is_current_stream_capturing()
                and q.is_cuda
                and q.dtype == torch.float16
                and q.ndim == 3
                and q.shape[0] >= 1024
                and (q.shape[0] & 1) == 0
                and q.shape[1] == 4
                and q.shape[2] == 256
                and k_cache.ndim == 4
                and k_cache.shape[2] == 1
                and (output_gate is None or (
                    output_gate.is_cuda and output_gate.device == q.device
                    and output_gate.dtype == torch.float16 and output_gate.numel() == q.numel()
                    and (q.shape[0] // 2) * 4 * 256 * 2 <= 2 * _PF_MAX_CHUNK_BYTES
                ))
            ):
                M = q.shape[0]
                half_M = M >> 1
                half_id = rank & 1

                q_c = q.contiguous()
                q_merged = torch.empty((half_M, 8, 256), dtype=q_c.dtype, device=q_c.device)
                if output_gate is not None:
                    og_c = output_gate.reshape(M, 4, 256).contiguous()
                    og_merged = torch.empty((half_M, 8, 256), dtype=og_c.dtype, device=og_c.device)
                    # A contiguous view may have an unaligned offset. Realign
                    # locally without changing which collective either rank runs.
                    if q_c.data_ptr() & 15:
                        q_c = q_c.clone()
                    if og_c.data_ptr() & 15:
                        og_c = og_c.clone()
                    if _ACTIVE_2X2["qg"]:
                        sm70_2x2_ar.nv6_qsa_split_q_gate_out(handle, q_c, og_c, q_merged, og_merged)
                    else:
                        sm70_2x2_ar.nv6_qsa_split_heads_out(handle, q_c, q_merged)
                        sm70_2x2_ar.nv6_qsa_split_heads_out(handle, og_c, og_merged)
                else:
                    sm70_2x2_ar.nv6_qsa_split_heads_out(handle, q_c, q_merged)
                    og_merged = None

                out_merged = torch.empty((half_M, 8, 256), dtype=q_c.dtype, device=q_c.device)
                indices = logical_indices[half_id::2]
                if not (stride_indices and kv_cache_dtype in ("int8", "int8_per_token_head")):
                    indices = indices.contiguous()
                _orig_qsa(
                    q_merged,
                    k_cache,
                    v_cache,
                    indices,
                    block_table,
                    token_to_req[half_id::2].contiguous(),
                    out_merged,
                    output_gate=og_merged,
                    query_positions=(query_positions[half_id::2].contiguous() if query_positions is not None else None),
                    sequence_lengths=sequence_lengths,
                    kv_cache_dtype=kv_cache_dtype,
                    k_scale=k_scale,
                    v_scale=v_scale,
                    lse=None,
                    k_scale_cache=k_scale_cache,
                    v_scale_cache=v_scale_cache,
                    max_seq_len=max_seq_len,
                )

                out_buf = out if (out is not None and out.is_contiguous() and out.shape == q_c.shape) else torch.empty_like(q_c)
                sm70_2x2_ar.nv6_qsa_gather_heads_out(handle, out_merged, out_buf)
                if out is not None and out_buf is not out:
                    out.copy_(out_buf)
                return out if out is not None else out_buf

            return _orig_qsa(
                q,
                k_cache,
                v_cache,
                logical_indices,
                block_table,
                token_to_req,
                out=out,
                output_gate=output_gate,
                query_positions=query_positions,
                sequence_lengths=sequence_lengths,
                kv_cache_dtype=kv_cache_dtype,
                k_scale=k_scale,
                v_scale=v_scale,
                lse=lse,
                k_scale_cache=k_scale_cache,
                v_scale_cache=v_scale_cache,
                max_seq_len=max_seq_len,
            )

        mod.qsa_sparse_paged_attention = _wrapped_qsa

    def _patch_hyperconnection(mod):
        if getattr(mod, "_ar2x2_hc_patched", False):
            return
        if os.environ.get("AR2X2_HC_FUSE", "1") == "0":
            return
        mod._ar2x2_hc_patched = True
        import torch
        import torch.nn.functional as F
        import sm70_2x2_ar

        if not hasattr(torch.ops, "ar2x2") or not hasattr(torch.ops.ar2x2, "local_hc_project"):
            @torch.library.custom_op("ar2x2::local_hc_project", mutates_args=())
            def _local_hc_project_op(
                xn: torch.Tensor,
                w_down: torch.Tensor,
                w_up: torch.Tensor,
                use_combine: bool,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                M = xn.shape[0]
                if 1 <= M <= 16:
                    xn_c = xn.contiguous()
                    out_lora = torch.empty((M, 256), dtype=xn_c.dtype, device=xn_c.device)
                    out_block = torch.empty((M, 2048), dtype=xn_c.dtype, device=xn_c.device)
                    out_inj = torch.empty((M, 4), dtype=xn_c.dtype, device=xn_c.device)
                    sm70_2x2_ar.local_hc_project_out(
                        xn_c, w_down, w_up, out_lora, out_block, out_inj, use_combine
                    )
                    return out_block, out_inj
                raw = F.linear(xn, w_down)
                lora = F.silu(raw[:, :256] * 0.25)
                inj = raw[:, 256:260] if use_combine else torch.empty((M, 4), dtype=xn.dtype, device=xn.device)
                gates = torch.sigmoid(F.linear(lora, w_up)).view(M, 4, 2048)
                block = (gates * xn.view(M, 4, 2048)).sum(dim=1) * 0.25
                return block, inj

            @_local_hc_project_op.register_fake
            def _local_hc_project_fake(
                xn: torch.Tensor,
                w_down: torch.Tensor,
                w_up: torch.Tensor,
                use_combine: bool,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                M = xn.shape[0]
                return (
                    torch.empty((M, 2048), dtype=xn.dtype, device=xn.device),
                    torch.empty((M, 4), dtype=xn.dtype, device=xn.device),
                )

        Cls = mod.GatedResidual
        _orig_proj_h2048 = Cls._project_h2048_fused

        def _wrapped_proj_h2048(self, xn, *, p2p_allgather=False):
            from vllm.compilation.sm70_decode_graph import is_sm70_decode_graph_compiling

            if is_sm70_decode_graph_compiling():
                if (
                    self.hidden_size == 2048
                    and self.hc_count == 4
                    and self.lora_rank == 256
                    and xn.ndim == 2
                    and xn.shape[1] == 8192
                    and xn.is_cuda
                    and xn.dtype == torch.float16
                ):
                    down_mod = (
                        self.input_mix_weight_down_block_inject
                        if self.use_combine
                        else self.input_mix_weight_down
                    )
                    down_w = getattr(down_mod, "weight", None)
                    up_w = getattr(self.input_mix_weight_up, "weight", None)
                    need_rows = 260 if self.use_combine else 256
                    if (
                        isinstance(down_w, torch.Tensor)
                        and isinstance(up_w, torch.Tensor)
                        and getattr(down_mod, "bias", None) is None
                        and getattr(self.input_mix_weight_up, "bias", None) is None
                        and down_w.ndim == 2
                        and down_w.shape[0] >= need_rows
                        and down_w.shape[1] == 8192
                        and down_w.dtype == torch.float16
                        and down_w.is_cuda
                        and down_w.is_contiguous()
                        and up_w.shape == (8192, 256)
                        and up_w.dtype == torch.float16
                        and up_w.is_cuda
                        and up_w.is_contiguous()
                    ):
                        block, inj = torch.ops.ar2x2.local_hc_project(
                            xn, down_w[:need_rows], up_w, bool(self.use_combine)
                        )
                        return block, (inj if self.use_combine else None)
                return None
            return _orig_proj_h2048(self, xn, p2p_allgather=p2p_allgather)

        Cls._project_h2048_fused = _wrapped_proj_h2048

    import native_bpe
    import ramp
    import w7ops
    _HOOKS = {
        "vllm.entrypoints.openai.api_server": ramp.bind,
        "vllm.renderers.hf": native_bpe.bind,
        "torch": _patch_torch_device_hooks,
        "vllm.distributed.device_communicators.cuda_communicator": _patch_cuda_communicator,
        "vllm.v1.worker.gpu.model_runner": _patch_model_runner,
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator": _patch_dflash2_speculator,
        "vllm.models.qwen4_exp.nvidia.ops.qsa": _patch_qsa_ops,
        "vllm.models.qwen4_exp.nvidia.hyperconnection": _patch_hyperconnection,
        "vllm.models.qwen4_exp.nvidia.model": w7ops.patch_model,
    }

    class _PostImportLoader(importlib.abc.Loader):
        def __init__(self, orig_loader, hook_fn):
            self._orig = orig_loader
            self._hook = hook_fn

        def create_module(self, spec):
            if hasattr(self._orig, "create_module"):
                return self._orig.create_module(spec)
            return None

        def exec_module(self, module):
            self._orig.exec_module(module)
            self._hook(module)


    class _PostImportFinder(importlib.abc.MetaPathFinder):
        def __init__(self, manifest):
            self.sources = {
                item['module']: _OVERLAY / 'vllm' / item['rel']
                for item in manifest['patches']
            }

        def find_spec(self, fullname, path=None, target=None):
            hook = _HOOKS.get(fullname)
            if fullname in self.sources:
                spec = importlib.util.spec_from_file_location(fullname, self.sources[fullname])
            elif hook is not None:
                spec = PathFinder.find_spec(fullname, path, target)
            else:
                return None
            if hook is not None and spec is not None:
                spec.loader = _PostImportLoader(spec.loader, hook)
            return spec

    _manifest = json.loads((_OVERLAY / 'manifest.json').read_text(encoding='utf-8'))
    sys.meta_path.insert(0, _PostImportFinder(_manifest))
