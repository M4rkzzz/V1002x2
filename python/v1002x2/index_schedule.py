"""SM70 TP4: score all columns for equally sized, contiguous groups of prefill queries."""
import json
import os
from pathlib import Path

mode = os.environ.get("V1002X2_INDEX_MODE", "equal")
_step = 0


def tile_rows(columns):
    # 2048 folded rows, FP32 logits in 128 MiB and 4-head scores in 64 MiB.
    return 1024 if columns <= 32768 else 512


def set_step(scheduled):
    global mode, _step
    diag = os.environ.get("MIRROR_DIAG", "").strip()
    prev = mode
    if diag:
        root = Path(diag)
        tag = "index-" + os.environ.get("MIRROR_TAG", "") + "-"
        mode = "equal" if (root / "index_admitted").exists() else "base"
        if len(scheduled) == 1:
            (rid,) = scheduled
            if tag in rid:
                mode = rid.split(tag)[1].split("-")[0]
    else:
        mode = os.environ.get("V1002X2_INDEX_MODE", "equal")
    _step = _step + 1 if prev == mode else 1


def diagnose(execute, *args, **kwargs):
    diag = os.environ.get("MIRROR_DIAG", "").strip()
    if not diag:
        return execute(*args, **kwargs)
    import cProfile
    import pstats
    import torch

    root = Path(diag)
    if _step == 25:
        with cProfile.Profile() as prof:
            result = execute(*args, **kwargs)
        with (root / "host.txt").open("w") as out:
            stats = pstats.Stats(prof, stream=out).strip_dirs()
            stats.sort_stats("time").print_stats(50)
            stats.sort_stats("cumulative").print_stats(70)
        return result
    if _step == 26:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        ) as prof:
            with torch.profiler.record_function("prefill:execute"):
                result = execute(*args, **kwargs)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(root / "index.json.gz"))
        return result
    return execute(*args, **kwargs)


def compare(q, keys, valid, visible, blocks, score, select, rank, old_rows):
    import torch

    columns = keys.shape[0]
    n = tile_rows(columns)
    candidate = torch.empty_like(blocks)
    for start in range(0, 2048, n):
        section = slice(start, start + n)
        logits, lengths = score(q[section], keys, valid, visible[section])
        select(logits, lengths, candidate[section], 512)
        del logits
    diag = os.environ.get("MIRROR_DIAG", "").strip()
    if diag:
        diff = (blocks != candidate).count_nonzero().item()
        with (Path(diag) / f"selections-{rank}.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    dict(rank=rank, columns=columns, previous=old_rows, tile=n, ids=blocks.numel(), diff=diff)
                ) + "\n"
            )
