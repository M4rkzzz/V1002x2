"""Private TP4/K7 scratch warmup. No user requests, weights, KV, or prefix cache touched."""
import torch


def warm():
    from vllm.v1.worker.gpu.input_batch import InputBuffers, prepare_batch_inputs_fused
    from vllm.v1.worker.gpu.pp_utils import scatter_draft_tokens

    device = torch.device("cuda", torch.cuda.current_device())
    scratch = InputBuffers(8, 256, device)
    idx = scratch.idx_mapping[:1]
    idx.fill_(3)
    seq = scratch.query_start_loc[:2]
    cu = scratch.cu_num_logits[:2]
    prev = torch.zeros(8, 1, device=device, dtype=torch.int64)
    past = torch.zeros(8, device=device, dtype=torch.int32)
    prefill = torch.zeros_like(past)
    dst = prev.new_zeros(8, 7)
    src = torch.arange(1, 8, dtype=torch.int64, device=device).view(1, 7)
    scatter_draft_tokens(dst, idx, src)
    for length in (32, 64, 128, 256, 8):
        draft = length == 8
        logits = 8 if draft else 1
        seq[1] = length
        cu[1] = logits
        prefill[3] = 0 if draft else length
        prepare_batch_inputs_fused(scratch, idx, seq, cu, past, prev, prefill, dst, logits, length, draft)
    assert scratch.input_ids[:8].tolist() == list(range(8))
    print(f"[aux_warm] rank={device.index} steps=7 mapping_offset={idx.storage_offset()} scratch_ok=1", flush=True)
