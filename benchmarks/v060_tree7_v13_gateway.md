# V1002x2 `v0.6.0` Summary — Tree7 Stochastic Top-20 v1.3 & Unified OpenAI Gateway

Hardware & engine baseline: `4× Tesla V100-SXM2-16GB` (`2+2 NV6` NVLink2 pairs `0↔1`, `2↔3`), `1Cat-vLLM 1.6.1+cu128`, `Qwen4-35B-A3B` NVFP4 + `DFlash2 K7`, `262,144` max context, `int8_per_token_head` KV cache, `288,893` KV tokens, `TREE7_STOCHASTIC_TOPK=1`, `TREE7_QUALIFY=0`.

---

## 1. Tree7 Stochastic Top-20 v1.3 (`branch_v13.cu` + `tree_verify_topk_tp4.cu` + `late_bind.py`)

### Design

- **TP4 Exact Top-K / Top-P Speculative Tree Verification (`libtree_topk_tp4.so`)**:
  - `local_topk32` (30–32 REG, 0 spill/stack/local): extracts per-shard top-`width` (`width ≤ 32`) `(val, id)` pairs across all 8 tree rows directly from local shard logits (`62,080` cols/rank), reusing existing `speculator.hidden_states` scratch — **`0 B` extra VRAM allocation**.
  - Exchanges only `8 × width × 8 B` (`1,280 B/rank` for `top_k=20`) over existing `sm70_2x2_ar.small_all_gather_out`.
  - `global_topk_tree_verify` (32 REG, 0 spill/stack/local): 8 warps merge the 4 shards via bitonic merge, compute exact double-precision temperature-scaled top-`k` / top-`p` CDF, draw deterministic per-`(seed, position, row)` Philox-4×32-10 uniform samples, and verify the adaptive tree path in a single CTA without a second launch.
- **Zero-Overhead Late-Bind Selector (`libbranch_v13.so` + `late_bind.py`)**:
  - `branch_v13` (`select7` + `verify7` + `compact`, 14–40 REG, 0 spill/stack/local): reuses retired diagnostic words `packet[18:32]` (`private_ids`) and `packet[33]` (`defer_flag`) — zero new GPU tensors, zero CUDA graph recapture.
  - Pure greedy (`T=0`) single-stream requests run directly on the native path with zero per-round host copies, zero defer writes, and zero resets (`0/0/0/0`).
  - Stochastic requests (`T > 0`, `1 ≤ top_k ≤ 32`) defer writing branched draft IDs into `private_ids` until the runner confirms an unmixed `B1 × 8` FULL CUDA-graph step; mixed batches (`1D+1P`, `B2..B8`) cleanly discard the ticket and revert to linear verification without corrupting request state.

### Official Thinking Mode Benchmark (`T=1.0, top_p=0.95, top_k=20, min_p=0, presence_penalty=0, repetition_penalty=1.0`)

Five-category evaluation (math, code, logic, Chinese, long-fact) running to natural `stop`, matched prompt & seed per task:

| Comparison | Decode `tok/s` | `ms / round` | `AL` (`1 + acc/r`) | Semantic Exact | Sum of Wall Time |
|---|---:|---:|---:|---:|---:|
| Direct Paired 10-req (`OFF`, pre-cutover) | `671.78` | `7.2843` | `4.9248` | `10 / 10` | `6.203 s` |
| Direct Paired 10-req (`v1.3 ON`) | **`728.15`** (`+8.39%`) | **`6.7440`** (`-540.3 µs`) | `4.9485` | **`10 / 10`** | **`6.005 s`** |
| Archived Full 60-sample (`OFF`, same prompts & seeds) | `654.36` | `7.5162` | `4.9610` | `60 / 60` | `38.579 s` |
| Full 60-sample (`v1.3 ON`) | **`752.46`** (**`+14.99%`**) | **`6.7766`** (**`-739.67 µs`**) | **`5.1545`** | **`60 / 60`** | **`35.397 s`** |

*Note: Stochastic sampling draws valid trajectories under the exact target top-k/top-p law (`60/60` semantic exact); the 60-sample `OFF` arm is the archived Step 4 baseline on identical prompts and seeds, while the 10-request pair was measured back-to-back across the production cutover.*

### Greedy (`T=0`) Parity, Peak Decode, Transitions & Memory Health

- **Bit-Exact Greedy 38-Request Hard Suite**: **`38 / 38` requests, `34,376 / 34,376` output tokens, `38 / 38` `spec_counters` 100% identical** (`AL = 3.912271`) to frozen Wave 12B (`v0.5.0`).
  - **New Peak Single-Stream Decode**: **`1,193.223 tok/s`** (`facts-1920`, `+23.939 tok/s` / `+2.05%` vs `1,169.284 tok/s`).
  - Greedy aggregate: `585.219 tok/s` (`-0.125%`, within run-to-run noise); 21K / 84K / 113K Prefill medians: `13,586.37` / `14,182.68` / `14,253.20 tok/s`.
- **Dynamic Mode Transitions (`T=0 → Official Thinking T=1.0 → B8 Concurrency → T=0`)**:
  - `B8` concurrent batch: **`8 / 8` complete & semantically correct**.
  - Before/after `T=0` 5-prompt check: `5 / 5` exact token IDs & spec counters (`113` rounds, `513` accepted, `842.95 → 841.81 tok/s`, `-0.134%`, zero dirty state).
- **Zero Extra VRAM & Hardware Health**:
  - **20 / 20 HOT AOT** (`4 × 5`), KV capacity **`288,893`** tokens unchanged.
  - Allocated memory at post-capture cleanup: **`13,972,640,256 B / GPU`** (`Δ = 0 B` vs Wave 12B).
  - External NVML telemetry across full 38-request replay: **`31,423` snapshots**, **`0 MiB`** max reclaim jump (`0` abnormal reclaims); cutover hardware audit **`100 / 100` PASS** (`ΔNVLink = 0`, `Xid = 0`).

---

## 2. Unified OpenAI Gateway (`gateway/`)

Lightweight ASGI gateway (`uvicorn` + `httpx` + `h11`) deployed on `:8000` in front of loopback `1Cat-vLLM` (`127.0.0.1:8001`):

- **Official Dual Sampling**: Automatic `T=1.0 / p=0.95 / k=20` (thinking) and `T=0.7 / p=0.80 / k=20 / presence_penalty=1.5` (non-thinking), with full caller override support.
- **6-Tier Effort Normalization**: Maps `off`/`none`, `minimal`/`low`, `medium`, `high`, `xhigh`, `max`, and `persistent` seamlessly across both text and native `tools` payloads (`7/7` live HTTP 200 verified across `off`, `medium`, `high`, `xhigh`, `persistent`, `tools`, and multimodal image inputs).
- **Adaptive Consensus (`persistent`)**: 2-of-3 independent de-anchored views with verbatim code preservation.
- **Pathological Loop Guard & Unified Soft-Close**: `PathologicalLoopBreaker` + `effective_limit - reserve` (`reserve = min(1024, max(64, limit // 4))`) soft-closes `<think>` with `[198, 248069, 198]` and completes via `/v1/completions`. Zero artificial thinking cap on productive chains (`70,000+` token reasoning passes untouched).
- **Zero Content/AST Blocking**: Verbatim passthrough of arbitrary Python/shell code.

### Same-Host Paired Direct vs Gateway Overhead (`interleaved, warmed`)

| Request Type | Pairs | Direct Median | Gateway Median | Paired Median Delta | Direct → Gateway Decode |
|---|---:|---:|---:|---:|---:|
| `/health` | `40` | `2.01 ms` | `3.61 ms` | `+1.57 ms` | — |
| `T=0` First Token / Decode | `12` | `233.88 ms` | `237.14 ms` | `+3.32 ms` | `951.57 → 955.96 tok/s` |
| `T=1.0` First Token / Decode | `12` | `235.09 ms` | `238.18 ms` | `+2.64 ms` | `780.56 → 782.22 tok/s` |

Result: **0% decode throughput loss**, `< 2 ms` `/health` overhead, and `~2.6–3.3 ms` paired TTFT forwarding overhead.
