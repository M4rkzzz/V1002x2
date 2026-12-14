# V1002x2 (`v0.6.0`)

**Extreme-Throughput Lossless Volta (`sm_70`) CUDA/PTX Kernel Suite, Adaptive Greedy & Stochastic Top-K Speculative Tree Engine (`Tree7 v1.3 + Waves 2–12B`), Unified OpenAI Gateway, & Complete Non-Fork `1Cat-vLLM` Overlay for `4× Tesla V100-SXM2` (`2+2 NVLink2`)**

> **🚀 `752.46 tok/s` Official Thinking Decode (`T=1.0, p=0.95, k=20`, `+14.99%` / `-739.67 µs/round`, `0 B` Extra VRAM) · `1,193.2 tok/s` Peak Single-Stream Decode · `14,458.5 tok/s` Lossless FP16 Prefill (up to 113K+) · `0/280` Zero-Reclaim Memory Engine · `288,893` KV Tokens · `34,376 / 34,376` 100% Bit-Exact Greedy · Unified Zero-Censorship OpenAI Gateway (`persistent` Consensus + Loop Guard)**

`V1002x2` is an independent, clean-room Volta (`sm_70`) CUDA/PTX kernel suite, **plug-and-play non-fork overlay** for `1Cat-vLLM 1.6.1+cu128`, and lightweight **Unified OpenAI Gateway** engineered to push dual-carrier **`4× Tesla V100-SXM2-16GB` (`2+2 NV6` NVLink2 + PCIe Gen3 x8)** servers to flagship-class throughput across **both greedy (`T=0`) and official stochastic thinking (`T=1.0, top_p=0.95, top_k=20`) workloads** — with **zero model-quality compromise**, **zero memory-reclaim stalls**, and **zero in-place modification to upstream engine packages**. Every single-GPU `sm_70` kernel also directly accelerates **full-mesh 4× V100** servers.

## What's New in `v0.6.0` (`Tree7 Stochastic Top-20 v1.3` + `Unified OpenAI Gateway`)

- **🎯 Tree7 Stochastic Top-20 v1.3 (`+14.99%` Official Thinking `T=1.0` Decode, `0 B` Extra VRAM)** — Extends adaptive `M=8` speculative tree verification from greedy-only (`T=0`) to exact TP4 stochastic top-`k` / top-`p` sampling (`1 ≤ top_k ≤ 32`, `T > 0`):
  - **`libtree_topk_tp4.so` (`30–32 REG / 0 spill`)**: Per-shard bitonic Top-`K` extraction + `1,280 B/rank` (`top_k=20`) 2×2 `small_all_gather` + single-CTA double-precision exact top-`k`/top-`p` CDF & deterministic Philox-4×32-10 tree verifier. Reuses existing `speculator.hidden_states` scratch (**`0 B` extra allocated VRAM**).
  - **`libbranch_v13.so` (`14–40 REG / 0 spill`) + `late_bind.py`**: Zero-overhead late-bind selector that keeps single-stream greedy (`T=0`) at **0 extra per-round copies/fills/resets** while seamlessly switching between `T=0`, official thinking `T=1.0`, and `B=2..8` concurrent / mixed batches with zero dirty state (`8/8` `B8` pass, `5/5` before/after `T=0` bit-exact).
  - **Verified Speedup**: Full 60-sample official thinking (`T=1.0, p=0.95, k=20`, 5 domains): **`654.36 → 752.46 tok/s (+14.99%, -739.67 µs/round, 60/60 semantic exact)`**; direct cutover-paired 10-req: **`671.78 → 728.15 tok/s (+8.39%, 10/10)`**.
  - **New Peak Single-Stream Decode**: **`1,193.223 tok/s`** (`facts-1920`, up from `1,169.284 tok/s`), with **`34,376 / 34,376`** greedy tokens & `38 / 38` `spec_counters` **100% bit-exact** to Wave 12B.
- **🌐 Unified OpenAI Gateway (`gateway/`, Zero Censorship, 0% Decode Throughput Loss)** — Optional drop-in ASGI sidecar (`uvicorn` + `httpx` + `h11`) supporting both `/v1/chat/completions` and `/v1/responses`:
  - **Official Dual-Mode Qwen4 Presets**: Auto-applies official thinking (`T=1.0, p=0.95, k=20`) vs non-thinking (`T=0.7, p=0.80, k=20, presence_penalty=1.5`) defaults while honoring all explicit caller overrides.
  - **Full 6-Tier Effort Normalization (Chat + Tool Calls)**: Cleanly maps `off`/`none`, `minimal`/`low`, `medium`, `high`, `xhigh`, `max`, and `persistent` into `chat_template_kwargs` across both plain text and native `tools` payloads.
  - **`reasoning_effort="persistent"` Adaptive Consensus**: 2-of-3 independent de-anchored views with verbatim code preservation.
  - **Pathological Loop Guard & Unified Soft-Close**: `PathologicalLoopBreaker` + `effective_limit - reserve` closes runaway `<think>` loops cleanly via `/v1/completions` without imposing arbitrary caps on productive reasoning chains (`70K+` tokens untouched). Zero AST/content blocking.
  - **Measured Forwarding Overhead**: `+1.57 ms` `/health`, `+2.64–3.32 ms` paired TTFT, **`0%` decode throughput loss**.

## Core Engine Highlights (`Waves 1–12B` + `Tree7 v1.3` on `4× V100-SXM2-16GB`)

- **🌊 Up to `14,458.5 tok/s` Lossless FP16 Prefill (`113K` Context!)** — `13,587` (21K tier), **`14,235`** (84K tier), and **`14,289`** (113K tier, peak **`14,458.5`**), delivering **`+35%–42%` over stock `1Cat-vLLM`** with zero quantization of prefill collectives.
- **🧠 Zero-Spill Volta Hand-Tuned Kernels (`Waves 6–12B`)**:
  - **`gdn_conv_post12` (`80 REG / 0 BAR / 0 SMEM / 0 spill`, 6 CTA/SM)**: Single-kernel fusion of causal `conv1d` + SiLU + L2-norm + gate/beta — **`2.33×–2.74×` faster** (`3,360 / 3,360` live dual-shadow `0 bit diff`).
  - **`tiles12` Volta Prefill MoE (`124 REG` W13 trim/band + `78 REG` W2 L2 row banding `B32/B48`, `0 spill`)**: `360 / 360` real-weight `0 bit diff` across all 4 GPUs.
  - **Full QSA Prefill Fusion Stack (`Waves 7–11A`)**: 16/17-bit packed block AllGather (`qsa_u16`/`q17`) + fused `2051`-column expansion (`expand`/`expand_tail`) + fused QSA score (`w8g`) + SM70 Top-512 selector (`w8e`) + single-kernel Q/K/V/gate RoPE front (`w10d`) + strided INT8 QSA prefill (`dsh_qsa_next`).
  - **Zero-Reclaim Memory Engine (`Wave 12A`)**: Reuses `64 MiB` write-only QSA scratch + `128 MiB` `6144` alignment — driving inter-chunk reclaims from `65/88` down to **`0/280`** (`31,423` NVML snapshots `0 MiB` reclaim jump) while keeping **`288,893` KV tokens**.
- **🎯 Zero Intelligence Degradation**: **`853 / 1,035 (82.42%)`** across 5 public benchmarks (outscoring stock `1Cat-vLLM K7` `846 / 1,035` by **`+7` questions**), with every release verified **100% bit-exact** on greedy replay (`34,376 / 34,376` tokens).
- **🔌 Plug-and-Play Non-Fork `1Cat-vLLM` Overlay**: **17 exact zero-fuzz diffs** applied out-of-tree via `scripts/make_overlay.py`, plus **39 compiled `sm_70` shared libraries & native extensions** built by `scripts/build_all.sh`.

| Metric (`4× V100-SXM2-16GB`, `Qwen4-35B-A3B`) | [Wave 5 (`v0.4.0`)](benchmarks/wave5_summary.md) | [Wave 12B (`v0.5.0`)](benchmarks/wave6_to_12b_summary.md) | **[Tree7 v1.3 (`v0.6.0`)](benchmarks/v060_tree7_v13_gateway.md)** |
|---|---:|---:|---:|
| **Official Thinking (`T=1.0, p=0.95, k=20`, 60-sample)** | `654.36 tok/s` *(OFF)* | `654.36 tok/s` *(OFF)* | **`752.46 tok/s` (`+14.99%`, `60/60`)** |
| **Peak Single-Stream Decode (`T=0`, `facts-1920`)** | `1,150+` | `1,169.28 tok/s` | **`1,193.22 tok/s`** |
| **FP16 Prefill 21K / 84K / 113K Tier (`tok/s`)** | `12,519` / `12,909` / `12,732` | **`13,587` / `14,235` / `14,289`** *(peak `14,458.5`)* | **`13,586` / `14,183` / `14,253`** |
| **Greedy 38-Req Aggregate / Bit-Exact** | `583.17` (`34,376/34,376`) | `585.95` (`34,376/34,376`) | **`585.22` (`34,376/34,376`, `0 diff`)** |
| **Allocated VRAM Delta / KV Capacity** | `288,893` KV | `0/280` reclaim · `288,893` KV | **`0 B` delta · `0/31,423` NVML · `288,893` KV** |

---

## Quick Start · `1Cat-vLLM 1.6.1+cu128`

Run from the repository root on Linux in the activated engine environment. Verified with Python 3.12, NumPy, PyTorch 2.10.0+cu128, Python development headers, a CUDA-compatible C++17 compiler, and CUDA 12.8 (`nvcc`, driver stubs, `cuobjdump`). The serving template targets TP4 with NV6 pairs `(0,1)` and `(2,3)`. Review model code before enabling `--trust-remote-code`.

```bash
# 1. Build all 39 sm_70 kernels, native extensions, and checked Tree7 table.
export CUDA_HOME=/usr/local/cuda-12.8 PYTHON_BIN="$(command -v python)"
bash scripts/build_all.sh

# 2. Apply all 17 exact patches out of tree. Add --check for a write-free preflight.
python scripts/make_overlay.py

# 3. Launch the TP4 engine (TREE7_STOCHASTIC_TOPK=1 enabled by default).
#    Option A: Direct engine on :8000
MODEL_DIR=/path/to/target-nvfp4 DRAFT_DIR=/path/to/dflash2 bash scripts/serve_example.sh

#    Option B: Engine on 127.0.0.1:8001 + Unified OpenAI Gateway on 0.0.0.0:8000
HOST=127.0.0.1 PORT=8001 MODEL_DIR=/path/to/target-nvfp4 DRAFT_DIR=/path/to/dflash2 \
  bash scripts/serve_example.sh &
DAILY_UPSTREAM=http://127.0.0.1:8001 GATEWAY_PORT=8000 bash scripts/serve_gateway.sh
```

- `build/table.u8` is `5040 × 8 × 4 × 4` bytes (SHA256 `fe0a2efc1dd71ea5122097ac3e03c87ec211bad0566f4420619abd9fdee968da`).
- Default `scripts/build_all.sh` builds all Volta `.so` kernels (including `libbranch_v13.so` and `libtree_topk_tp4.so`), CPython host extension `ids12`, PyTorch extensions (`sm70_2x2_ar`, `w9_link`, `dsh_qsa_next`), and extracts the 6 stock prefill MoE symbols from local `vllm/_C.abi3.so` to build both `dispatch.so` and `tiles12.so` (`124 REG / 0 spill`). With `BUILD_W3_DISPATCH=0`, MoE cleanly falls back to the stock prefill operator. Never redistribute `build/` or `overlay/`.
- Toggle stochastic Tree7 verification via `TREE7_STOCHASTIC_TOPK=1` (default in `scripts/serve_example.sh`) or `TREE7_STOCHASTIC_TOPK=0` (greedy-only `v0.5.0` behavior).
- The launcher puts `overlay/sitecustomize.py` first on `PYTHONPATH`. Its finder redirects the **17 modules** in [patches/manifest.json](patches/manifest.json) and installs **9 post-import hooks** (`torch`, `cuda_communicator`, `model_runner`, `speculator`, `ops.qsa`, `hyperconnection`, `model`, `api_server`, `renderers.hf`).
- See [gateway/README.md](gateway/README.md) for Unified OpenAI Gateway configuration (`reasoning_effort="persistent"`, official dual sampling, soft-close loop guard, and OpenAI `/v1/chat/completions` + `/v1/responses` details).
- CPU-only unit tests (overlay, Tree7 v1.3 state machine, and unified gateway — no engine or GPU required): `python -B -m unittest discover -s tests`.

### Patch Map (`17` Exact Zero-Fuzz Diffs)

| Diff | Installed module under `vllm/` | Integration |
|---|---|---|
| [01](patches/01_gdn_verify.patch) | `model_executor/layers/fla/ops/sm70/gdn_verify.py` | Tree7 exact 1-step recurrent state & commit |
| [02](patches/02_sm70_greedy_verify.patch) | `v1/worker/gpu/spec_decode/sm70_greedy_verify.py` | Greedy tree verification |
| [03](patches/03_model_runner.patch) | `v1/worker/gpu/model_runner.py` | Round prep, island setup, vote, Wave 6D `w6target` embed gather & **Tree7 Top-20 v1.3 late-bind stochastic routing** |
| [04](patches/04_qwen3_dflash2.patch) | `model_executor/models/qwen3_dflash2.py` | FP16 island lookup & draft postprocessing |
| [05](patches/05_qwen3_dflash.patch) | `model_executor/models/qwen3_dflash.py` | Next-layer packed convolution weights |
| [06](patches/06_ple_layer.patch) | `models/qwen4_exp/nvidia/ple_layer.py` | Tree-aware PLE & NV6-sharded projections |
| [07](patches/07_dflash_sm70.patch) | `model_executor/models/dflash_sm70.py` | Volta draft GEMM |
| [08](patches/08_skinny_sm70_moe.patch) | `model_executor/layers/fused_moe/experts/skinny_sm70_moe.py` | Wave 3/12B Prefill MoE dispatch & stock fallback |
| [09](patches/09_sm70_fp16_gemv.patch) | `models/qwen4_exp/nvidia/sm70_fp16_gemv.py` | Dense projection selection |
| [10](patches/10_qwen3_5_mtp_bounded_head.patch) | `model_executor/models/qwen3_5_mtp_bounded_head.py` | Target `KEEP=32`, Wave 6B `score32`, rank-major certification & draft head packing |
| [11](patches/11_sm70_hcx.patch) | `models/qwen4_exp/nvidia/sm70_hcx.py` | Hyperconnection projections |
| [12](patches/12_qsa.patch) | `models/qwen4_exp/nvidia/qsa.py` | Tree QSA, Prism & Wave 10D fused Q/K/V/gate front (`w10d`) |
| [13](patches/13_model.patch) | `models/qwen4_exp/nvidia/model.py` | Mirrored MoE islands, prefill overlap & communication |
| [14](patches/14_speculator.patch) | `v1/worker/gpu/spec_decode/dflash2/speculator.py` | Tree7 planner, fused pre-draft inputs & **Tree7 Top-20 v1.3 cached branch / `sample_tree_random` hook** |
| [15](patches/15_qsa_ops.patch) | `models/qwen4_exp/nvidia/ops/qsa.py` | Waves 7–12A QSA `3×512` retiling, `64 MiB` zero-reclaim scratch reuse, `w8g` score, `w8e` Top-512, `w8a`/`w7ops` packed expand |
| [16](patches/16_qwen_gdn_linear_attn.patch) | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | Wave 12B `80-REG` fused GDN causal `conv1d` + post-conv prep (`gdn12`) |
| [17](patches/17_hyperconnection.patch) | `models/qwen4_exp/nvidia/hyperconnection.py` | Cut-through TP4 `hc_bridge` (`8K` / `4K–8K` `w9_link` / `256–768` `trail`) & decode `asm_gate`/`asm_project` |

---

## Target `2+2 NVLink2` Architecture

```text
  +---------------------+    PCIe Gen3 x8 + QPI     +---------------------+
  |  NVLink2 Island A   | <=======================> |  NVLink2 Island B   |
  |  GPU 0 <==NV6==> 1  |   (Zero-copy NUMA DMA)    |  GPU 2 <==NV6==> 3  |
  |     (~139 GB/s)     |                           |     (~139 GB/s)     |
  +---------------------+                           +---------------------+
```

Instead of suffering cross-socket PCIe/QPI stalls in generic TP4 collectives, `V1002x2` co-designs communication, speculative decoding, memory layout, and Volta Tensor Core math end-to-end:

1. **Topology-Aware 2×2 Communication (`spark::arc`, `tagwire`, `brook`, `w9_link`, `tile_link 9:4`)**: Fused intra-island NV6 reduction + lock-free zero-copy NUMA-pinned host exchange + RMSNorm for decode, paired with Mode-2 dual-microbatch MoE prefill compute/DMA overlap (`brook`), `[2,2|2,1,1]` asymmetric host-DMA pipelining (`9:4`), variable-M `4K–8K` cut-through links (`w9_link`), and locked-algorithm cuBLASLt projections (`pair_lt`).
2. **Lossless Adaptive Speculative Tree (`Tree7 v2` + `Stochastic Top-K v1.3`)**: Fixed `M=8` adaptive speculative tree across all 4 subsystems (`branch`/`branch_v13`, `tree_verify_topk_tp4`, `PLE`, 30-layer **1-step exact sequential GDN `twine`**, 10-layer `tree_qsa`). Delivers **100% bit-exact** greedy verification and exact TP4 top-`k`/top-`p` stochastic verification with zero extra VRAM.
3. **Zero-Spill Volta `sm_70` PTX & Fusion Stack (`Waves 1–12B`)**:
   - **Wave 12B Fused GDN (`gdn_conv_post12.cu`)**: `80 REG / 0 BAR / 0 SMEM / 0 spill` (`6 CTA/SM`), `2.33×–2.74×` faster causal `conv1d` + post-conv SiLU/L2-norm/gate (`3,360 / 3,360` live shadow `0 diff`).
   - **Wave 3 → 12B Prefill MoE (`prefill_moe_fast.cu` + `tiles12.cu`)**: `124 REG` W13 trim/band + `78 REG` W2 L2 row banding (`B32/B48`, `0 spill`), `360 / 360` real-weight `0 diff`, reclaiming `63.75 MiB/GPU`.
   - **Waves 7–11A Full QSA Prefill Stack**: 16/17-bit packed block AllGather (`qsa_u16_pack`, `q17`), direct `2051`-col fused expansion (`expand`, `expand_tail`), fused score (`qsa_fused_score`), Top-512 selector (`qsa_topk512_fast`), single-kernel Q/K/V/gate front (`qsa_front_fuse`), and strided INT8 QSA prefill (`dsh_qsa_next`).
   - **Wave 12A Zero-Reclaim Memory & Host Engine**: `64 MiB` QSA output-buffer reuse + `128 MiB` `6144` allocator alignment (`65/88 → 0/280` reclaims) + `ids12` single-pass C token packer (`9.27 → 0.51 ms`) + vectorized UVA RoPE staging (`positions11`).
   - **Waves 1–6 Decode Fast Path**: Hand-written FP16 PTX `mma.m8n8k4` (`flow` at `661 GB/s`, `shoal`), NV6-sharded PLE (`ferry`), fused `current::surge`, `vote`, Draft NVFP4 `head` (`88.2 µs`, `99.9999%` recall), 10-in-1 `step`, FP16 NV6 `island`, `draft_head_post`, `predraft_fuse`, Wave 6B `target_head_post` (`score32`), and Wave 6D `embed_gather_2x2`.

---

## Benchmarks & Intelligence Verification

### 1. Public Benchmark Decode Throughput (`tok/s`, `temp=0`, `enable_thinking=false`)

| Benchmark | Stock `M=1` (No Spec) | Stock `1Cat 1.6.1 K7` | **`V1002x2 Tree7 v2`** | vs Stock `K7` | vs `M=1` |
|---|---:|---:|---:|---:|---:|
| **HumanEval** (164) | `101.69` *(6-q subset)* | `496.20` | **`1,000.38`** *(med `1,051.0`)* | **`2.02×`** | **`9.84×`** |
| **GSM8K** (128) | — | `400.47` | **`851.83`** *(med `860.4`)* | **`2.13×`** | — |
| **GPQA Diamond** (198) | `101.76` | `290.88` | **`657.13`** | **`2.26×`** | **`6.46×`** |
| **C-Eval** (260) | — | `248.77` | **`549.51`** | **`2.21×`** | — |
| **MMLU** (285) | — | `225.16` | **`487.31`** | **`2.16×`** | — |

### 2. Five-Benchmark Intelligence Verification (`1,035` Paired Questions, `temp=0`)

| Benchmark | Stock `1Cat 1.6.1 K7` | **`V1002x2 Tree7 v2`** | Delta |
|---|---:|---:|---:|
| **GSM8K** (128) | `124/128 (96.88%)` | **`124/128 (96.88%)`** | `0` |
| **HumanEval** (164) | `154/164 (93.90%)` | **`152/164 (92.68%)`** | `-2` *(4/6 closer to M=1 on diff subset)* |
| **GPQA Diamond** (198) | `137/198 (69.19%)` | **`139/198 (70.20%)`** | **`+2`** |
| **MMLU** (285) | `230/285 (80.70%)` | **`229/285 (80.35%)`** | `-1` |
| **C-Eval** (260) | `201/260 (77.31%)` | **`209/260 (80.38%)`** | **`+8`** |
| **Total (`1,035`)** | `846/1035 (81.74%)` | **`853/1035 (82.42%)`** | **`+7` (`p = 0.530`)** |

Full reports: [benchmarks/v060_tree7_v13_gateway.md](benchmarks/v060_tree7_v13_gateway.md) · [benchmarks/wave6_to_12b_summary.md](benchmarks/wave6_to_12b_summary.md) · [benchmarks/wave5_summary.md](benchmarks/wave5_summary.md) · [benchmarks/wave4_summary.md](benchmarks/wave4_summary.md) · [benchmarks/wave3_summary.md](benchmarks/wave3_summary.md) · [benchmarks/wave2_summary.md](benchmarks/wave2_summary.md) · [benchmarks/intelligence_audit.md](benchmarks/intelligence_audit.md)

---

## Kernel Modules (`csrc/` — 39 Shared Libraries & Extensions in Default Build)

| Module | Files | Role |
|---|---|---|
| `branch_v13` / `tree_verify_topk_tp4` | `csrc/tree7/{branch_v13.cu,tree_verify_topk_tp4.cu}` | **`v0.6.0` Tree7 Stochastic Top-K v1.3** (`0 B` extra VRAM, `+14.99%` official thinking `T=1.0` decode) |
| `gdn_conv_post12` | `csrc/gdn_sm70/gdn_conv_post12.cu` | **Wave 12B** `80-REG` fused GDN causal `conv1d` + SiLU/L2-norm/gate (`2.33×–2.74×`) |
| `tiles12` / `prefill_moe_fast` / `dispatch` | `csrc/moe_sm70/{tiles12.cu,dispatch12.cpp,prefill_moe_fast.cu,dispatch.cpp,frag.cuh}` | **Wave 3 & 12B** `124-REG` W13 trim/band + `78-REG` W2 L2 row-banded Prefill MoE |
| `qsa_sm70` | `csrc/qsa_sm70/{qsa_u16_pack,q17,expand,expand_tail,qsa_topk512_fast,qsa_fused_score,qsa_front_fuse,dsh_qsa_next}.cu` | **Waves 7–11A** full QSA prefill fusion & strided INT8 attention stack |
| `w9_link` / `pair_lt` | `csrc/comm_2x2/w9_link/{tile_link_var.cuh,gen_w9_link.py}`, `wire_prefill/pair_lt.cu` | **Waves 9A & 11A** variable-M `4K–8K` HC link & locked-algo Brook cuBLASLt |
| `ids12` | `csrc/host/ids12.c` | **Wave 12A** CPython single-pass `int32` prompt token packer (`18.1×`) |
| `target_head_post` / `embed_gather_2x2` | `csrc/dflash2_ple/{target_head_post.cu,embed_gather_2x2.cu,hc.cuh}` | **Wave 6B/6D** target `score32` & direct 8-row `2×2` vocab embed gather |
| `wire_prefill` | `csrc/comm_2x2/wire_prefill/{sm70_2x2_ar.cu,tile_link.cuh,*.cuh}` | NUMA-pinned `2×2` ReduceScatter/AllGather, HC bridge & Wave 7D `9:4` `[2,2\|2,1,1]` link |
| `spark::arc` / `hc_down` / `hc_up` | `csrc/comm_2x2/spark_arc/{loom.cu,hc_fixed.cu,hc_up.cu,pinned.cuh}` | Fused `2×2` NV6 + zero-copy pinned-RAM AllReduce + RMSNorm & HC projections |
| `brook` | `csrc/comm_2x2/brook/brook.cu` | Mode-2 dual-microbatch MoE prefill compute/DMA overlap |
| `branch` / `twine` / `prism` / `tree_qsa` | `csrc/tree7/{branch.cu,twine.cu,prism.cu,tree_qsa/*}` | Lossless `Tree7 v2` planner, 4-GPU `vote`, 1-step exact GDN & sparse QSA |
| `front` / `rill` / `shoal` | `csrc/moe_sm70/{front.cu,rill.cu,shoal.cu,mma.cuh}` | Volta `sm_70` Decode MoE & bit-exact FP16 `mma.m8n8k4` output projection |
| `flow` / `ferry` / `current` / `head` / `step` / `island` / `draft_head_post` / `predraft_fuse` | `csrc/dflash2_ple/*.cu` | **Waves 1–5** DFlash2 MLP (`661 GB/s`), NV6 PLE, `current::surge`, Draft NVFP4 LM Head, 10-in-1 `step`, FP16 NV6 `island`, draft post/pre-draft fusion |

---

## Roadmap

- [x] **Wave 1 (`Tree7 v2`)**: `flow`, `ferry`, `current::surge`, lossless 1-step exact `Tree7` verifier (`2.0×–2.3×` over stock K7, 1,035-question zero-degradation audit).
- [x] **Wave 2 (`v0.2.0`)**: `shoal` FP16 MMA + `81.25 MiB/GPU` reclaimed, `KEEP=32` + 4-GPU fused `vote`, Draft NVFP4 `head` (`99.9999%` recall), 10-in-1 fused `step`.
- [x] **Wave 3 (`v0.3.0`)**: `prefill_moe_fast` Volta `sm_70` Prefill MoE (`-22%` to `-28%`), `63.75 MiB/GPU` reclaimed → `288,893` KV tokens.
- [x] **Waves 4–5 (`v0.4.0`)**: FP16 NV6 `island`, `draft_head_post`, `predraft_fuse` (`583.17 tok/s`, `12,909 tok/s` prefill) & out-of-tree overlay.
- [x] **Waves 6–12B (`v0.5.0`)**: Wave 6B/6D target head & direct embed gather, Wave 7–11A full QSA prefill fusion & `9:4`/`w9_link` collectives, Wave 11B `band32` & UVA RoPE, Wave 12A `0/280` zero-reclaim memory engine & `ids12`, Wave 12B `124-REG` `tiles12` & `80-REG` `gdn_conv_post12` → **`14,458.5 tok/s` lossless FP16 prefill & `1,169.3 tok/s` peak decode (`585.95 tok/s` aggregate, `34,376 / 34,376` bit-exact)**.
- [x] **Tree7 Stochastic Top-20 v1.3 & Unified Gateway (`v0.6.0`)**: Exact TP4 top-`k`/top-`p` speculative tree verification (`libbranch_v13.so`, `libtree_topk_tp4.so`, `late_bind.py`) achieving **`752.46 tok/s` (`+14.99%`)** on official thinking `T=1.0` with **`0 B` extra VRAM** and **`1,193.22 tok/s`** greedy peak decode, plus zero-censorship Unified OpenAI Gateway (`gateway/`) with official dual sampling, 6-tier effort normalization, `persistent` consensus, and loop-guarded soft-close.
- [ ] **Next — Multi-Request & DeepSeek-V4.1 `sm_70` Expansion**: Batched `B=2/4/8` general concurrency fast paths and Volta `sm_70` / `2+2 NV6` specialization for large hybrid MoE models.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
