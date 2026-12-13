# V1002x2 (`v0.4.0`)

**Extreme-Throughput Lossless Volta (`sm_70`) CUDA/PTX Kernel Suite, Adaptive Speculative Tree Engine (`Tree7 v2 + Waves 2–5`), & Complete Non-Fork `1Cat-vLLM` Overlay for `4× Tesla V100-SXM2` (`2+2 NVLink2`)**

> **🚀 `1,000–1,113 tok/s` Peak Single-Stream Decode · `12,909 tok/s` Lossless FP16 Prefill (up to 113K+) · `583.17 tok/s` (`6.7087 ms/round`) 38-Task Aggregate · `2.0×–2.3×` Faster Than Stock `1Cat-vLLM 1.6.1 K7` · `6.5×–9.8×` Faster Than No-Spec `M=1` · `288,893` KV Tokens · `853/1,035` (+7 vs Stock K7) Zero Intelligence Degradation**

`V1002x2` is an independent, clean-room Volta (`sm_70`) CUDA/PTX kernel suite and **plug-and-play non-fork overlay** for `1Cat-vLLM 1.6.1+cu128` engineered to turn dual-carrier **`4× Tesla V100-SXM2-16GB` (`2+2 NV6` NVLink2 + PCIe Gen3 x8)** servers into flagship-speed LLM inference engines — with **zero model-quality compromise** and **zero in-place modification to upstream engine packages**. Every single-GPU `sm_70` kernel (`Tree7`, exact 1-step GDN, PTX `mma.m8n8k4`, Draft NVFP4 LM Head, fused post/pre-draft pipelines, Prefill/Decode MoE) also directly accelerates **full-mesh 4× V100** servers.

## Highlights (`v0.4.0` — `Tree7 v2 + Waves 2–5` on `4× V100-SXM2-16GB`)

- **🔥 Up to `1,112.8 tok/s` Sustained Single-Stream Decode** (`fresh/facts-1920-1: 1,112.8 tok/s`, `HumanEval: 1,000.4 tok/s`, `Arithmetic: 982.5 tok/s`, `Sort: 887.2 tok/s`, `GSM8K: 851.8 tok/s`, `Long Code 4K: 747.4 tok/s`, `GPQA Diamond: 657.1 tok/s`)
- **⚡ `583.17 tok/s` (`6.7087 ms/round`) Full 38-Request Hard Suite** — monotonic lossless wins across Waves 2–5 (`-139.4 µs` Wave 2 → `-53.3 µs` Wave 4 FP16 NV6 IPC `island` → `-57.1 µs` Wave 5 `4F + 4H` fused draft post/pre-draft pipelines), **100% bit-exact (`34,376 / 34,376` output tokens identical, `AL = 3.912271`)**
- **🌊 `12,519 – 12,909 tok/s` Lossless FP16 Prefill** across 21K, 84K, and 113K contexts (**`+21%–27%`** over stock `1Cat-vLLM`), driven by Wave 3's **`-22.1%` to `-27.8%`** faster Volta `sm_70` Prefill MoE (`1.11B` FP16 elements `0 bit diff`)
- **💾 `288,893` KV Cache Tokens (`+8,917` Free KV Tokens)** — reclaimed `145 MiB/GPU` (`580 MiB` total) + `60 MiB/GPU` in-place Tide repack without raising `gpu_memory_utilization`
- **🎯 Zero Intelligence Degradation**: **`853 / 1,035 (82.42%)`** across 5 public benchmarks (outscoring stock `1Cat-vLLM K7` `846 / 1,035` by **`+7` questions**)
- **🔌 Plug-and-Play Non-Fork `1Cat-vLLM` Overlay**: Complete runtime (`branch_runtime`, `branch_ple`, `twine_op`, `spark_runtime`, `island`, `post`, `predraft`, `w3moe`), deterministic `table.u8` generator, and **14 minimal unified diffs (`1,149` lines total)** applied out-of-tree via `scripts/make_overlay.py`

| Warm 38-Request Replay | [Wave 4](benchmarks/wave4_summary.md) | **[Wave 5 (`v0.4.0`)](benchmarks/wave5_summary.md)** | Delta |
|---|---:|---:|---:|
| **Aggregate Decode (`tok/s`)** | `578.24` | **`583.17`** | **`+0.85%`** |
| **Round Latency (`ms/round`)** | `6.7658` | **`6.7087`** | **`-57.11 µs/r`** |
| **FP16 Prefill 21K / 84K / 113K (`tok/s`)** | `12,477 / 12,893 / 12,714` | **`12,519 / 12,909 / 12,732`** | **`+0.12% to +0.33%`** |
| **KV Capacity (`262K` ctx, tokens)** | `288,893` | **`288,893`** | `0` |
| **Bit-Exact Output Tokens (`38/38`)** | `34,376 / 34,376` | **`34,376 / 34,376`** | **`0 diff` (`AL 3.912271`)** |

## Three steps · 1Cat-vLLM 1.6.1+cu128

Run from the repository root on Linux in the activated engine environment. The verified build uses Python 3.12, NumPy, PyTorch 2.10.0+cu128, Python development headers, a CUDA-compatible C++17 compiler and the CUDA 12.8 toolkit including `nvcc`, driver stubs and `cuobjdump`. The serving template assumes TP4 with NV6 pairs (0,1) and (2,3). Review the model code before enabling `--trust-remote-code`.

```bash
# 1. Build for sm_70 and generate the checked Tree7 table.
export CUDA_HOME=/usr/local/cuda-12.8 PYTHON_BIN="$(command -v python)"
bash scripts/build_all.sh

# 2. Apply all patches out of tree. Add --check for a write-free preflight.
python scripts/make_overlay.py

# 3. Replace both paths. Only this step starts the GPU service.
MODEL_DIR=/path/to/target-nvfp4 DRAFT_DIR=/path/to/dflash2 bash scripts/serve_example.sh
```

- `build/table.u8` is 5040 × 8 × 4 × 4 bytes. The generator checks SHA256 `fe0a2efc1dd71ea5122097ac3e03c87ec211bad0566f4420619abd9fdee968da`. The default build includes the `sm70_2x2_ar` Python extension and extracts the prefill cubin from the local `_C.abi3.so`. With `BUILD_W3_DISPATCH=0` or no engine extension, the optional dispatcher is skipped and MoE uses the stock prefill operator and workspace. Never redistribute `build/` or `overlay/`.
- Use `--vllm-dir /path/to/site-packages/vllm` to override auto-discovery. `--output` selects a separate overlay directory. Set `V1002X2_OVERLAY_DIR` to that absolute path when serving. Use `V1002X2_BUILD_DIR` consistently for a custom build. Rebuild and regenerate after changing the engine; a hunk mismatch is an error, not a fuzzy match.
- The launcher puts the generated `sitecustomize.py` first on `PYTHONPATH`. Its finder redirects the 14 modules in [the manifest](patches/manifest.json) and runs eight post-import hooks, including hooks on the replaced runner and speculator. Helpers default to `python/v1002x2` (`V1002X2_PYTHON_DIR`). Keep this environment scoped to the service. To revert, stop it and launch the unmodified engine without the overlay.
- NUMA pinning reads Linux node CPU lists within the current affinity mask. Set `V1002X2_NUMA_PIN=0` to disable it. Defaults: `RADIANT_COLLECTIVES=2`, `TAGWIRE_PATH=5`, `VLLM_V2_CUDAGRAPH_MEM_MIB=324`. Profiling is opt-in via `V1002X2_PROFILE_TRIGGER`. Compare warm runs only after all ranks have loaded the compiled graphs.
- CPU regressions: `python -B -m unittest discover -s tests`. They do not require the engine or a GPU.

### Patch map

| Diff | Installed module under `vllm/` | Integration |
|---|---|---|
| [01](patches/01_gdn_verify.patch) | `model_executor/layers/fla/ops/sm70/gdn_verify.py` | Tree7 recurrent state and commit |
| [02](patches/02_sm70_greedy_verify.patch) | `v1/worker/gpu/spec_decode/sm70_greedy_verify.py` | Greedy tree verification |
| [03](patches/03_model_runner.patch) | `v1/worker/gpu/model_runner.py` | Round preparation, island setup and vote |
| [04](patches/04_qwen3_dflash2.patch) | `model_executor/models/qwen3_dflash2.py` | FP16 island lookup and draft postprocessing |
| [05](patches/05_qwen3_dflash.patch) | `model_executor/models/qwen3_dflash.py` | Next-layer packed convolution weights |
| [06](patches/06_ple_layer.patch) | `models/qwen4_exp/nvidia/ple_layer.py` | Tree-aware PLE and sharded projections |
| [07](patches/07_dflash_sm70.patch) | `model_executor/models/dflash_sm70.py` | Volta draft GEMM |
| [08](patches/08_skinny_sm70_moe.patch) | `model_executor/layers/fused_moe/experts/skinny_sm70_moe.py` | Prefill MoE dispatch and stock fallback |
| [09](patches/09_sm70_fp16_gemv.patch) | `models/qwen4_exp/nvidia/sm70_fp16_gemv.py` | Dense projection selection |
| [10](patches/10_qwen3_5_mtp_bounded_head.patch) | `model_executor/models/qwen3_5_mtp_bounded_head.py` | Target KEEP=32 and rank-major certification; draft head packing |
| [11](patches/11_sm70_hcx.patch) | `models/qwen4_exp/nvidia/sm70_hcx.py` | Hyperconnection projections |
| [12](patches/12_qsa.patch) | `models/qwen4_exp/nvidia/qsa.py` | Tree QSA and Prism |
| [13](patches/13_model.patch) | `models/qwen4_exp/nvidia/model.py` | MoE, prefill overlap and communication |
| [14](patches/14_speculator.patch) | `v1/worker/gpu/spec_decode/dflash2/speculator.py` | Tree planner and fused pre-draft inputs |

## Target `2+2 NVLink2` Architecture

```text
  +---------------------+    PCIe Gen3 x8 + QPI     +---------------------+
  |  NVLink2 Island A   | <=======================> |  NVLink2 Island B   |
  |  GPU 0 <==NV6==> 1  |   (Zero-copy NUMA DMA)    |  GPU 2 <==NV6==> 3  |
  |     (~139 GB/s)     |                           |     (~139 GB/s)     |
  +---------------------+                           +---------------------+
```

Instead of suffering cross-socket PCIe/QPI stalls in generic TP4 collectives, `V1002x2` co-designs communication, speculative decoding, and Volta Tensor Core math end-to-end:

1. **Topology-Aware 2×2 Communication (`spark::arc`, `tagwire`, `brook`)**: Fused intra-island NV6 reduction + lock-free zero-copy NUMA-pinned host exchange + RMSNorm for decode, paired with Mode-2 dual-microbatch MoE prefill compute/DMA overlap (`brook`).
2. **Lossless Adaptive Speculative Tree (`Tree7 v2`)**: Fixed `M=8` adaptive speculative tree across all 4 subsystems (`branch`, `PLE`, 30-layer **1-step exact sequential GDN `twine`**, 10-layer `tree_qsa`). Eliminates stock 2-step odd/even 1-ULP drift to achieve **100% bit-exact** tree verification.
3. **Volta `sm_70` PTX & Fusion Stack (`Waves 1–5`)**:
   - **Wave 3 Prefill MoE (`prefill_moe_fast.cu`)**: Single-gather X + ping-pong K-stage double-buffered `gate128<32>` (`124 REG`, `0 STACK`, exact `FMUL → EX2` SiLU) and `down128` (`78 REG`, `6 CTA/SM`), slashing 4-GPU real-weight MoE latency by **`-27.8%` (64 rows) / `-22.1%` (2048 Brook rows) / `-10.8%` (8192 rows)** while reclaiming `63.75 MiB/GPU`.
   - **Hand-written FP16 Volta PTX `mma.sync.aligned.m8n8k4` kernels** (`flow` at **661 GB/s**, `shoal` bit-exact output projection)
   - **NV6-sharded Layer-1 PLE** `key_proj + value_proj` (`ferry`, **`-52.5 µs/r`**, 2× lower VRAM)
   - **Fused 10× `tagwire::reduce32 + dflash_conv_rmsnorm`** (`current::surge`)
   - **Fused 4-GPU rank-election + Tree7 verify** (`vote`, verified on 10,080 trees)
   - **Draft-only NVFP4 LM Head** (`head`, **`88.2 µs`**, **`99.9999%`** top-16 recall, zero AL loss across 8,777 rounds)
   - **10-in-1 fused round-start metadata prep kernel** (`step`, **`-53.3 µs/r`**)

---

## Historical benchmarks · Tree7 v2 through Wave 3

### 1. Public Benchmark Decode Throughput (`tok/s`, `temp=0`, `enable_thinking=false`)

| Benchmark | Stock `M=1` (No Spec) | Stock `1Cat 1.6.1 K7` | **`V1002x2 Tree7 v2`** | vs Stock `K7` | vs `M=1` |
|---|---:|---:|---:|---:|---:|
| **HumanEval** (164) | `101.69` *(6-q subset)* | `496.20` | **`1,000.38`** *(med `1,051.0`)* | **`2.02×`** | **`9.84×`** |
| **GSM8K** (128) | — | `400.47` | **`851.83`** *(med `860.4`)* | **`2.13×`** | — |
| **GPQA Diamond** (198) | `101.76` | `290.88` | **`657.13`** | **`2.26×`** | **`6.46×`** |
| **C-Eval** (260) | — | `248.77` | **`549.51`** | **`2.21×`** | — |
| **MMLU** (285) | — | `225.16` | **`487.31`** | **`2.16×`** | — |

### 2. Full Stack Progression (`Tree7 v2` → `Wave 2` → `Wave 3 v0.3.0`, 38/38 Bit-Exact)

| Workload / Metric | `Tree7 v2` | `Wave 2` | **`Wave 3 (v0.3.0)`** | Highlight |
|---|---:|---:|---:|---|
| `facts/facts-1920` (decode) | `1,054.4 tok/s` | `1,077.9 tok/s` | **`1,094.9 tok/s`** | Up to **`1,109.9 tok/s`** peak |
| `facts/arithmetic` / `general/sort` | `926.4 / 854.5` | `954.1 / 874.0` | **`950.0 / 871.4 tok/s`** | `+2.0%–2.5%` over `Tree7 v2` |
| `long/code` (4K) / `general/code` | `724.2 / 673.1` | `738.3 / 688.7` | **`737.2 / 686.6 tok/s`** | `2.35×` over stock K7 |
| **21K FP16 Prefill (median)** | `12,115–12,232` | `12,259` | **`12,379–12,448 tok/s`** | `+21%` over stock K7 |
| **84K FP16 Prefill (median)** | `12,548–12,615` | `12,610` | **`12,810–12,818 tok/s`** | Approaching 13K lossless FP16 |
| **113K FP16 Prefill (median)** | `12,336–12,438` | `12,411` | **`12,677–12,698 tok/s`** | **`+2.16%`** in Wave 3 alone |
| **KV Cache Capacity (`262K` ctx)** | `279,976` | `283,543` | **`288,893 tokens`** | **`+8,917`** free KV tokens |
| **38-Request Total Wall Time** | `165.042 s` | `163.344 s` | **`162.810 s`** | Monotonic end-to-end win |

### 3. Five-Benchmark Intelligence Verification (1,035 Paired Questions, `temp=0`)

| Benchmark | Stock `1Cat 1.6.1 K7` | **`V1002x2 Tree7 v2`** | Delta |
|---|---:|---:|---:|
| **GSM8K** (128) | `124/128 (96.88%)` | **`124/128 (96.88%)`** | `0` |
| **HumanEval** (164) | `154/164 (93.90%)` | **`152/164 (92.68%)`** | `-2` *(4/6 closer to M=1 on diff subset)* |
| **GPQA Diamond** (198) | `137/198 (69.19%)` | **`139/198 (70.20%)`** | **`+2`** |
| **MMLU** (285) | `230/285 (80.70%)` | **`229/285 (80.35%)`** | `-1` |
| **C-Eval** (260) | `201/260 (77.31%)` | **`209/260 (80.38%)`** | **`+8`** |
| **Total (1,035)** | `846/1035 (81.74%)` | **`853/1035 (82.42%)`** | **`+7` (`p = 0.530`)** |

Full reports: [benchmarks/wave3_summary.md](benchmarks/wave3_summary.md) · [benchmarks/wave2_summary.md](benchmarks/wave2_summary.md) · [benchmarks/intelligence_audit.md](benchmarks/intelligence_audit.md)

---

## Kernel Modules (`csrc/` — 22 shared libraries with the default build)

| Module | Files | Role |
|---|---|---|
| `prism` / `hc_down` / `hc_up` | `csrc/tree7/prism.cu`, `csrc/comm_2x2/spark_arc/hc_*.cu` | QSA and hyperconnection paths |
| `dispatch` | `csrc/moe_sm70/dispatch.cpp` | Wave 3 prefill bridge to six local engine symbols |
| `island` | `csrc/dflash2_ple/island.cu` | Wave 4 FP16 NV6 candidate lookup |
| `draft_head_post` / `predraft_fuse` | `csrc/dflash2_ple/{draft_head_post,predraft_fuse}.cu` | Wave 5 candidate selection and draft input preparation |
| `spark::arc` | `csrc/comm_2x2/spark_arc/{loom.cu,pinned.cuh}` | Fused 2×2 NV6 + zero-copy pinned-RAM AllReduce + RMSNorm |
| `wire_prefill` | `csrc/comm_2x2/wire_prefill/sm70_2x2_ar.cu` + `*.cuh` | NUMA-pinned 2×2 prefill ReduceScatter / AllGather & HC bridge |
| `brook` | `csrc/comm_2x2/brook/brook.cu` | Mode-2 dual-microbatch MoE prefill compute/DMA overlap |
| `branch` + `vote` | `csrc/tree7/branch.cu` | Adaptive `M=8` Tree7 planner + Wave 2 fused 4-GPU argmax & tree verify |
| `twine` | `csrc/tree7/twine.cu` | Exact 1-step sequential recurrence GDN Tree7 verifier |
| `tree_qsa` | `csrc/tree7/tree_qsa/{tree_prism.cu,tree_index.cu,*.cuh}` | Tree7 sparse QSA `int8_per_token_head` attention & commit bank |
| `prefill_moe_fast` | `csrc/moe_sm70/{prefill_moe_fast.cu,frag.cuh}` | **Wave 3** bit-exact Volta `sm_70` Prefill MoE W13/W2 (`-22%` to `-28%`) |
| `front` / `rill` | `csrc/moe_sm70/{front.cu,rill.cu}` | Volta `sm_70` Island MoE front/W2 and high-occupancy W13 SwiGLU |
| `shoal` | `csrc/moe_sm70/{shoal.cu,mma.cuh}` | Wave 2 bit-exact FP16 `mma.m8n8k4` output projection |
| `flow` | `csrc/dflash2_ple/flow.cu` | Pure FP16 Volta PTX `mma.m8n8k4` DFlash2 MLP (`661 GB/s`) |
| `ferry` | `csrc/dflash2_ple/ferry.cu` | NV6-sharded Layer-1 PLE `key_proj + value_proj` (`-52.5 µs/r`) |
| `current::surge` | `csrc/dflash2_ple/{current.cu,abi.cuh}` | Fused 10× `tagwire::reduce32` + `dflash_conv_rmsnorm` |
| `head` | `csrc/dflash2_ple/head.cu` | Wave 2 Draft-only NVFP4 LM Head (`88.2 µs`, `99.9999%` recall) |
| `step` | `csrc/dflash2_ple/step.cu` | Wave 2 10-in-1 fused round-start metadata kernel (`-53.3 µs/r`) |

---

## Roadmap

- [x] **Wave 1 (`Tree7 v2`)**: `flow`, `ferry`, `current::surge`, lossless 1-step exact `Tree7` verifier (`2.0×–2.3×` over stock K7, 1,035-question zero-degradation audit).
- [x] **Wave 2 (`v0.2.0`)**: `shoal` FP16 MMA + `81.25 MiB/GPU` reclaimed, `KEEP=32` + 4-GPU fused `vote`, Draft NVFP4 `head` (`99.9999%` recall), 10-in-1 fused `step` (`38/38` bit-exact).
- [x] **Wave 3 (`v0.3.0`)**: `prefill_moe_fast` Volta `sm_70` Prefill MoE W13/W2 (`-22%` to `-28%` kernel latency, `12,818 tok/s` 84K & `12,698 tok/s` 113K FP16 prefill, `63.75 MiB/GPU` workspace reclaimed → `288,893` KV tokens, `1.11B` elements `0 bit diff`).
- [x] **Waves 4–5 (`v0.4.0`)**: FP16 island lookup, draft postprocessing, pre-draft fusion and complete overlay wiring.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
