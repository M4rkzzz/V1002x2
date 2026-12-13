# V1002x2

**Extreme-Throughput Lossless Volta (`sm_70`) CUDA/PTX Kernel Suite & Adaptive Speculative Tree Engine (`Tree7 v2 + Wave 2 + Wave 3`) for `4× Tesla V100-SXM2` (`2+2 NVLink2`)**

> **🚀 `1,000–1,110 tok/s` Single-Stream Decode · `12,818 tok/s` Lossless FP16 Prefill (up to 113K+) · `-22%` to `-28%` Prefill MoE Latency · `2.0×–2.3×` Faster Than Stock `1Cat-vLLM 1.6.1 K7` · `6.5×–9.8×` Faster Than No-Spec `M=1` · `853/1,035` (+7 vs Stock K7) Zero Intelligence Degradation**

`V1002x2` is an independent, clean-room Volta (`sm_70`) CUDA/PTX kernel suite and lightweight Python runtime library engineered to turn dual-carrier **`4× Tesla V100-SXM2-16GB` (`2+2 NV6` NVLink2 + PCIe Gen3 x8)** servers into flagship-speed LLM inference engines — with **zero model-quality compromise** and **zero modification to upstream engine packages**. Every single-GPU `sm_70` kernel (`Tree7`, exact 1-step GDN, PTX `mma.m8n8k4`, Draft NVFP4 LM Head, fused metadata prep, Prefill/Decode MoE) also directly accelerates **full-mesh 4× V100** servers.

---

## Highlights (`v0.3.0` — `Tree7 v2 + Wave 2 + Wave 3` on `4× V100-SXM2-16GB`)

- **🔥 `1,000.4 tok/s` HumanEval** (median **`1,051.0 tok/s`**) — **`2.02×`** over stock `1Cat-vLLM K7`, **`9.84×`** over no-spec `M=1`
- **⚡ `851.8 tok/s` GSM8K** (median **`860.4 tok/s`**) · **`657.1 tok/s` GPQA Diamond** (**`2.26×`** over stock K7, **`6.46×`** over `M=1`)
- **⚡ Up to `1,109.9 tok/s`** sustained decode (`Facts 1920: 1,094.9–1,109.9 tok/s`, `Arithmetic: 954.1 tok/s`, `Sort: 874.0 tok/s`, `Long Code 4K: 738.3 tok/s`)
- **🌊 `12,355 – 12,818 tok/s` Lossless FP16 Prefill** across 21K, 84K, and 113K contexts (**`+20%–26%`** over stock `1Cat-vLLM`), powered by Wave 3's **`-22.1%` to `-27.8%`** faster Volta `sm_70` Prefill MoE kernels (`1.11B` FP16 elements `0 bit diff`)
- **💾 `288,893` KV Cache Tokens (`+8,917` Free KV Tokens)** — freed `81.25 MiB/GPU` dead QPN8 tables (Wave 2) + `63.75 MiB/GPU` unused FP32 MoE workspace (Wave 3) = **`580 MiB` total VRAM reclaimed** across 4 GPUs without raising `gpu_memory_utilization`
- **🎯 Zero Intelligence Degradation**: **`853 / 1,035 (82.42%)`** across 5 public benchmarks (outscoring stock K7 `846 / 1,035` by **`+7` questions**) + **100% bit-exact verification (`34,376 / 34,376` identical tokens across all 38 requests)**

---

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
3. **Volta `sm_70` PTX & Fusion Stack (`Wave 1 + Wave 2 + Wave 3`)**:
   - **Wave 3 Prefill MoE (`prefill_moe_fast.cu`)**: Single-gather X + ping-pong K-stage double-buffered `gate128<32>` (`124 REG`, `0 STACK`, exact `FMUL → EX2` SiLU) and `down128` (`78 REG`, `6 CTA/SM`), slashing 4-GPU real-weight MoE latency by **`-27.8%` (64 rows) / `-22.1%` (2048 Brook rows) / `-10.8%` (8192 rows)** while reclaiming `63.75 MiB/GPU`.
   - **Hand-written FP16 Volta PTX `mma.sync.aligned.m8n8k4` kernels** (`flow` at **661 GB/s**, `shoal` bit-exact output projection)
   - **NV6-sharded Layer-1 PLE** `key_proj + value_proj` (`ferry`, **`-52.5 µs/r`**, 2× lower VRAM)
   - **Fused 10× `tagwire::reduce32 + dflash_conv_rmsnorm`** (`current::surge`)
   - **Fused 4-GPU rank-election + Tree7 verify** (`vote`, verified on 10,080 trees)
   - **Draft-only NVFP4 LM Head** (`head`, **`88.2 µs`**, **`99.9999%`** top-16 recall, zero AL loss across 8,777 rounds)
   - **10-in-1 fused round-start metadata prep kernel** (`step`, **`-53.3 µs/r`**)

---

## Verified Benchmarks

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

## Kernel Modules (`csrc/` — 14 Volta `sm_70` Shared Libraries)

| Module | Files | Role |
|---|---|---|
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

## Quick Build (`CUDA 12.8`, `sm_70`)

```bash
git clone https://github.com/M4rkzzz/V1002x2.git
cd V1002x2

# Build all 14 Volta sm_70 shared libraries into ./build
CUDA_HOME=/usr/local/cuda-12.8 PYTHON_BIN=/path/to/venv/bin/python bash scripts/build_all.sh
```

Python ctypes bindings live in `python/v1002x2/` and automatically load compiled `.so` artifacts from `V1002X2_BUILD_DIR` (default `./build`). See `scripts/serve_example.sh` for a parameterized launch template.

> **Warm AOT Tip**: Under `VLLM_USE_AOT_COMPILE=1`, restart once after the initial cold `torch.compile` run so all 4 ranks hit `Directly load AOT compilation` (eliminating a `~7%` cold-compile overhead).

---

## Roadmap

- [x] **Wave 1 (`Tree7 v2`)**: `flow`, `ferry`, `current::surge`, lossless 1-step exact `Tree7` verifier (`2.0×–2.3×` over stock K7, 1,035-question zero-degradation audit).
- [x] **Wave 2 (`v0.2.0`)**: `shoal` FP16 MMA + `81.25 MiB/GPU` reclaimed, `KEEP=32` + 4-GPU fused `vote`, Draft NVFP4 `head` (`99.9999%` recall), 10-in-1 fused `step` (`38/38` bit-exact).
- [x] **Wave 3 (`v0.3.0`)**: `prefill_moe_fast` Volta `sm_70` Prefill MoE W13/W2 (`-22%` to `-28%` kernel latency, `12,818 tok/s` 84K & `12,698 tok/s` 113K FP16 prefill, `63.75 MiB/GPU` workspace reclaimed → `288,893` KV tokens, `1.11B` elements `0 bit diff`).
- [ ] **Next Frontier**: Optional hardware HBM2 overclock multiplier (`1053–1080 MHz`, global `×1.12–1.15`) & multi-trajectory High-IQ `Ultra` API gateway (`enable_thinking=True` + parallel `batch=4~8` cross-synthesis).

---

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
