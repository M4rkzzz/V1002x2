# V1002x2 — Wave 3 Verified Benchmark Summary (`Tree7 v2 + Wave 2 + Wave 3 Prefill MoE`)

Hardware: `4× Tesla V100-SXM2-16GB` (`2+2 NV6` islands `GPU 0↔1` / `GPU 2↔3` @ ~139 GB/s, PCIe Gen3 x8 across dual-socket Xeon E5-2698B v3, 8-channel DDR3 ECC, CUDA 12.8, `sm_70`).  
Target runtime: `1Cat-vLLM 1.6.1+cu128`, `Qwen4-35B-A3B (NVFP4)` + `DFlash2` (`M=8`, `num_speculative_tokens=7`), `max_model_len=262144`, `kv_cache_dtype=int8_per_token_head`, `temp=0`, `enable_thinking=false`.

All measurements taken on warm AOT-loaded processes (`20/20 Directly load AOT compilation`), **38/38 bit-exact output tokens (`34,376/34,376`)**, **38/38 identical acceptance counts**, **8,777 rounds (`AL = 3.912271`)**, **0 Xids**, and **72/72 zero NVLink error counters**.

## 1. Cut #9B — Volta `sm_70` Prefill Routed MoE (`W13-32 + W2` + 63.75 MiB Workspace Trim)

Rewritten `gate128<32>` (`124 REG`, `8,704 B SMEM`, `0 STACK`, ping-pong K-stage double buffering, single-gather X, exact `FMUL → EX2` SiLU) and `down128` (`78 REG`, `8,704 B SMEM`, `0 STACK`, `6 CTA/SM`), paired with trimming a 64 MiB unused FP32 accumulation workspace down to 256 KiB inverse-index (**freeing `63.75 MiB/GPU` = `255 MiB` total**).

- **1,115,684,864 FP16 elements verified `0 bit diff`** across 6 routing microbenchmarks.
- **168/168 4-GPU real-weight regressions bit-exact** (covering 64–8192 rows, non-aligned boundaries 4095/4097/8191, int32/int64 routing, shared + gated reduce).

### 4-GPU Real-Weight MoE Kernel Speedup

| Prefill Rows (`M`) | Stock MoE (`µs`) | **`V1002x2 Wave 3 MoE` (`µs`)** | Latency Reduction |
|---:|---:|---:|---:|
| `64` | `306.97` | **`221.57`** | **`-27.82%`** |
| `1,024` | `546.67` | **`424.77`** | **`-22.30%`** |
| `2,048` *(Brook mode 2)* | `833.58` | **`649.47`** | **`-22.09%`** |
| `4,096` | `1,404.03` | **`1,214.87`** | **`-13.47%`** |
| `8,192` | `2,544.19` | **`2,269.70`** | **`-10.79%`** |

## 2. End-to-End Lossless FP16 Prefill & KV Cache (`Wave 2` → `Wave 3`)

| Prompt Length (`tokens`) | `Wave 2` (`tok/s`) | **`Wave 3` (`tok/s`)** | Gain |
|---:|---:|---:|---:|
| `21,180` | `12,324.8` | **`12,448.1`** | `+1.00%` |
| `21,192` | `12,233.7` | **`12,354.7`** | `+0.99%` |
| `84,257` | `12,666.7` | **`12,818.5`** | **`+1.20%`** |
| `84,269` | `12,603.4` | **`12,810.1`** | **`+1.64%`** |
| `113,457` | `12,411.4` | **`12,676.7`** | **`+2.14%`** |
| `113,485` | `12,396.6` | **`12,597.0`** | **`+1.62%`** |
| `113,500` | `12,428.8` | **`12,697.6`** | **`+2.16%`** |

- **KV Cache Capacity**: `279,976` (`Tree7 v2`) → `283,543` (`Wave 2`) → **`288,893 tokens` (`Wave 3`, `+8,917` total free KV tokens with zero `gpu_memory_utilization` increase)**!
- **38-Request Total Wall Time**: `165.042 s` (`Tree7 v2`) → `163.344 s` (`Wave 2`) → **`162.810 s` (`Wave 3`)**; `Facts 1920` reached **`1,094.92 tok/s`**.
