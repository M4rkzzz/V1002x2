# V1002x2 — Wave 2 Verified Benchmark Summary (`Tree7 v2 + Wave 2`)

Hardware: `4× Tesla V100-SXM2-16GB` (`2+2 NV6` islands `GPU 0↔1` / `GPU 2↔3` @ ~139 GB/s, PCIe Gen3 x8 across dual-socket Xeon E5-2698B v3, 8-channel DDR3 ECC, CUDA 12.8, `sm_70`).  
Target runtime: `1Cat-vLLM 1.6.1+cu128`, `Qwen4-35B-A3B (NVFP4)` + `DFlash2` (`M=8`, `num_speculative_tokens=7`), `max_model_len=262144`, `kv_cache_dtype=int8_per_token_head`, `temp=0`, `enable_thinking=false`.

All measurements were taken on warm AOT-loaded processes (`Directly load AOT compilation` across all 4 TP ranks; cold-compile processes are discarded).

## 1. Progressive Wave 2 Step-by-Step Ladder (38 Requests, 34,376 Output Tokens)

Every promoted step achieved **38/38 bit-exact output tokens (34,376 / 34,376)**, **38/38 identical acceptance counts**, **8,777 identical speculative rounds (`AL = 3.912271`)**, **0 Xid errors**, and **72/72 zero NVLink error counters**.

| Stage | Aggregate Decode (`tok/s`) | Avg Round (`ms/r`) | Delta (`µs/r`) | Total Wall (38 reqs) | KV Cache (`tokens`) |
|---|---:|---:|---:|---:|---:|
| `Tree7 v2` Baseline | `563.76` | `6.9396` | — | `165.042 s` | `279,976` |
| + Cut #6: Local FP16 MMA Out + Free 81.25 MiB/GPU | `566.40` | `6.9072` | `-32.36` | `164.848 s` | `290,676` |
| + Cut #7A-1: Bounded Target Head `KEEP 128 → 32` | `567.33` | `6.8959` | `-11.26` | `164.511 s` | `290,676` |
| + Cut #7A-2: Fused 4-GPU Argmax + Tree7 Verify | `568.80` | `6.8781` | `-17.80` | `164.274 s` | `290,676` |
| + Cut #7B: Draft-Only NVFP4 LM Head (`99.9999%` top-16) | `570.84` | `6.8535` | `-24.60` | `164.208 s` | `283,543` |
| + Cut #8: 10-in-1 Fused Round-Start Metadata Kernel | **`575.32`** | **`6.8002`** | **`-53.33`** | **`163.344 s`** | **`283,543`** |

**Total Wave 2 gain over `Tree7 v2`**: **`-139.35 µs/round` (`+2.05%` across all 38/38 tasks, `+3,567` extra KV Cache tokens)**.

## 2. Per-Task Decode Throughput (`Tree7 v2` → `Wave 2`)

| Task | `Tree7 v2` (`tok/s`) | **`Wave 2` (`tok/s`)** | Gain |
|---|---:|---:|---:|
| `general/code` (768) | `673.11` | **`688.66`** | `+2.31%` |
| `general/sort` (768) | `854.54` | **`874.04`** | `+2.28%` |
| `general/explain` (768) | `527.60` | **`539.58`** | `+2.27%` |
| `general/design-cn` (768) | `509.10` | **`521.50`** | `+2.44%` |
| `general/reasoning` (768) | `480.00` | **`491.12`** | `+2.32%` |
| `facts/arithmetic` | `926.41` | **`954.05`** | `+2.98%` |
| `facts/facts-480` | `915.00` | **`945.27`** | `+3.31%` |
| `facts/facts-1920` | `1,054.43` | **`1,077.88`** | `+2.22%` |
| `fresh/facts-1920` (4 runs) | `984.0–1,032.2` | **`1,016.8–1,109.9`** | `+3.3% ~ +9.0%` |
| `long/code` (4K) | `724.17` | **`738.31`** | `+1.95%` |
| `long/design-cn` (4K) | `523.54` | **`533.38`** | `+1.88%` |
| `long/explain` (4K) | `512.06` | **`521.85`** | `+1.91%` |
| `long/reasoning` (3K) | `492.74` | **`502.68`** | `+2.02%` |
| `long/source-code` (113K) | `557.67` | **`566.76`** | `+1.63%` |
| `long/source-analysis` (113K) | `483.08` | **`490.40`** | `+1.52%` |

## 3. Lossless FP16 Long-Context Prefill Medians (17 Requests, 7 Prompt Lengths)

| Prompt Length (`tokens`) | Steady-State Median FP16 Prefill (`tok/s`) |
|---:|---:|
| `21,180` | **`12,324.8`** |
| `21,192` | **`12,233.7`** |
| `84,257` | **`12,666.7`** |
| `84,269` | **`12,603.4`** |
| `113,457` | **`12,411.4`** |
| `113,485` | **`12,396.6`** |
| `113,500` | **`12,428.8`** |

## 4. Rejected / Archived Candidates (Empirical Discipline)

- **Cut #6 Cross-GPU Early Publish**: Won single-layer microbench (`-25 µs/r`) but regressed full 4-GPU graph decode by `-10.90%` due to cooperative-grid skew; rejected.
- **Cut #7C Intra-Island FP8 CandidateSelector**: +12 net accepted tokens offline, but regressed 4 individual tasks; rejected under strict per-task non-regression gate.
- **Cut #8 Layer-39 Arc + Aux Direct Write**: `-9.14 µs/r` decode (`576.09 tok/s`), but `+1.87 s` total wall-time and `-1,783` KV tokens; archived.
- **Flow Interleaved SiLU**: `96.93 µs` vs baseline `93.47 µs`; rejected.
- **GDN `Splits=16` (128 CTA) / `REG 65→63`**: `Splits=16` regressed ~80 µs; `REG 63` saved only ~2 µs across 30 layers; archived.
