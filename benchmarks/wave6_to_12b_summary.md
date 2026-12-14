# Waves 6–12B Benchmark Summary (`v0.5.0`)

Verified on `4× Tesla V100-SXM2-16GB` (`2+2 NV6` NVLink2 + PCIe Gen3 x8/QPI, CUDA 12.8 `sm_70`), `1Cat-vLLM 1.6.1+cu128`, `Qwen4-35B-A3B-Heretic-NVFP4` + `Qwen4-35B-A3B-Dflash2` (`K=7`, `int8_per_token_head`, `262K` context).

All measurements are warm AOT replays (4 ranks × 5 graphs verified identical AST), **38/38 requests & `34,376 / 34,376` output tokens 100% bit-exact** (`34,338` timed decode tokens across `8,777` rounds, `AL = 3.912271`), `KV = 288,893 ± 0` tokens, `0` Xids, `72/72` NVLink error counters = `0`.

## 1. End-to-End Progression (`Wave 5 v0.4.0` → `Wave 12B v0.5.0`)

| Retained Release | Key Additions | 21K (`21,180`) | 84K (`84,257`) | 113K (`113,485`) | 38-Req Decode | Round Latency | Total TTFT | Total Wall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Wave 5 (`v0.4.0`)** | `island`, `draft_head_post`, `predraft_fuse` | `12,607.30` | `12,964.50` | `12,767.38` | `583.17 tok/s` | `6.7087 ms` | `101.01 s` | `160.25 s` |
| **Wave 6** | `6B` target `score32` + `6D` direct 8-row `2×2` embed gather | `12,685.61` | `12,999.48` | `12,896.71` | `584.77 tok/s` | `6.6903 ms` | `100.38 s` | `159.47 s` |
| **Wave 7** | `7A` 16/17-bit QSA pack, `7B` PLE 9-row halo, `7C` owner RS, `7D` `9:4` link | `12,889.35` | `13,361.73` | `13,266.91` | `585.81 tok/s` | `6.6784 ms` | `98.44 s` | `157.42 s` |
| **Wave 8** | `8A` fused QSA expand, `8E` Top-512 selector, `8G` fused QSA score | `12,991.27` | `13,643.13` | `13,591.00` | `585.13 tok/s` | `6.6862 ms` | `96.54 s` | `155.59 s` |
| **Wave 9** | `9A` variable-M `w9_link`, `10A` strided INT8 QSA, `10D` fused QSA front | `13,344.40` | `13,826.84` | `13,858.60` | `586.04 tok/s` | `6.6758 ms` | `94.86 s` | `153.82 s` |
| **Wave 11B** | `10T` small-tail, `11A` `6144` `3×512`/locked Brook/`expand_tail`, `band32`, UVA RoPE | `13,596.26` | `14,065.32` | `14,322.36` | `585.24 tok/s` | `6.6849 ms` | `92.81 s` | `151.85 s` |
| **Wave 12A** | `0/280` zero-reclaim memory engine (`64 MiB` QSA reuse + `128 MiB` `6144` bucket) + `ids12` | `13,651.55` | `14,213.69` | `14,359.23` | `585.20 tok/s` | `6.6853 ms` | `92.44 s` | `151.48 s` |
| **Wave 12B (`v0.5.0`)** | `tiles12` (`124 REG`, `0 spill`, `W12_GATES=1,0,1,0`, `W12_BANDS=32,32,48,48`) + `gdn_conv_post12` (`80 REG`, `0 spill`) | **`13,718.69`** | **`14,280.90`** | **`14,458.50`** | **`585.95 tok/s`** | **`6.6768 ms`** | **`91.93 s`** | **`150.89 s`** |
| **Cumulative (`W5 → W12B`)** | — | **`+1,111.39 (+8.82%)`** | **`+1,316.40 (+10.15%)`** | **`+1,691.12 (+13.25%)`** | **`+2.79 tok/s (+0.48%)`** | **`-31.89 µs/r`** | **`-9.08 s (-8.99%)`** | **`-9.36 s (-5.84%)`** |

## 2. Wave 12B Exact Prefill Breakdown (3-Tier Median & 7 Exact-Length Groups)

| Group | Wave 12A (`tok/s`) | **Wave 12B (`tok/s`)** | Net Delta | Relative |
|---|---:|---:|---:|---:|
| **21K Tier Median** | `13,521.92` | **`13,586.62`** | `+64.70` | `+0.48%` |
| **84K Tier Median** | `14,167.34` | **`14,234.69`** | `+67.35` | `+0.48%` |
| **113K Tier Median** | `14,182.80` | **`14,288.77`** | `+105.97` | `+0.75%` |
| `21,180` tokens | `13,651.55` | **`13,718.69`** | `+67.14` | `+0.49%` |
| `21,192` tokens | `13,498.26` | **`13,570.05`** | `+71.80` | `+0.53%` |
| `84,257` tokens | `14,213.69` | **`14,280.90`** | `+67.21` | `+0.47%` |
| `84,269` tokens | `14,167.34` | **`14,234.69`** | `+67.35` | `+0.48%` |
| `113,457` tokens | `14,190.59` | **`14,310.84`** | `+120.24` | `+0.85%` |
| `113,485` tokens | `14,359.23` | **`14,458.50`** | `+99.27` | `+0.69%` |
| `113,500` tokens | `14,335.33` | **`14,425.41`** | `+90.09` | `+0.63%` |

## 3. Single-Stream Decode Highlights (`Wave 12B`, `4× V100-SXM2-16GB`)

- **Peak Sustained Single-Request Decode**: **`1,169.28 tok/s`** (`facts-1920`, mean `1,139.58 tok/s`, vs theoretical full-hit ceiling `~1,198 tok/s` at `6.6768 ms/round`)
- **`general/sort`**: **`890.86 tok/s`**
- **`long/code` (4K)**: **`752.12 tok/s`**
- **`general/code`**: **`702.03 tok/s`**
- **38-Request Hard Suite Aggregate**: **`585.95 tok/s`** (`6.6768 ms/round`, `AL = 3.912271`, `34,376 / 34,376` bit-exact)

## 4. Key Engineering Verification Gates (`Waves 11B–12B`)

- **Wave 12A Zero-Reclaim Memory Engine**: Eliminated `65/88` inter-chunk PyTorch allocator/driver memory reclaims → **`0/280`** across full 21K/84K/113K replays (`0` new `cudaMalloc`/`cudaFree`, minimum free driver headroom raised `295 → 405 MiB` without changing the `384 MiB` guard or `288,893` KV tokens). Verified `2,160` blocks / `24,998,051,840` FP32 values `0` bit diff for the `64 MiB` QSA output-buffer reuse.
- **Wave 12A `ids12` C Host Packer**: Single-pass CPython `list[int] → int32` conversion reduced `113,457`-token host staging from `9.27 ms` to **`0.51 ms`** (`18.1×` faster).
- **Wave 12B `tiles12` Volta Prefill MoE**: Bounded 32-bit element indexing compiled both W13 `trim`/`band` kernels at **`124 REG / 8,704 B SMEM / 0 stack / 0 spill`** (0 `LDL`/`STL`) and all five W2 banding kernels (`B16/24/32/48/64`) at **`78 REG / 8,704 B SMEM / 0 spill`**. Verified `196/196` synthetic + `360/360` real-weight runs `0` bit diff.
- **Wave 12B `gdn_conv_post12` Fused GDN Causal Conv1d + Post-Conv Prep**: Single-kernel fusion compiled at **`80 REG / 0 BAR / 0 SMEM / 0 stack / 0 spill`** (`6 CTA/SM`), matching Triton PTX (`ex2.approx.f32`, `div.full`, sign-zero `add(0.f, prod)`). **`2.33×–2.74×` faster** (`-4.55` to `-5.19 ms` per 30 GDN layers, eliminating `1.875 GiB/chunk` of HBM traffic). Verified `24/24` single-GPU + `96/96` 4-GPU + **`3,360 / 3,360`** native live dual-shadow tensor checks `0` bit diff.
