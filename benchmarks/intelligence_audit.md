# V1002x2 — 3-Arm Intelligence & Speed Audit (`Tree7 v2` vs Stock `1Cat-vLLM 1.6.1 K7` vs Stock `M=1`)

All 3 arms ran on the exact same `4× Tesla V100-SXM2-16GB (2+2 NV6)` server, identical prompts and option orders, `temperature=0`, `seed=1963`, `enable_thinking=false`, identical graders. Both baseline arms ran from a clean unpacked SHA-256-verified unmodified `1Cat-vLLM 1.6.1+cu128` wheel.

Because `Wave 2` is **100% bit-exact against `Tree7 v2`** across all 38 requests (`34,376 / 34,376` tokens, `8,777` rounds, `0` differences), these intelligence numbers carry directly to `Tree7 v2 + Wave 2`.

## 1. Intelligence Results (1,035 Paired Questions)

| Benchmark | Stock `1Cat 1.6.1` (`M=1`, No Spec) | Stock `1Cat 1.6.1` (`K7`) | **`V1002x2 Tree7 v2`** | `Tree7 v2` vs Stock `K7` |
|---|---:|---:|---:|---:|
| **GSM8K** (128) | — | `124/128 (96.88%)` | **`124/128 (96.88%)`** | `0.00 pp` (identical) |
| **HumanEval** (164) | — | `154/164 (93.90%)` | **`152/164 (92.68%)`** | `-1.22 pp` (`-2`) |
| **GPQA Diamond** (198) | `145/198 (73.23%)` | `137/198 (69.19%)` | **`139/198 (70.20%)`** | **`+1.01 pp` (`+2`)** |
| **MMLU** (285) | — | `230/285 (80.70%)` | **`229/285 (80.35%)`** | `-0.35 pp` (`-1`) |
| **C-Eval** (260) | — | `201/260 (77.31%)` | **`209/260 (80.38%)`** | **`+3.08 pp` (`+8`)** |
| **Total (1,035)** | *(subset below)* | `846/1035 (81.74%)` | **`853/1035 (82.42%)`** | **`+0.68 pp` (`+7`, `p=0.530`)** |

- Paired exact McNemar test (`Tree7 v2` vs Stock `K7`): **49 wrong→right**, **42 right→wrong**, **`+7` net**, **`p = 0.530`** — **no systematic intelligence degradation**.
- **HumanEval 6 Disagreement Subset vs True `M=1`**: On the 6 problems where `Tree7 v2` and Stock `K7` differed, **`Tree7 v2` matched `M=1` unit-test outcomes `4/6` (exact output tokens `3/6`)**, compared to Stock `K7` matching `M=1` only **`2/6` (exact tokens `1/6`)**.
- **GPQA Diamond Subject Breakdown**:
  - Physics: `72/86` across all 3 arms (`M=1`, Stock `K7`, `Tree7 v2`)
  - Biology: `M=1` `11/19`, **`Tree7 v2` `11/19`**, Stock `K7` `9/19`
  - Chemistry: `M=1` `62/93`, Stock `K7` `56/93`, `Tree7 v2` `56/93` (`M=1` vs `v2` McNemar `p = 0.418`; shared across both `M=8` arms, not introduced by `V1002x2`)

## 2. Decode Speed on the Exact Same 5 Public Benchmarks (`tok/s`)

| Benchmark | Stock `M=1` (No Spec) | Stock `1Cat 1.6.1 K7` | **`V1002x2 Tree7 v2`** | Speedup vs Stock `K7` | Speedup vs `M=1` |
|---|---:|---:|---:|---:|---:|
| **HumanEval** (164) | `101.69` *(6-q subset)* | `496.20` | **`1,000.38`** *(med `1,051.0`)* | **`2.02×`** | **`9.84×`** |
| **GSM8K** (128) | — | `400.47` | **`851.83`** *(med `860.4`)* | **`2.13×`** | — |
| **GPQA Diamond** (198) | `101.76` | `290.88` | **`657.13`** | **`2.26×`** | **`6.46×`** |
| **MMLU** (285) | — | `225.16` | **`487.31`** | **`2.16×`** | — |
| **C-Eval** (260) | — | `248.77` | **`549.51`** | **`2.21×`** | — |

*(Note: `Wave 2` adds a further `+2.0% – +2.5%` on top of `Tree7 v2` across all workloads while preserving 100% bit-exact outputs.)*
