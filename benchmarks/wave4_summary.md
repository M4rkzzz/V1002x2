# Wave 4 · 4 × Tesla V100-SXM2 · TP4

Wave 4 kept the FP16 CandidateSelector lookup on each NV6 pair. The lookup fell from 38.72 to 3.81 µs; all 8,777 replay frames matched. The target head still uses the INT8 screen: the experimental NVFP4 replacement did not pass certification.

Historical measurements on the reference deployment, not a new benchmark of the public installer. Deployment identifiers and private paths omitted.

## 全量回放

| 项目 | Wave 3 | Wave 4 | 变化 |
|---|---:|---:|---:|
| 综合 decode (tok/s) | 573.73 | 578.24 | +0.787% |
| 每轮 (ms) | 6.81904 | 6.76580 | -0.781% |
| 解码时间 (s) | 59.8507 | 59.3834 | -0.781% |
| 首词合计 (s) | 102.6025 | 101.2828 | -1.286% |
| 38 请求墙钟和 (s) | 162.8096 | 160.8640 | -1.195% |
| 轮数 | 8,777 | 8,777 | +0.000% |
| 有效 AL | 3.912271 | 3.912271 | +0.000% |
| KV 容量 | 288,893 | 288,893 | +0.000% |
| 21K FP16 prefill (tok/s) | 12,378.76 | 12,476.97 | +0.793% |
| 84K FP16 prefill (tok/s) | 12,810.12 | 12,893.11 | +0.648% |
| 113K FP16 prefill (tok/s) | 12,676.72 | 12,713.53 | +0.290% |

原始请求及逐 token SHA256、验收计数 38/38 一致，34,376 个输出中 34,338 个计时。每任务 AL 不变。只用热启动进程，全卡每卡至少 5 个 Directly load，零冷编译。

### 7 组 FP16 prefill 中位数 (tok/s)

| 输入长度 | Wave 3 | Wave 4 | 变化 |
|---|---:|---:|---:|
| 21180 | 12,448.10 | 12,598.10 | +1.205% |
| 21192 | 12,354.68 | 12,436.36 | +0.661% |
| 84257 | 12,818.46 | 12,915.55 | +0.757% |
| 84269 | 12,810.12 | 12,893.11 | +0.648% |
| 113457 | 12,676.72 | 12,713.53 | +0.290% |
| 113485 | 12,596.95 | 12,688.98 | +0.731% |
| 113500 | 12,697.64 | 12,774.14 | +0.602% |

### 分任务 decode (tok/s)

| 任务 | Wave 3 | Wave 4 | 变化 |
|---|---:|---:|---:|
| equal_source/source-0 | 471.39 | 471.74 | +0.074% |
| equal_source/source-1 | 481.78 | 481.63 | -0.029% |
| equal_source/source-2 | 482.01 | 482.41 | +0.084% |
| facts/arithmetic | 949.97 | 983.13 | +3.491% |
| facts/facts-1920 | 1,094.92 | 1,123.39 | +2.600% |
| facts/facts-480 | 938.07 | 959.38 | +2.272% |
| fresh/facts-1920-0 | 1,008.57 | 1,040.39 | +3.156% |
| fresh/facts-1920-1 | 1,056.82 | 1,088.43 | +2.991% |
| fresh/facts-1920-2 | 1,059.65 | 1,092.00 | +3.052% |
| fresh/facts-1920-3 | 1,056.77 | 1,088.91 | +3.042% |
| fresh/facts-480-0 | 934.98 | 936.18 | +0.129% |
| fresh/facts-480-1 | 796.25 | 811.50 | +1.916% |
| fresh/facts-480-2 | 857.34 | 887.78 | +3.550% |
| fresh/facts-480-3 | 856.92 | 882.28 | +2.958% |
| general/code | 686.60 | 694.75 | +1.187% |
| general/design-cn | 519.84 | 525.17 | +1.026% |
| general/explain | 538.08 | 542.78 | +0.872% |
| general/reasoning | 489.29 | 494.13 | +0.988% |
| general/sort | 871.42 | 882.00 | +1.214% |
| long/code | 737.20 | 741.61 | +0.598% |
| long/design-cn | 531.95 | 535.77 | +0.720% |
| long/explain | 520.95 | 524.47 | +0.676% |
| long/reasoning | 501.56 | 504.70 | +0.628% |
| long/source-analysis | 489.38 | 491.56 | +0.446% |
| long/source-code | 565.14 | 568.35 | +0.568% |
