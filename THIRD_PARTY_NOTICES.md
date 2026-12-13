# Third-Party Notices

`V1002x2` is an independent open-source project licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE)). It is **not** a fork of `1Cat-vLLM` or `vLLM`, and does not redistribute upstream inference engine binaries or model checkpoints.

Certain kernel designs, runtime ABI hooks, and low-level Volta (`sm_70`) patterns interact with or draw inspiration from the following upstream projects:

1. **vLLM** — Apache License 2.0  
   https://github.com/vllm-project/vllm

2. **1Cat-vLLM** — SM70 / Volta inference engine target runtime (`1Cat-vLLM 1.6.1+cu128`) used for runtime integration and baseline benchmarking.

3. **v100-skinny** — MIT License  
   Copyright (c) 2026 v100-skinny contributors  
   Applies to Volta NVFP4 / `sm_70` MoE and head kernel layout conventions referenced in `csrc/moe_sm70/{front.cu,rill.cu}` and `csrc/dflash2_ple/head.cu`.

The unified diffs in `patches/` include context from the target 1Cat-vLLM release. Upstream code remains subject to its original license and notices. The overlay and extracted device code are generated locally from the user’s installation.
