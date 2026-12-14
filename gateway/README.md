# V1002x2 Unified OpenAI Gateway (`gateway/`)

Lightweight, zero-censorship ASGI front-end (`uvicorn` + `httpx`) for **Qwen4-35B-A3B** served behind `1Cat-vLLM` + `V1002x2` (`Tree7 Top-20 v1.3`).

## What It Provides

1. **Single OpenAI Endpoint (`/v1/chat/completions`, `/v1/responses`, plus transparent passthrough for `/v1/models`, `/v1/completions`, `/health`, `/metrics`, `/tokenize`)**:
   - Bind `1Cat-vLLM` privately on `127.0.0.1:8001` and expose this gateway on `0.0.0.0:8000`.
2. **Official Dual-Mode Qwen4 Sampling Presets** (applied only when caller omits the fields; explicit overrides are always respected):
   - **Thinking ON** (default): `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0` — automatically hits the `Tree7 Stochastic Top-20 v1.3` fast path (`+14.99%` on 60 official thinking samples, `752.46 tok/s`).
   - **Thinking OFF** (`enable_thinking=false` or `reasoning_effort="none"|"off"`): `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`.
3. **Full 6-Tier Effort Normalization (Plain Chat + Tool Calls)**:
   - Accepts `reasoning_effort`, `reasoning.effort`, or `chat_template_kwargs.reasoning_effort` across `off`/`none`, `minimal`/`low`, `medium`, `high`, `xhigh`, `max`, and `persistent`.
   - Normalizes cleanly into `chat_template_kwargs` (`off` / `low` / `high` / `xhigh`) on both text and native `tools` requests without triggering upstream Pydantic schema mismatches.
4. **`reasoning_effort="persistent"` Adaptive De-Anchored Consensus**:
   - Runs an independent second view (`inversion / verification`) and, if answers diverge, a third first-principles view (`2-of-3` majority with exact code preservation — never collapses distinct code blocks by last line).
5. **Pathological Loop Guard & Unified Soft-Close**:
   - `PathologicalLoopBreaker` detects pathological reasoning loops (repeating 32-grams + low 16-gram novelty or short periodic cycles) while allowing arbitrarily long productive reasoning chains (no artificial fixed token cap).
   - Computes `effective_limit = min(caller_budget, CONTEXT - prompt_tokens)` and `reserve = min(1024, max(64, effective_limit // 4))`; when either loop or `effective_limit - reserve` is hit inside `<think>`, closes with `[198, 248069, 198]` (`\n</think>\n`) and seamlessly streams the final answer via `/v1/completions` using the remaining budget.
6. **Zero Content/AST Blocking**:
   - Never parses, filters, rewrites, or blocks user prompts or generated code (`import os`, shell scripts, etc. pass through verbatim).
   - Requests with `tools`, multimodal `image_url`, `response_format`, `logprobs`, or `n > 1` forward directly to upstream (with effort normalization when present).

## Quick Start

```bash
# 1. Start 1Cat-vLLM + V1002x2 engine on loopback :8001
HOST=127.0.0.1 PORT=8001 MODEL_DIR=/path/to/model DRAFT_DIR=/path/to/dflash2 \
  bash scripts/serve_example.sh

# 2. Start Unified Gateway on :8000 (requires uvicorn, httpx, h11)
DAILY_UPSTREAM=http://127.0.0.1:8001 GATEWAY_PORT=8000 \
  bash scripts/serve_gateway.sh
```

### Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `DAILY_UPSTREAM` | `http://127.0.0.1:8001` | Upstream `1Cat-vLLM` base URL |
| `DEFAULT_MODEL` | `Qwen4-35B-A3B-Heretic-NVFP4` | Fallback `model` if omitted by client |
| `GATEWAY_MAX_CONTEXT` | `262144` | Context window used by soft-close boundary |
| `GATEWAY_HOST` | `0.0.0.0` | Listen address for `scripts/serve_gateway.sh` |
| `GATEWAY_PORT` | `8000` | Listen port for `scripts/serve_gateway.sh` |
