"""Prime full and partial prefill chunks over the serving SSE generator before listen."""
import json
import os
import random
from secrets import token_hex
import time


def prompt():
    words = "north east south west river tree sun sky day night blue green small large cloud stone".split()
    return " ".join(random.Random(8719).choices(words, k=8192 + 4096 + 768))


def _resolve_model_name(args):
    served = getattr(args, "served_model_name", None)
    if isinstance(served, (list, tuple)) and served:
        return served[0]
    if isinstance(served, str) and served:
        return served
    return getattr(args, "model", "default")


def bind(mod):
    original = mod.init_app_state

    async def init_app_state(engine_client, state, args, supported_tasks):
        await original(engine_client, state, args, supported_tasks)
        if os.environ.get("V1002X2_SKIP_RAMP", "0") == "1":
            return
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

        t = time.monotonic()
        request = ChatCompletionRequest(
            model=_resolve_model_name(args),
            messages=[dict(role="user", content=prompt())],
            temperature=0.0,
            max_completion_tokens=64,
            stream=True,
            stream_options={"include_usage": True},
            return_token_ids=True,
            cache_salt="startup-" + token_hex(16),
        )
        stream = await state.openai_serving_chat.create_chat_completion(request)
        events = [s.removeprefix("data: ").strip() async for s in stream]
        assert events[-1] == "[DONE]"
        usage = json.loads(events[-2])["usage"]
        n = usage["prompt_tokens"]
        assert 12288 < n < 14336 and 0 < usage["completion_tokens"] <= 64, usage
        released = await engine_client.reset_prefix_cache()
        assert released
        print(f"[ramp] synthetic={n} prefix_cleared=1 before_listen=1 elapsed_s={time.monotonic()-t:.5f}", flush=True)

    mod.init_app_state = init_app_state
