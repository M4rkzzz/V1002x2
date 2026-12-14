"""CPU-only unit tests for the V1002x2 Unified OpenAI Gateway (no GPU or live server required)."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
GATEWAY_DIR = ROOT / "gateway"
if str(GATEWAY_DIR) not in sys.path:
    sys.path.insert(0, str(GATEWAY_DIR))

try:
    import httpx
except ImportError:
    httpx = None

if httpx is not None:
    import gateway as d

RAW = '  ```python\nimport os\nif __name__ == "__main__":\n    print("unchanged")\n```\n'


def sse(items):
    return httpx.Response(200, text="".join("data: " + json.dumps(o) + "\n\n" for o in items) + "data: [DONE]\n\n")


class MockUpstream:
    def __init__(self, answers=(RAW,), tokens=None):
        self.calls = []
        self.answers = iter(answers)
        self.tokens = tokens or [1, 2]

    def __call__(self, req):
        body = json.loads(req.content)
        self.calls.append((req.url.path, body))
        if not body.get("return_token_ids"):
            return httpx.Response(200, json={"unchanged": True})
        if req.url.path == "/v1/completions":
            return sse([{"choices": [dict(text="continued verbatim\n", token_ids=[31], finish_reason="stop")]}])
        return sse([
            dict(
                prompt_token_ids=[12, 248068],
                choices=[dict(token_ids=self.tokens, delta={"reasoning_content": "reasoning"}, finish_reason=None)],
            ),
            dict(choices=[dict(token_ids=[248069, 27], delta=dict(content=next(self.answers)), finish_reason="stop")]),
            dict(choices=[], usage=dict(prompt_tokens=2, completion_tokens=len(self.tokens) + 2)),
        ])


async def send_request(mock, path=None, **kw):
    path = path or d.CHAT
    b = {"input": "independent question"} if path == d.RESP else {"messages": [dict(role="user", content="independent question")]}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=d.Gateway(transport=httpx.MockTransport(mock))),
        base_url="http://mock",
    ) as c:
        r = await c.post(path, json=dict(b, **kw))
        r.raise_for_status()
        if not kw.get("stream"):
            return r.json()
        return [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]


@unittest.skipIf(httpx is None, "httpx not installed")
class UnifiedGatewayTest(unittest.IsolatedAsyncioTestCase):
    def test_defaults(self):
        for data, ix in [
            ({}, 1),
            ({"chat_template_kwargs": {"enable_thinking": False}}, 0),
            ({"reasoning_effort": "off"}, 0),
            ({"reasoning": {"effort": "none"}}, 0),
        ]:
            b, c, thinking = d.configure(data)
            self.assertEqual({k: b[k] for k in d.PRESETS[ix]}, d.PRESETS[ix])
            self.assertEqual(thinking, bool(ix))
        b, c, thinking = d.configure(dict(reasoning_effort="persistent", temperature=0, top_k=1, top_p=0.4, presence_penalty=2))
        self.assertEqual((b["temperature"], b["top_k"], b["top_p"], b["presence_penalty"], c, thinking), (0, 1, 0.4, 2, True, True))

    async def test_protocol(self):
        for path in (d.CHAT, d.RESP):
            a = await send_request(MockUpstream(), path)
            self.assertEqual(
                a["choices"][0]["message"]["content"] if path == d.CHAT else a["output"][0]["content"][0]["text"],
                RAW,
            )
            chunks = await send_request(MockUpstream(), path, stream=True)
            if path == d.CHAT:
                self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), RAW)
                self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
            else:
                self.assertEqual(chunks[-1]["type"], "response.completed")
                self.assertEqual("".join(c["delta"] for c in chunks if c["type"] == "response.output_text.delta"), RAW)
                self.assertEqual([c["sequence_number"] for c in chunks], list(range(len(chunks))))

    async def test_immediate_streaming(self):
        delivered = []

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"delta":{"reasoning":"early"},"prompt_token_ids":[2],"token_ids":[1]}]}\n\n'
                assert delivered == ["early"]
                yield b'data: {"choices":[{"delta":{"content":"final"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'

        async def emit(k, v):
            delivered.append(v)

        async with httpx.AsyncClient(base_url="http://mock", transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=Stream()))) as c:
            await d.generate(c, dict(model=d.MODEL, messages=[]), 0, emit)
        self.assertEqual(delivered, ["early", "final"])

    async def test_consensus(self):
        for answers, chosen in [
            (["reasoning\nAnswer: **42**", "42"], 0),
            (["A", "B", "B"], 1),
            (["A", "B", "C"], 0),
            (["A", "B", "A"], 0),
        ]:
            m = MockUpstream(answers)
            a = await send_request(m, d.RESP, reasoning={"effort": "persistent"})
            self.assertEqual(len(m.calls), len(answers))
            self.assertEqual(a["output"][0]["content"][0]["text"], answers[chosen])
            for _, b in m.calls:
                self.assertEqual([x["content"] for x in b["messages"] if x["role"] != "system"], ["independent question"])
        m = MockUpstream([RAW, RAW])
        a = await send_request(m, reasoning_effort="persistent", stream=True)
        self.assertEqual(len(m.calls), 2)
        self.assertEqual(a[-2]["choices"][0]["delta"]["content"], RAW)

    def test_loop_breaker(self):
        det = d.PathologicalLoopBreaker()
        self.assertFalse(any(det.push(i) for i in range(10000)))
        det = d.PathologicalLoopBreaker()
        self.assertTrue(any(det.push(3) for _ in range(1536)))

    async def test_limits_and_soft_close(self):
        for budget, tokens in [(256, list(range(192))), (512, list(range(384))), (8192, list(range(7168))), (None, [7] * 1536)]:
            m = MockUpstream(tokens=tokens)
            a = await send_request(m, max_tokens=budget, temperature=0.32)
            x = m.calls[1][1]
            self.assertEqual(x["prompt"], [12, 248068] + tokens + d.SUFFIX)
            self.assertEqual(x["max_tokens"], budget - len(tokens) if budget else d.CONTEXT - len(x["prompt"]))
            self.assertEqual(x["temperature"], 0.32)
            self.assertEqual(a["choices"][0]["message"]["content"], "continued verbatim\n")
        self.assertEqual(d.boundary(8192, 262144 - 256), (256, 192))
        for ids in ([1, 248069], list(range(70000))):
            m = MockUpstream(tokens=ids)
            await send_request(m)
            self.assertEqual(len(m.calls), 1)

    async def test_passthrough_routes(self):
        def handle(req):
            self.assertEqual(req.url.query, b"x=abc%2F1")
            self.assertEqual(req.content, raw)
            return httpx.Response(202, content=b"unchanged", headers={"x-test": "a"})

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=d.Gateway(httpx.MockTransport(handle))),
            base_url="http://mock",
        ) as c:
            for path in ("/health", "/metrics", "/v1/models", "/v1/completions", "/tokenize", "/detokenize", "/arbitrary/path", d.CHAT, d.RESP):
                for raw in (b'{"tools":[{}]}', b'{"messages":[{"content":[{"type":"image_url"}]}]}'):
                    r = await c.post(path + "?x=abc%2F1", content=raw)
                    self.assertEqual((r.status_code, r.content, r.headers["x-test"]), (202, b"unchanged", "a"))

    async def test_thinking_off(self):
        m = MockUpstream()
        await send_request(m, reasoning_effort="none", top_k=5)
        self.assertEqual(m.calls[0][1]["top_k"], 5)
        self.assertEqual(m.calls[0][1]["presence_penalty"], 1.5)

    async def test_effort_matrix(self):
        m = MockUpstream(["42", "42"])
        await send_request(m, chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "persistent"})
        self.assertEqual(len(m.calls), 2)
        self.assertEqual(m.calls[0][1]["chat_template_kwargs"], {"enable_thinking": True, "reasoning_effort": "xhigh"})
        self.assertNotIn("reasoning_effort", m.calls[0][1])

        seen = []

        def handle(req):
            seen.append(json.loads(req.content))
            return httpx.Response(200, json={"ok": True})

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=d.Gateway(httpx.MockTransport(handle))),
            base_url="http://mock",
        ) as c:
            await c.post(d.CHAT, json={"tools": [{}], "messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "persistent"}})
            await c.post(d.CHAT, json={"tools": [{}], "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "medium"})
            await c.post(d.CHAT, json={"tools": [{}], "messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"})
        self.assertEqual(seen[0]["chat_template_kwargs"], {"enable_thinking": True, "reasoning_effort": "xhigh"})
        self.assertEqual(seen[1]["chat_template_kwargs"], {"enable_thinking": True, "reasoning_effort": "high"})
        self.assertEqual(seen[2]["chat_template_kwargs"], {"enable_thinking": False, "reasoning_effort": "off"})
        self.assertEqual(seen[2]["presence_penalty"], 1.5)
        for s in seen:
            self.assertNotIn("reasoning_effort", s)


if __name__ == "__main__":
    unittest.main()
