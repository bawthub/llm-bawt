"""Drive the real local Messages adapter with a deterministic Ollama stand-in."""
from __future__ import annotations

import json
from copy import deepcopy
from unittest.mock import AsyncMock

import httpx
import pytest

from claude_code_bridge.proxy import sse_frames as sse
from claude_code_bridge.proxy.adapters.local import LocalAdapter


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["repeat", "new_input", "new_result", "steer"])
async def test_local_tool_loop(monkeypatch, mode):
    question = {"type": "text", "text": "How do I use this on my phone?"}
    requests = []

    def model(request):
        assert request.url.path == "/v1/messages"
        sent = json.loads(request.content)
        assert sent["model"] == "granite4:tiny-h-32k"
        assert sent["tools"][0]["name"] == "Skill"
        requests.append(sent["messages"])
        n = len(requests)
        frames = [sse.message_start(f"msg_{n}", sent["model"])]
        if n == 5 and mode != "repeat":
            frames += [sse.text_start(0), sse.text_delta(0, "Open Settings."), sse.block_stop(0)]
            reason = "end_turn"
        else:
            args = {"skill": "bawthub-setup"}
            if mode == "new_input":
                args["page"] = n
            frames += [sse.tool_start(0, f"toolu_{n}", "Skill"),
                       sse.tool_input_delta(0, json.dumps(args)), sse.block_stop(0)]
            reason = "tool_use"
        frames += [sse.message_delta(reason, {"output_tokens": 5}), sse.message_stop()]
        return httpx.Response(200, content=b"".join(frames))

    adapter = LocalAdapter()
    messages = [{"role": "user", "content": "Say hello."}]
    body = {"model": "local/granite4:tiny-h-32k", "messages": messages,
            "tools": [{"name": "Skill", "input_schema": {"type": "object"}}]}
    async with httpx.AsyncClient(transport=httpx.MockTransport(model)) as upstream:
        monkeypatch.setattr(adapter, "http_client", AsyncMock(return_value=upstream))
        for n in range(1, 6):
            before = deepcopy(body)
            raw = b"".join([frame async for frame in adapter.call(body, "granite4:tiny-h-32k")])
            assert body == before  # do not rewrite SDK history or drop user text
            events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith(b"data: ")]
            assert events[0]["message"]["model"] == body["model"]
            assert events[-1]["type"] == "message_stop"
            if n == 5:
                assert events[-2]["delta"]["stop_reason"] == "end_turn"
                assert [e["content_block"]["type"] for e in events if "content_block" in e] == ["text"]
                text = "".join(e["delta"].get("text", "") for e in events if "delta" in e)
                assert text == ("I got stuck repeating a tool and couldn’t finish your request."
                                if mode == "repeat" else "Open Settings.")
                break
            assert events[-2]["delta"]["stop_reason"] == "tool_use"
            call = next(e["content_block"] for e in events if "content_block" in e)
            call["input"] = json.loads(next(e["delta"]["partial_json"] for e in events
                                            if e.get("delta", {}).get("type") == "input_json_delta"))
            result = "Read the setup guide." if n == 1 else "Skill already loaded above; instructions unchanged."
            if mode == "new_result":
                result = f"Read page {n}."
            blocks = [{"type": "tool_result", "tool_use_id": call["id"], "content": result}]
            if n == (4 if mode == "steer" else 1):
                blocks.append(question)
            messages.extend([{"role": "assistant", "content": [call]}, {"role": "user", "content": blocks}])

    assert len(requests) == (4 if mode == "repeat" else 5)
    assert question in requests[4 if mode == "steer" else 1][-1]["content"]
