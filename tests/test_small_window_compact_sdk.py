"""Opt-in installed-CLI probe: when a 32k local model's chat compacts (TASK-4633).

The bridge relies on undocumented CLI behaviour: the fixed 13,000-token margin,
the padded window it is told, and the blocking-limit override. This fails when
a CLI upgrade changes any of them. Same isolated fixture as the prompt-pin probe
(``make test-sdk-probe``): fake localhost model, no credentials or provider traffic.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from claude_agent_sdk import ClaudeSDKClient, ResultMessage
from claude_code_bridge.context_env import compact_window_env, proxy_context_window_env
from claude_code_bridge.send_stream import ClaudeStreamMixin
from tests.test_system_prompt_pin_sdk import bridge_options, wire

pytestmark = [pytest.mark.integration, pytest.mark.sdk_probe, pytest.mark.skipif(
    os.environ.get("RUN_SYSTEM_PROMPT_PIN_SDK_PROBE") != "1", reason="opt-in isolated CLI probe",
)]

MODEL = "local/small:3b-32k"
WINDOW = 32_768
SUMMARY = "<summary>They talked about the weather.</summary>"


def chat(tmp_path, reported: list[int], reply: str) -> tuple[list[int], list[dict]]:
    """Run one message per reported prompt size; compaction calls per message, and the CLI's gauges."""
    compactions: list[int] = []
    gauges: list[dict] = []
    app = FastAPI()

    @app.post("/v1/messages")
    async def respond(request: Request):
        last = json.dumps((await request.json())["messages"][-1])
        turn = len(compactions) - 1
        summarizing = "<summary>" in last
        if summarizing:
            compactions[turn] += 1
        tokens = 100 if summarizing else reported[turn]
        body = wire(MODEL, SUMMARY if summarizing else reply)
        return StreamingResponse(
            iter([body.replace('"input_tokens": 10', f'"input_tokens": {tokens}')]),
            media_type="text/event-stream")

    @app.post("/v1/messages/count_tokens")
    async def count(_request: Request):
        return {"input_tokens": 100}

    async def run():
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    task.result()
                await asyncio.sleep(.01)
            session_id = None
            for number, _tokens in enumerate(reported):
                compactions.append(0)
                options, _home = bridge_options(
                    tmp_path, f"http://127.0.0.1:{sock.getsockname()[1]}", "Persona.", session_id)
                options.model = MODEL
                options.env.update(proxy_context_window_env(WINDOW), **compact_window_env(200_000))
                content, done = ClaudeStreamMixin._make_prompt_input(f"message {number}")
                client = ClaudeSDKClient(options=options)
                result = None
                try:
                    await client.connect(prompt=content)
                    async for item in client.receive_response():
                        if isinstance(item, ResultMessage):
                            result = item
                    gauges.append(await client.get_context_usage())
                finally:
                    done.set()
                    await client.disconnect()
                assert result is not None and not result.is_error, result
                session_id = result.session_id
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=5)
            sock.close()

    asyncio.run(asyncio.wait_for(run(), timeout=180))
    return compactions, gauges


def test_six_short_messages_do_not_compact(tmp_path):
    sizes = [15_350, 16_100, 16_900, 17_700, 18_500, 19_300, 20_100]
    compactions, gauges = chat(tmp_path, sizes, "A short reply.")
    assert compactions == [0] * len(sizes)
    assert gauges[0]["autoCompactThreshold"] == 22_937


def test_a_long_chat_compacts_before_the_real_limit(tmp_path):
    # The fourth message is past the 25,672 stop. Without the blocking-limit
    # override the CLI sends it, since the padded window has room, and only the
    # fifth compacts.
    compactions, _ = chat(
        tmp_path, [15_350, 16_500, 20_000, 22_700, 16_000], "Several words in a reply. " * 700)
    assert compactions == [0, 0, 0, 1, 0]
