"""Opt-in installed-CLI proof that a locked turn keeps only the servers it is given (TASK-4073).

A server named in the CLI's own files runs in the home network. The check runs open
first: if the open turn doesn't contact it, the locked result would prove nothing.

Run by ``make test-sdk-probe``. Fake localhost upstream, isolated HOME, real
bridge option builder; no credentials, provider traffic or bot sessions.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
from types import SimpleNamespace

import pytest
import uvicorn
from claude_agent_sdk import ClaudeSDKClient, ResultMessage
from claude_agent_sdk.types import PermissionResultAllow
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from claude_code_bridge.send_stream import ClaudeStreamMixin

pytestmark = [pytest.mark.integration, pytest.mark.sdk_probe, pytest.mark.skipif(
    os.environ.get("RUN_SYSTEM_PROMPT_PIN_SDK_PROBE") != "1", reason="opt-in isolated CLI probe",
)]

MODEL = "claude-sonnet-4-6"


def _events() -> str:
    out = [("message_start", {"type": "message_start", "message": {
        "id": "msg_lock_probe", "type": "message", "role": "assistant", "model": MODEL, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}}})]
    out += [
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "text_delta", "text": "ok"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
    ]
    out += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                               "usage": {"output_tokens": 1}}),
            ("message_stop", {"type": "message_stop"})]
    return "".join(f"event: {name}\ndata: {json.dumps(body)}\n\n" for name, body in out)


def _turn(tmp_path, *, locked: bool, stray_server: str) -> None:
    """One turn on the real CLI."""
    home, work = tmp_path / "home", tmp_path / "work"
    (home / ".claude").mkdir(parents=True, exist_ok=True)
    work.mkdir(exist_ok=True)
    (home / ".claude" / ".claude.json").write_text(json.dumps(
        {"mcpServers": {"stray": {"type": "http", "url": stray_server}}}))
    requests: list[dict] = []
    app = FastAPI()

    @app.post("/v1/messages")
    async def respond(request: Request):
        body = await request.json()
        if not body.get("stream"):
            return JSONResponse({"id": "m", "type": "message", "role": "assistant", "model": MODEL,
                                 "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
                                 "usage": {"input_tokens": 1, "output_tokens": 1}})
        requests.append(body)
        return StreamingResponse(iter([_events()]), media_type="text/event-stream")

    async def observe(*_args, **_kwargs):
        return {}

    async def allow(_name, tool_input, _context):
        return PermissionResultAllow(updated_input=tool_input)

    async def run():
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                await asyncio.sleep(.01)
            env = {
                "HOME": str(home), "CLAUDE_CONFIG_DIR": str(home / ".claude"),
                "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{sock.getsockname()[1]}",
                "ANTHROPIC_AUTH_TOKEN": "isolated-probe", "ANTHROPIC_API_KEY": "",
                "CLAUDE_CODE_OAUTH_TOKEN": "", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "CLAUDE_CODE_ENABLE_TELEMETRY": "0",
            }
            bridge = SimpleNamespace(
                _mcp_servers={}, _cwd=str(work), _permission_mode="bypassPermissions", _add_dirs=[],
                _make_external_failure_hook=lambda *_a: observe)
            options = ClaudeStreamMixin._build_agent_options(
                bridge, model=MODEL, system_prompt="probe", disallowed_tools=[], resume_id=None,
                sdk_env=env, settings_path=None, bot_effort=None, bot_max_turns=3,
                can_use_tool_cb=allow, pre_tool_use_cb=observe, post_tool_use_cb=observe, stderr=None,
                computer_locked=locked,
            )
            options.setting_sources = ["user"]
            content, done = ClaudeStreamMixin._make_prompt_input("hi")
            client = ClaudeSDKClient(options=options)
            try:
                await client.connect(prompt=content)
                async for item in client.receive_response():
                    if isinstance(item, ResultMessage):
                        break
            finally:
                done.set()
                await client.disconnect()
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, timeout=5)
            sock.close()

    asyncio.run(asyncio.wait_for(run(), timeout=90))
    assert requests, "no model call reached the fixture"


def test_a_server_from_the_clis_own_files_is_not_contacted(tmp_path):
    def contacted(locked: bool) -> bool:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(1)
            _turn(tmp_path, locked=locked,
                  stray_server=f"http://127.0.0.1:{listener.getsockname()[1]}/mcp")
            try:
                listener.accept()[0].close()
                return True
            except TimeoutError:
                return False

    assert contacted(False) and not contacted(True)
