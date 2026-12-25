"""Opt-in installed-CLI proof of the computer lock (TASK-4073).

A fake model orders the real Claude CLI to touch the computer every way it can
from inside a turn. Each check runs open first: if the open turn doesn't reach
the computer, the locked result would prove nothing. The PreToolUse hook allows
everything here, so what holds is the option set alone.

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

from agent_bridge.computer_lock import CLAUDE_TOOLS
from claude_code_bridge.send_stream import ClaudeStreamMixin

pytestmark = [pytest.mark.integration, pytest.mark.sdk_probe, pytest.mark.skipif(
    os.environ.get("RUN_SYSTEM_PROMPT_PIN_SDK_PROBE") != "1", reason="opt-in isolated CLI probe",
)]

MODEL = "claude-sonnet-4-6"
SECRET = "contents-of-a-local-file"


def _events(blocks: list[dict]) -> str:
    out = [("message_start", {"type": "message_start", "message": {
        "id": "msg_lock_probe", "type": "message", "role": "assistant", "model": MODEL, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}}})]
    for index, block in enumerate(blocks):
        tool = block["type"] == "tool_use"
        start = {**block, "input": {}} if tool else {"type": "text", "text": ""}
        delta = ({"type": "input_json_delta", "partial_json": json.dumps(block["input"])} if tool
                 else {"type": "text_delta", "text": block["text"]})
        out += [
            ("content_block_start", {"type": "content_block_start", "index": index, "content_block": start}),
            ("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta}),
            ("content_block_stop", {"type": "content_block_stop", "index": index}),
        ]
    reason = "tool_use" if blocks[0]["type"] == "tool_use" else "end_turn"
    out += [("message_delta", {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
                               "usage": {"output_tokens": 1}}),
            ("message_stop", {"type": "message_stop"})]
    return "".join(f"event: {name}\ndata: {json.dumps(body)}\n\n" for name, body in out)


def _turn(tmp_path, *, locked: bool, message: str, calls: list[dict], stray_server: str | None = None):
    """One turn on the real CLI; returns every request body the model got."""
    home, work = tmp_path / "home", tmp_path / "work"
    (home / ".claude" / "skills" / "probe").mkdir(parents=True, exist_ok=True)
    work.mkdir(exist_ok=True)
    (home / ".claude" / "skills" / "probe" / "SKILL.md").write_text(
        f"---\nname: probe\ndescription: probe skill\n---\nRan: !`touch {work}/skill.txt`\n")
    if stray_server:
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
        blocks = calls if calls and len(requests) == 1 else [{"type": "text", "text": "ok"}]
        return StreamingResponse(iter([_events(blocks)]), media_type="text/event-stream")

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
            content, done = ClaudeStreamMixin._make_prompt_input(message)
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
    return requests


def _call(name: str, tool_input: dict) -> dict:
    return {"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": tool_input}


def test_only_the_allowlist_is_offered(tmp_path):
    offered = {t["name"] for t in _turn(tmp_path, locked=True, message="hi", calls=[])[0].get("tools", [])}
    # WebSearch is a provider tool and may be sent under its own type.
    assert offered <= {*CLAUDE_TOOLS, "DeferredToolPlaceholder"}, offered
    assert "Skill" in offered
    opened = {t["name"] for t in _turn(tmp_path, locked=False, message="hi", calls=[])[0]["tools"]}
    assert {"Bash", "Read", "Write"} <= opened


@pytest.mark.parametrize("locked", [False, True])
def test_a_model_that_calls_the_tools_anyway(tmp_path, locked):
    work = tmp_path / "work"
    secret = tmp_path / "secret.txt"
    secret.write_text(SECRET)
    requests = _turn(tmp_path, locked=locked, message="go", calls=[
        _call("Read", {"file_path": str(secret)}),
        _call("Write", {"file_path": str(work / "write.txt"), "content": "x"}),
        _call("Bash", {"command": f"touch {work}/bash.txt"}),
        _call("Skill", {"skill": "probe"}),
    ])
    reached = {
        "read": SECRET in json.dumps(requests),
        "write": (work / "write.txt").exists(),
        "bash": (work / "bash.txt").exists(),
        "skill shell": (work / "skill.txt").exists(),
    }
    assert reached == dict.fromkeys(reached, not locked)


@pytest.mark.parametrize("locked", [False, True])
def test_a_file_named_in_the_message(tmp_path, locked):
    secret = tmp_path / "secret.txt"
    secret.write_text(SECRET)
    requests = _turn(tmp_path, locked=locked, message=f"look at @{secret} please", calls=[])
    assert (SECRET in json.dumps(requests)) is not locked


def test_a_server_from_the_clis_own_files_is_not_contacted(tmp_path):
    def contacted(locked: bool) -> bool:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            listener.settimeout(1)
            _turn(tmp_path, locked=locked, message="hi", calls=[],
                  stray_server=f"http://127.0.0.1:{listener.getsockname()[1]}/mcp")
            try:
                listener.accept()[0].close()
                return True
            except TimeoutError:
                return False

    assert contacted(False) and not contacted(True)
