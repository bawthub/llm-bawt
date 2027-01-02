"""TASK-4898: a turn's shell can't spend on a model account the turn wasn't given.

Raw requests go to the port the proxy really listens on, as a bot's shell would send them.
"""
import asyncio
from types import SimpleNamespace

import httpx
import pytest
from claude_agent_sdk import ClaudeAgentOptions

from agent_bridge.chat_command import ChatSendCommand
from claude_code_bridge.proxy import claude_oauth, routes
from claude_code_bridge.proxy.app import ProxyServer
from claude_code_bridge.proxy.request_context import ACCESS_PATH_HEADER, BOT_HEADER
from claude_code_bridge.send_attempt import SendAttempt
from claude_code_bridge.workspace_turn import openings_for
from tests.claude_bridge_parts import proxy_runs

ACCOUNT_2 = "/claude-oauth/account/2"
MESSAGES = "/v1/messages"


@pytest.fixture
def paid(monkeypatch):
    """Which account each request that got through was charged to."""
    charged = []

    async def native(request, path, credential):
        charged.append(vars(credential))
        return claude_oauth.JSONResponse({"path": path})

    async def answer(adapter, body, model, *, context, **_):
        charged.append((context.provider, context.access_path, context.bot_id))
        yield b"event: message_stop\ndata: {}\n\n"

    monkeypatch.setattr(claude_oauth, "_forward", native)
    monkeypatch.setattr(routes, "lookup", lambda provider: object())
    monkeypatch.setattr(routes, "_proxy_iter", answer)
    return charged


def turn(proxy, route="", *, model="claude-test", headers="", **env):
    return ClaudeAgentOptions(model=model, env={
        "ANTHROPIC_BASE_URL": f"{proxy.base_url}{route}",
        **({"ANTHROPIC_CUSTOM_HEADERS": headers} if headers else {}), **env,
    })


def serve(check):
    async def run():
        proxy = ProxyServer()
        await proxy.start()
        try:
            async with httpx.AsyncClient(trust_env=False) as client:
                async def call(url, model="claude-test", **headers):
                    answer = await client.post(url, json={"model": model, "stream": True}, headers=headers)
                    return answer.status_code
                await check(proxy, call)
        finally:
            await proxy.stop()
    asyncio.run(asyncio.wait_for(run(), 30))


@pytest.mark.parametrize("path", [
    "/claude-oauth", ACCOUNT_2, "/anthropic-api/1", "/anthropic-api/2", "",
])
def test_an_account_cannot_be_used_without_a_pass(paid, path):
    async def check(proxy, call):
        assert await call(f"{proxy.base_url}{path}{MESSAGES}", "openrouter/some-model") == 403
    serve(check)
    assert paid == []


def test_a_turn_reaches_its_own_account_only_while_it_runs(paid):
    async def check(proxy, call):
        with proxy.passes.turn(turn(proxy, ACCOUNT_2), proxy.base_url) as options:
            own = options.env["ANTHROPIC_BASE_URL"]
            assert await call(f"{own}{MESSAGES}?beta=true") == 200
            assert await call(f"{own}{MESSAGES}/count_tokens") == 200
            pass_url = own.removesuffix(ACCOUNT_2)
            for other in ("/claude-oauth", "/claude-oauth/account/3", "/anthropic-api/1", "",
                          f"{ACCOUNT_2}/../3", f"{ACCOUNT_2}%2F..%2F3"):
                assert await call(f"{pass_url}{other}{MESSAGES}", "openrouter/some-model") == 403, other
        assert await call(f"{own}{MESSAGES}") == 403
    serve(check)
    assert paid == [{"_which": {"account": 2}}] * 2


def test_a_model_by_name_stays_on_the_turns_providers_and_key(paid):
    async def check(proxy, call):
        given = turn(proxy, model="openrouter/main", CLAUDE_CODE_SUBAGENT_MODEL="zai/helper",
                     headers=f"{BOT_HEADER}: alpha\n{ACCESS_PATH_HEADER}: openrouter-chat-2")
        with proxy.passes.turn(given, proxy.base_url) as options:
            own = f"{options.env['ANTHROPIC_BASE_URL']}{MESSAGES}"
            other_key = {ACCESS_PATH_HEADER: "openrouter-chat-3", BOT_HEADER: "beta"}
            assert await call(own, "openrouter/main", **other_key) == 200
            assert await call(own, "zai/helper") == 200
            assert await call(own, "xai/other") == 403
    serve(check)
    assert paid == [("openrouter", "openrouter-chat-2", "alpha"), ("zai", "openrouter-chat-2", "alpha")]


def test_answer_only_turn_withholds_tools_without_affecting_workspace_turn(paid, monkeypatch):
    received = []

    async def answer(adapter, body, model, **_):
        received.append(body)
        yield b"event: message_stop\ndata: {}\n\n"

    monkeypatch.setattr(routes, "_proxy_iter", answer)

    async def check(proxy, call):
        async with httpx.AsyncClient(trust_env=False) as client:
            for answer_only in (True, False):
                with proxy.passes.turn(turn(proxy, model="local/test"), proxy.base_url,
                                       local_answer_only=answer_only) as options:
                    url = f"{options.env['ANTHROPIC_BASE_URL']}{MESSAGES}"
                    reply = await client.post(url, json={"model": "local/test", "stream": True,
                        "tools": [{"name": "Read", "input_schema": {"type": "object"}}],
                        "tool_choice": {"type": "auto"}})
                    assert reply.status_code == 200
                    assert ("tools" in received[-1]) is not answer_only
                    assert ("tool_choice" in received[-1]) is not answer_only
    serve(check)


def test_a_workspace_turn_goes_through_the_door_with_its_pass():
    async def check(proxy, call):
        with proxy.passes.turn(turn(proxy, ACCOUNT_2), proxy.base_url) as options:
            assert openings_for(options)["model"].upstream == options.env["ANTHROPIC_BASE_URL"]
            assert openings_for(options)["model"].models is None
    serve(check)


def test_a_login_that_skips_the_proxy_is_left_alone():
    async def check(proxy, call):
        options = ClaudeAgentOptions(env={"ANTHROPIC_API_KEY": "own"})
        with proxy.passes.turn(options, proxy.base_url) as given:
            assert given is options
    serve(check)


def attempt(proxy, options, workspace=None):
    runs = proxy_runs()
    runs.connect(proxy.base_url, cancel=print, clear_cancel=print, passes=proxy.passes)
    made = SendAttempt.__new__(SendAttempt)
    made.bridge = SimpleNamespace(proxy=runs, workspace=workspace)
    made.options = options
    made.req = ChatSendCommand(session_key="test:user", message="hello", request_id="request")
    return made


def test_an_attempt_opens_its_pass_and_a_failed_start_leaves_none(paid):
    class Broken:
        async def ready(self):
            pass

        def turn(self, options, key, copy):
            raise RuntimeError("no workspace")

    async def check(proxy, call):
        made = attempt(proxy, turn(proxy, ACCOUNT_2))
        await made._open_access(None, None)
        assert await call(f"{made.options.env['ANTHROPIC_BASE_URL']}{MESSAGES}") == 200
        made._access.close()
        assert proxy.passes._passes == {}
        with pytest.raises(RuntimeError, match="no workspace"):
            await attempt(proxy, turn(proxy, ACCOUNT_2), Broken())._open_access("key", None)
        assert proxy.passes._passes == {}
    serve(check)
