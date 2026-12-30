"""The door a workspace turn calls BawtHub through (TASK-4939)."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from claude_code_bridge.workspace_door import TOKEN_HEADER, Door, Opening

UPSTREAM = "http://gateway.test/claude-oauth/account/2"


class Upstream(httpx.AsyncBaseTransport):
    """Records what gets through, and can hold a stream open."""

    def __init__(self) -> None:
        self.seen: list[httpx.Request] = []
        self.hold = False
        self.closed = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.seen.append(request)
        upstream = self

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"data: 1\n\n"
                if upstream.hold:
                    await asyncio.sleep(3600)

            async def aclose(self) -> None:
                upstream.closed.set()

        return httpx.Response(200, headers={"content-type": "text/event-stream", "set-cookie": "a=b"}, stream=Body())


def at_the_door(check, openings=None):
    """Run ``check(client, token, upstream, end_turn)`` against a real listening door."""
    openings = openings or {"model": Opening(UPSTREAM, frozenset({("POST", "v1/messages")}),
                                             {"X-LLM-Bawt-Bot-ID": "ada"})}

    async def run():
        upstream = Upstream()
        door = Door(httpx.AsyncClient(transport=upstream))
        port = await door.start("127.0.0.1", 0)
        turn = door.grant(openings)
        token = turn.__enter__()
        ended = False

        def end_turn():
            nonlocal ended
            ended = True
            turn.__exit__(None, None, None)

        try:
            async with asyncio.timeout(20), httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                return await check(client, token, upstream, end_turn)
        finally:
            if not ended:
                end_turn()
            await door.close()

    return asyncio.run(run())


def test_the_turns_own_call_goes_through_with_its_own_identity():
    async def check(client, token, upstream, _):
        answer = await client.post("/model/v1/messages?beta=true", content=b"{}", headers={
            TOKEN_HEADER: token, "Authorization": "Bearer mine", "x-api-key": "k", "Cookie": "c=1",
            "ChatGPT-Account-Id": "other", "X-LLM-Bawt-Bot-ID": "someone-else",
            "X-LLM-Bawt-Access-Path": "anthropic-api-9", "anthropic-beta": "kept"})
        return answer, upstream.seen[0]

    answer, sent = at_the_door(check)
    assert answer.status_code == 200 and answer.text == "data: 1\n\n" and "set-cookie" not in answer.headers
    assert str(sent.url) == f"{UPSTREAM}/v1/messages?beta=true"
    assert sent.headers["x-llm-bawt-bot-id"] == "ada" and sent.headers["anthropic-beta"] == "kept"
    for name in ("authorization", "x-api-key", "cookie", "chatgpt-account-id", "x-llm-bawt-access-path", TOKEN_HEADER):
        assert name not in sent.headers


@pytest.mark.parametrize(("method", "path"), [
    ("GET", "/model/v1/messages"),
    ("POST", "/model/v1/files"),
    ("POST", "/healthz"),
    ("POST", "/browser/run/mcp"),
    ("POST", "/claude-oauth/v1/messages"),
    ("POST", "/model/../claude-oauth/v1/messages"),
    ("POST", "/model/%2e%2e/%2e%2e/v1/messages"),
    ("POST", "/model//v1/messages"),
])
def test_everything_else_is_refused(method, path):
    async def check(client, token, upstream, _):
        answer = await client.request(method, path, headers={TOKEN_HEADER: token})
        return answer.status_code, upstream.seen

    assert at_the_door(check) == (403, [])


def test_no_token_and_a_made_up_token_are_refused():
    async def check(client, _token, upstream, _):
        codes = [(await client.post("/model/v1/messages", headers=headers)).status_code
                 for headers in ({}, {TOKEN_HEADER: "guess"}, {"Authorization": "Bearer a.b."})]
        return codes, upstream.seen

    assert at_the_door(check) == ([401, 401, 401], [])


def test_a_codex_login_carries_the_token():
    async def check(client, token, upstream, _):
        answer = await client.post("/model/v1/messages", headers={"Authorization": f"Bearer aa.bb.{token}"})
        return answer.status_code

    assert at_the_door(check) == 200


def test_only_the_turns_models_are_allowed():
    openings = {"model": Opening("http://proxy.test", frozenset({("POST", "v1/messages")}),
                                 models=frozenset({"openrouter/kind"}))}

    async def check(client, token, upstream, _):
        bodies = [json.dumps({"model": "openrouter/kind"}), json.dumps({"model": "chatgpt/other"}), "[]", "no json",
                  '{"model": "openrouter/kind", "model": "chatgpt/other"}']
        return [(await client.post("/model/v1/messages", content=body, headers={TOKEN_HEADER: token})).status_code
                for body in bodies]

    assert at_the_door(check, openings) == [200, 403, 403, 403, 403]


def test_the_end_of_the_turn_ends_its_token_and_its_open_calls():
    async def check(client, token, upstream, end_turn):
        upstream.hold = True
        async with client.stream("POST", "/model/v1/messages", headers={TOKEN_HEADER: token}) as answer:
            chunks = answer.aiter_raw()
            await anext(chunks)
            end_turn()
            with pytest.raises(httpx.HTTPError):
                await anext(chunks)
        await upstream.closed.wait()
        return (await client.post("/model/v1/messages", headers={TOKEN_HEADER: token})).status_code

    assert at_the_door(check) == 401


def test_a_caller_who_leaves_stops_the_call():
    async def check(client, token, upstream, _):
        upstream.hold = True
        async with client.stream("POST", "/model/v1/messages", headers={TOKEN_HEADER: token}) as answer:
            await anext(answer.aiter_raw())
        await upstream.closed.wait()
        return True

    assert at_the_door(check)


def test_a_login_that_changes_during_the_turn_is_read_for_each_call():
    logins = iter(["one", "two"])

    async def login():
        return {"Authorization": f"Bearer {next(logins)}"}

    async def check(client, token, upstream, _):
        for _n in range(2):
            await client.post("/codex/responses", headers={TOKEN_HEADER: token})
        return [request.headers["authorization"] for request in upstream.seen]

    openings = {"codex": Opening("https://models.test/codex", frozenset({("POST", "responses")}), login)}
    assert at_the_door(check, openings) == ["Bearer one", "Bearer two"]
