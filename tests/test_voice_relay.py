"""TASK-4247: the small tool set outside voice assistants connect to."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.api_auth import mcp_oauth
from llm_bawt.api_auth.mcp_oauth import OAuthCaller
from llm_bawt.bot_access import BotAccessError
from llm_bawt.bot_tags.vocabulary import BehaviorTag
from llm_bawt.mcp_server import voice_relay as vr
from llm_bawt.mcp_server.task_api import WriteUnconfirmed

BOTS = {"helper": "Helper", "front-desk": "Front Desk", "secret": "Secret", "old": "Old"}


class Resolver:
    down = False

    async def resolve(self):
        if self.down:
            raise BotAccessError("policy_unavailable")
        return SimpleNamespace(readable_bots=frozenset(BOTS) - {"secret"},
                               has_tag=lambda bot, tag: bot == "old" and tag == BehaviorTag.INACTIVE)


class App:
    """The app's two chat routes. ``replies`` maps a bot to its lookup result."""

    def __init__(self):
        self.asked, self.replies, self.chat_status = [], {}, 200
        self.hold: asyncio.Event | None = None

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/chat/completions":
            self.asked.append(json.loads(request.content))
            if self.hold:
                await self.hold.wait()
            if isinstance(self.chat_status, Exception):
                raise self.chat_status
            return httpx.Response(self.chat_status, content=b"data: [DONE]\n\n")
        mid, bot = request.url.path.rsplit("/", 1)[1], request.url.params["bot_id"]
        known = [a for a in self.asked if a["user_message_id"] == mid and a["bot_id"] == bot
                 and a["user"] == request.url.params["user_id"]]
        reply = self.replies.get(bot)
        if not known or reply is None:
            return httpx.Response(404, json={"detail": "none"})
        return httpx.Response(reply) if isinstance(reply, int) else httpx.Response(200, json=reply)


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setattr(vr, "ANSWER_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(vr, "CHECK_SECONDS", 0.01)
    monkeypatch.setattr(vr, "BotManager", lambda config: SimpleNamespace(
        list_bots=lambda: [SimpleNamespace(slug=s, name=n) for s, n in BOTS.items()]))
    default = SimpleNamespace(slug="helper")
    monkeypatch.setattr(vr, "configured_default_bot_id", lambda config: default.slug)
    app, resolver = App(), Resolver()

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 299, "headers": []})
        await send({"type": "http.response.body", "body": b"inner"})

    relay = vr.VoiceRelay(
        inner, vr.build_server(vr.Bots(None, resolver), vr.Chat(httpx.MockTransport(app))),
        host="testserver", json_response=True, stateless_http=True)
    return SimpleNamespace(app=app, relay=relay, resolver=resolver, default=default)


@asynccontextmanager
async def connect(rig, caller=OAuthCaller("owner", "client-1")):
    """A client signed in as ``caller``, as the OAuth layer would leave it."""
    async def signed_in(scope, receive, send):
        token = mcp_oauth._oauth_caller.set(scope["caller"])
        try:
            await rig.relay(scope, receive, send)
        finally:
            mcp_oauth._oauth_caller.reset(token)

    who = {"caller": caller}

    async def app(scope, receive, send):
        await signed_in({**scope, **who}, receive, send)

    async with rig.relay.server.session_manager.run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://testserver") as http:
            async def rpc(method, **params):
                return await http.post("/voice/mcp", headers={"accept": "application/json, text/event-stream"},
                                       json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params})

            async def call(name, **arguments):
                result = (await rpc("tools/call", name=name, arguments=arguments)).json()["result"]
                assert not result.get("isError"), result
                return result["content"][0]["text"]

            yield SimpleNamespace(rpc=rpc, call=call, http=http, who=who)


def delivered(text):
    return {"status": "DELIVERED", "response_text": text}


@pytest.mark.asyncio
async def test_only_the_four_tools_exist(rig):
    async with connect(rig) as c:
        tools = (await c.rpc("tools/list")).json()["result"]["tools"]
        assert {t["name"] for t in tools} == {"ask_bot", "get_answer", "whats_new", "add_task"}
        assert next(t for t in tools if t["name"] == "ask_bot")["inputSchema"]["required"] == ["message"]
        # Naming a tool of the full server reaches nothing.
        for name in ("ops_run", "email_send", "messages_search_all", "tasks_delete"):
            reply = (await c.rpc("tools/call", name=name, arguments={})).json()
            assert "error" in reply or reply["result"]["isError"]


@pytest.mark.asyncio
async def test_only_an_oauth_sign_in_gets_in_and_other_paths_pass_by(rig):
    async with connect(rig, caller=None) as c:
        assert (await c.rpc("tools/list")).status_code == 401
        assert (await c.http.get("/voice")).status_code == 401
        assert (await c.http.get("/mcp")).status_code == 299


@pytest.mark.asyncio
async def test_a_quick_answer_comes_straight_back(rig):
    rig.app.replies["helper"] = delivered("**Yes**, it's [open](https://example.test) until nine.")
    async with connect(rig) as c:
        assert await c.call("ask_bot", message="Is the shop open?") == "Helper says: Yes, it's open until nine."
    [sent] = rig.app.asked
    assert (sent["bot_id"], sent["user"], sent["voice_input"]) == ("helper", "owner", True)
    assert sent["messages"] == [{"role": "user", "content": "Is the shop open?"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [None, {"status": "QUEUED"}, {"status": "IN_FLIGHT"}])
async def test_a_slow_answer_is_collected_later(rig, pending):
    rig.app.hold = asyncio.Event()
    rig.app.replies["front-desk"] = pending
    async with connect(rig) as c:
        first = await c.call("ask_bot", message="Plan the week", bot="front desk")
        assert first.startswith("Front Desk is working on it.")
        question_id = first.split("question_id ")[1].rstrip(")")
        assert (await c.call("get_answer")).startswith("Front Desk is working on it.")
        rig.app.replies["front-desk"] = delivered("All planned.")
        rig.app.hold.set()
        assert await c.call("get_answer") == "Front Desk says: All planned."
        assert await c.call("get_answer", question_id=question_id) == "Front Desk says: All planned."
    assert len(rig.app.asked) == 1  # Never asked twice.


@pytest.mark.asyncio
async def test_private_unknown_and_inactive_bots_are_refused_alike(rig):
    async with connect(rig) as c:
        said = [(await c.call("ask_bot", message="hi", bot=bot)).replace(bot, "X")
                for bot in ("Secret", "nobody", "Old")]
        assert len(set(said)) == 1
        assert "Front Desk, Helper" in said[0]
        known = f"secret.{'0' * 8}-0000-4000-8000-{'0' * 12}"
        assert await c.call("get_answer", question_id=known) == await c.call("get_answer", question_id="junk")
        rig.default.slug = "secret"
        assert (await c.call("ask_bot", message="hi")).startswith("Which bot should I ask?")
        rig.resolver.down = True
        assert "can't reach your bots" in await c.call("ask_bot", message="hi", bot="helper")
    assert rig.app.asked == []


@pytest.mark.asyncio
async def test_questions_belong_to_the_person_and_app_that_asked(rig):
    rig.app.replies["helper"] = delivered("Mine.")
    async with connect(rig) as c:
        await c.call("ask_bot", message="hi")
        question_id = f"helper.{rig.app.asked[0]['user_message_id']}"
        c.who["caller"] = OAuthCaller("owner", "client-2")
        assert "can't find" in await c.call("get_answer")
        assert await c.call("get_answer", question_id=question_id) == "Helper says: Mine."
        c.who["caller"] = OAuthCaller("someone-else", "client-1")
        assert "Mine" not in await c.call("get_answer", question_id=question_id)


@pytest.mark.asyncio
async def test_failures_are_said_plainly(rig):
    async with connect(rig) as c:
        rig.app.replies["helper"] = {"status": "FAILED", "error": "Traceback: internal"}
        assert await c.call("ask_bot", message="hi") == "Helper couldn't answer that. The details are in the chat."
        rig.app.replies["helper"] = {"status": "FAILED", "stopped": True, "response_text": "Half"}
        assert await c.call("ask_bot", message="hi") == "Helper was stopped before finishing. So far: Half"
        # The app restarting mid-question must not invite a second copy of it.
        rig.app.replies["helper"] = 502
        assert "Ask me for the answer" in await c.call("ask_bot", message="hi")


def test_long_answers_stop_at_a_sentence():
    text = vr.spoken("One short sentence. " * 100)
    assert text.endswith("sentence. The rest is in the chat.") and len(text) < vr.MAX_SPOKEN_CHARS + 40
    assert vr.spoken("word " * 400).endswith("... The rest is in the chat.")


@pytest.mark.asyncio
async def test_whats_new_and_add_task(rig, monkeypatch):
    posted = []

    async def api_get(path, params):
        if params["rows"] == "finished":
            return {"total": 7, "lanes": [{"rows": [{"title": f"Done {i}"} for i in range(7)]}]}
        return {"lanes": [{"rows": [{"title": "Pick a color.", "status": "REVIEW"},
                                    {"title": "Hidden", "status": "REVIEW", "archivedAt": "x"},
                                    {"title": "Busy", "status": "IN_PROGRESS"}]}]}

    async def api_post(path, json):
        posted.append((path, json))
        return {"title": json["title"]}

    monkeypatch.setattr(vr, "api_get", api_get)
    monkeypatch.setattr(vr, "api_post", api_post)
    async with connect(rig) as c:
        assert await c.call("whats_new") == (
            "1 task needs you: Pick a color. 7 tasks finished in the last day: "
            "Done 0; Done 1; Done 2; Done 3; Done 4; and 2 more.")
        assert await c.call("add_task", title=" Buy   filters ") == "Added: Buy filters."
        await c.call("add_task", title="long words " * 40)
    assert posted[0] == ("/tasks", {"title": "Buy filters", "description": None,
                                    "status": "QUEUED", "priority": "MEDIUM"})
    assert len(posted[1][1]["title"]) <= vr.MAX_TITLE_CHARS
    assert posted[1][1]["description"].count("long words") == 40


@pytest.mark.asyncio
async def test_an_unreachable_board_is_a_sentence_not_an_error(rig, monkeypatch):
    async def down(*_args, **_kwargs):
        raise httpx.ConnectError("no")

    async def unanswered(*_args, **_kwargs):
        raise WriteUnconfirmed("It may still have been applied")

    monkeypatch.setattr(vr, "api_get", down)
    monkeypatch.setattr(vr, "api_post", unanswered)
    async with connect(rig) as c:
        assert "couldn't reach the task board" in await c.call("whats_new")
        assert "may have been added" in await c.call("add_task", title="Buy filters")


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome,safe", [
    (422, True), (httpx.ConnectError("no"), True),  # Refused, or never sent.
    (503, False), (httpx.ReadError("dropped"), False), (200, False),  # It may have been taken.
])
async def test_only_a_question_that_cannot_have_arrived_is_offered_again(rig, outcome, safe):
    rig.app.chat_status = outcome
    async with connect(rig) as c:
        said = await c.call("ask_bot", message="hi")
        assert ("Ask it again." in said) is safe
        assert ("Check the chat before asking it again." in said) is not safe
        if not safe:  # The turn shows up after all.
            rig.app.replies["helper"] = delivered("Here.")
            assert await c.call("get_answer") == "Helper says: Here."


@pytest.mark.asyncio
async def test_a_question_from_before_a_restart_is_not_offered_again(rig):
    async with connect(rig) as c:
        said = await c.call("get_answer", question_id="helper.00000000-0000-4000-8000-000000000000")
    assert "Check the chat before asking it again." in said
