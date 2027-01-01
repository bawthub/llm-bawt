"""TASK-5155: BawtHub ends a reply with a paragraph itself, so a small model can't drop or garble it."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.clients.usage_hook import last_finish_reason
from llm_bawt.delivery import reply_ending
from llm_bawt.delivery.batch import runs_alone
from llm_bawt.delivery.notice import send_system_notice
from llm_bawt.delivery.store import InterBotDeliveryStore
from llm_bawt.memory.cut_off_text import CUT_OFF_NOTE
from llm_bawt.models.message import Message
from llm_bawt.service import turn_stream_worker
from llm_bawt.service.model_failure import ModelFailure
from llm_bawt.service.turn_logs import TurnLogStore
from tests.support.turn_context import running_turn, stream_worker, turn_log_store

pytest_plugins = ["tests.session_lifecycle_pg_fixtures"]
ENDING = "To switch, open [Settings](/settings/models)."
ASKED = {"first_hello": True, reply_ending.METADATA_KEY: ENDING}


@pytest.fixture
def run(monkeypatch, tmp_path):
    """``run(*items)`` -> the text a reader got, and the saved turn. An exception among the items is raised."""
    monkeypatch.setattr(turn_stream_worker, "explain_model_failure",
                        lambda _bawt, error, **_: ModelFailure("Model", f"explained: {error}"))
    store = turn_log_store(tmp_path / "turns.db")

    def go(*items, metadata=ASKED, stop=False, finish=None):
        owner = running_turn(store, agent=False)

        def reply(*_args, **_kwargs):
            for item in items:
                if isinstance(item, Exception):
                    raise item
                yield item
                if stop:
                    owner.cancel_event.set()
            last_finish_reason.set(finish)

        worker, ctx, chunks, _events = stream_worker(store, monkeypatch, reply, owner)
        ctx.request.inter_bot_delivery_id = "hello"
        ctx.svc.dispatcher = SimpleNamespace(store=SimpleNamespace(
            get=lambda _id: SimpleNamespace(metadata=metadata)))
        worker._stream_to_queue()
        return "".join(chunk for chunk in chunks if isinstance(chunk, str)), store.get_turn("A")
    return go


@pytest.mark.parametrize("items, finish, whole", [
    (("Hello, ", "I'm Rowan."), None, f"Hello, I'm Rowan.\n\n{ENDING}"),
    (("```\nhi",), None, f"```\nhi\n```\n\n{ENDING}"),
    (("Hello, I'm",), "length", f"Hello, I'm\n\n{ENDING}\n\n{CUT_OFF_NOTE}"),
])
def test_the_paragraph_ends_the_reply_once_live_and_saved(run, items, finish, whole):
    live, row = run(*items, finish=finish)
    assert live == row.response_text == whole and row.status == "ok"


@pytest.mark.parametrize("items, more", [
    (("Hello",), {"metadata": {"first_hello": True}}),
    (("Hello", RuntimeError("model went away")), {}),
    ((RuntimeError("model went away"),), {}),
    (("\n",), {}),
    (("Hello", " there"), {"stop": True}),
], ids=["not asked for", "failed partway", "failed", "says nothing", "stopped"])
def test_other_replies_get_no_paragraph(run, items, more):
    live, row = run(*items, **more)
    assert ENDING not in live and ENDING not in (row.response_text or "") + (row.error_text or "")


def test_a_whole_reply_is_the_bots_own_and_asks_no_model(run):
    """TASK-5158: signed by the bot, unlike BawtHub's answers to a message about the phone app."""
    hello = f"Hi Sam, I'm Rowan.\n\n{ENDING}"
    live, row = run(RuntimeError("the model was asked"), metadata={"first_hello": True, reply_ending.WHOLE_KEY: hello})
    assert live == row.response_text == hello and row.status == "ok"
    assert "assistant_author" not in json.loads(row.terminal_snapshot_json)["completion"]


def test_its_request_is_never_answered_together_with_others():
    fields = {"session_policy": None, "task_id": None, "message_kind": "FIRST_HELLO"}
    assert runs_alone(ASKED, **fields) and not runs_alone({"first_hello": True}, **fields)
    assert runs_alone({reply_ending.WHOLE_KEY: "Hi."}, **fields)


@pytest.mark.integration
def test_the_agents_next_turn_is_told_what_was_added(rig):
    store = TurnLogStore(rig.config)
    service = SimpleNamespace(_turn_log_store=store)

    def turn(name, minutes, *, status="ok", session=None, request="run"):
        with rig.engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, history_session_id,"
                " agent_request_id) VALUES (:id, now() + make_interval(mins => :minutes), '/test', true, :bot, :user,"
                " :status, :session, :request)"),
                {"id": f"{name}-{rig.bot}", "minutes": minutes, "bot": rig.bot, "user": rig.user, "status": status,
                 "session": session or rig.session_id, "request": request and f"{request}-{name}-{rig.bot}"})
        return f"{name}-{rig.bot}"

    def told(*, turn_id="now", session=None, seed=None, prompt="What can you do?"):
        ctx = SimpleNamespace(svc=service, bot_id=rig.bot, turn_log_id=turn_id, user_prompt=prompt,
                              thread_binding={"thread_session_id": session or rig.session_id},
                              inject_seed_messages=seed)
        original = Message(role="user", content=prompt)
        content = reply_ending.tell_what_was_added(ctx, [original])[-1].content
        assert original.content == prompt and content.startswith(prompt)  # what the chat shows and saves
        return ENDING in content

    assert not told()
    record, _ = send_system_notice(InterBotDeliveryStore(rig.config), rig.bot, "Say hello", key="hello",
                                   kind="FIRST_HELLO", user=rig.user, metadata=dict(ASKED))
    hello = turn("hello", 1)
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE inter_bot_deliveries SET turn_id = :turn WHERE id = :id"),
                     {"turn": hello, "id": record.id})
    assert reply_ending.ending_of_turn(rig.engine, hello) == ENDING
    assert reply_ending.ending_of_turn(rig.engine, "other") is None

    assert told()
    assert not told(turn_id=hello)  # the hello itself
    assert not told(session="another-chat")
    assert not told(seed=[]) and not told(prompt="/compact")
    turn("elsewhere", 2, session="another-chat")
    turn("app-wrote", 3, request=None)  # no model read that one
    turn("failed", 4, status="error")
    assert told()
    turn("answered", 5)
    assert not told()
