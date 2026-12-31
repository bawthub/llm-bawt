"""TASK-4520: what a bot waits on shows until it is decided, and goes when nobody needs it."""
from __future__ import annotations

import asyncio
import json
import threading
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlmodel import Session

from llm_bawt import computer_access
from llm_bawt.approvals import access_requests as requests
from llm_bawt.approvals.models import KIND_ORCHESTRATION, NOT_NEEDED_BY, REQ_CANCELLED, REQ_PENDING
from llm_bawt.runtime_settings import BotProfile
from llm_bawt.service import approval_resolution
from llm_bawt.service.user_requests import closed_cards
from llm_bawt.service.user_requests import computer_access as changes
from llm_bawt.service.session_lifecycle import left_questions
from llm_bawt.sessions.chat_pending_questions import PendingQuestionStore
from llm_bawt.utils.db import get_shared_engine
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration

CARD = "TASK-7"


@pytest.fixture
def world(private_app_pg, monkeypatch):  # noqa: F811
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.service.dependencies import get_tool_approval_policy_store

    engine = get_shared_engine(private_app_pg)
    with engine.begin() as conn:
        for table in ("computer_access_requests", "computer_access", "tool_approval_requests"):
            conn.execute(text(f"DELETE FROM {table}"))
        conn.execute(text("INSERT INTO computer_access (id, allowed, changed_by) VALUES (1, false, 'setup')"))
    published, announced, patched = [], [], []

    async def publish(event):
        published.append(event["access"])

    async def publish_user_event(_bot, _user, payload):
        published.append(json.loads(payload))

    subscriber = SimpleNamespace(publish_global_config_event=publish, publish_user_event=publish_user_event)
    service = SimpleNamespace(
        config=private_app_pg, _redis_subscriber=subscriber,
        _pending_question_store=PendingQuestionStore(private_app_pg),
        dispatcher=SimpleNamespace(store=InterBotDeliveryStore(private_app_pg),
                                   announce_admitted=announced.append, wake=announced.append))
    monkeypatch.setattr(changes, "Config", lambda: private_app_pg)
    monkeypatch.setattr(changes, "get_service", lambda: service)
    monkeypatch.setattr(changes, "_changing", asyncio.Lock())  # a used lock keeps its event loop
    monkeypatch.setattr(approval_resolution, "approval_subscriber", lambda: subscriber)
    cards = {CARD: {"id": "cuid-7", "status": "IN_PROGRESS", "checkLinks": [], "archivedAt": None}}
    monkeypatch.setattr("llm_bawt.task_chain.wakeup_staleness.fetch_task", lambda ref: cards.get(ref))

    def patch(ref, fields):
        patched.append((ref, fields))
        cards[ref].update(fields)

    monkeypatch.setattr("llm_bawt.task_chain.checker.patch_card", patch)

    def turn(*, task=None, chat="active", **meta):
        turn_id, session = f"turn-{uuid.uuid4().hex}", uuid.uuid4().hex
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO sessions (id, bot_id, user_id, status, session_metadata)"
                " VALUES (:s, 'loopy', :s, :status, CAST(:meta AS jsonb))"),
                {"s": session, "status": chat, "meta": json.dumps(meta)})
            conn.execute(text(
                "INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status,"
                " history_session_id, task_ref, task_attribution_source, assistant_message_id)"
                " VALUES (:t, now(), '/', false, 'loopy', 'sam', 'completed', :s, :task, :source, :reply)"),
                {"reply": f"r-{turn_id[-8:]}", "t": turn_id, "s": session, "task": task, "source": "delivery" if task else None})
        return turn_id

    def ask(turn_id):
        return asyncio.run(changes.ask(bot_id="loopy", user_id="sam", turn_id=turn_id))

    def approval(turn_id, **over):
        return get_tool_approval_policy_store(private_app_pg).requests.record_request(**{
            "request_id": f"toolu_{uuid.uuid4().hex}", "bot_id": "loopy", "user_id": "sam", "turn_id": turn_id,
            "backend": "claude-code", "tool_name": "Bash", "tool_arguments": {}, "subject": "ls",
            "grant_key": "k", "policy_id": None, "severity": "high", "prompt": "Allow?", **over}).id

    def status(request_id):
        row = get_tool_approval_policy_store(private_app_pg).requests.get_request(request_id)
        return row.status, row.resolved_by

    return SimpleNamespace(engine=engine, service=service, cards=cards, patched=patched, published=published,
                           announced=announced, turn=turn, ask=ask, approval=approval, status=status)


def _notices(world):
    with world.engine.connect() as conn:
        return conn.execute(text(
            "SELECT target_bot_id, task_id FROM inter_bot_deliveries WHERE message_kind = :k"
            " AND id = ANY(:ids)"), {"k": requests.NOTICE_KIND, "ids": [r.id for r in world.announced]}).all()


def test_a_chat_request_shows_until_access_comes_on_and_then_the_bot_is_told(world):
    turn = world.turn()
    assert world.ask(turn) == {"status": "requested", "task": None}
    waiting = [{"bot_id": "loopy", "user_id": "sam", "turn_id": turn, "task": None, "message_id": f"r-{turn[-8:]}"}]
    assert changes.read_state()["requests"] == world.published[-1]["requests"] == waiting
    assert len(changes.read_state()["requests"]) == 1 and world.ask(world.turn())["status"] == "requested"
    assert len(changes.read_state()["requests"]) == 1  # asking again is still one question

    state = asyncio.run(changes.set_allowed(True, actor="sam"))
    assert state["allowed"] and state["requests"] == [] == world.published[-1]["requests"]
    assert _notices(world) == [("loopy", None)]
    assert world.ask(world.turn())["status"] == "already_on"
    asyncio.run(changes.set_allowed(True, actor="sam"))
    assert len(world.announced) == 1 and world.patched == []


def test_a_cards_request_puts_the_card_under_needs_you_and_hands_it_back(world):
    theirs = {"label": "Board", "path": "/tasks/board", "steps": ["Look"]}
    world.cards[CARD]["checkLinks"] = [theirs]
    turn = world.turn(task=CARD)
    assert world.ask(turn)["task"] == CARD
    card = world.cards[CARD]
    assert card["status"] == "NEEDS_USER"
    assert [link["path"] for link in card["checkLinks"]] == [
        f"/chat/loopy?message=r-{turn[-8:]}&part=computer-access", "/tasks/board"]
    asyncio.run(changes.set_allowed(True, actor="sam"))
    assert (card["status"], card["checkLinks"]) == ("IN_PROGRESS", [theirs])
    assert _notices(world) == [("loopy", CARD)]


@pytest.mark.parametrize("late", ["add", "card_needs_user"])
def test_access_coming_on_while_a_bot_is_asking_still_reaches_it(world, monkeypatch, late):
    """The ask stalls before its row is saved, or before its card moves."""
    turn, real = world.turn(task=CARD), getattr(requests, late)
    stalled, carry_on = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        stalled.set()
        assert carry_on.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(requests, late, slow)

    async def both():
        asking = asyncio.create_task(changes.ask(bot_id="loopy", user_id="sam", turn_id=turn))
        assert await asyncio.to_thread(stalled.wait, 10)
        allowing = asyncio.create_task(changes.set_allowed(True, actor="sam"))
        await asyncio.wait({allowing}, timeout=0.5)  # unordered, it would finish here
        carry_on.set()
        await asyncio.gather(asking, allowing)

    asyncio.run(both())
    assert _notices(world) == [("loopy", CARD)]
    assert (world.cards[CARD]["status"], world.cards[CARD]["checkLinks"]) == ("IN_PROGRESS", [])
    assert world.published[-1] == changes.read_state()
    with world.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM computer_access_requests")).scalar_one() == 0


def test_the_switch_cannot_change_while_a_request_is_being_saved(world):
    with world.engine.begin() as asking, world.engine.connect() as allowing:
        assert computer_access.hold(asking)["allowed"] is False
        allowing.execute(text("SET LOCAL lock_timeout = '200ms'"))
        with pytest.raises(OperationalError, match="lock timeout"):
            computer_access.set_allowed(allowing, True, actor="sam")


def test_a_card_someone_moved_is_left_where_it_is(world):
    world.ask(world.turn(task=CARD))
    world.cards[CARD]["status"] = "BLOCKED"
    asyncio.run(changes.set_allowed(True, actor="sam"))
    assert world.cards[CARD]["status"] == "BLOCKED"


def test_not_now_forgets_a_chat_request_and_keeps_a_cards_waiting_off_home(world):
    chat, card = world.turn(), world.turn(task=CARD)
    world.ask(chat)
    world.ask(card)

    def left(turn, user="sam"):
        return [r["turn_id"] for r in asyncio.run(changes.dismiss(turn_id=turn, user_id=user))["requests"]]

    assert left(chat, "alex") == [chat, card]
    assert left(chat) == [card]  # the bot's other question still stands
    assert left(card) == []
    asyncio.run(changes.set_allowed(True, actor="sam"))
    assert _notices(world) == [("loopy", CARD)]


def test_keeping_access_off_answers_everyone_who_waits(world):
    world.ask(world.turn())
    on_card = world.turn(task=CARD)
    world.ask(on_card)
    state = asyncio.run(changes.set_allowed(False, actor="alex"))
    assert (state["allowed"], state["decided"], state["requests"]) == (False, True, [])
    assert world.published[-1]["decided"] is True and world.announced == []
    asyncio.run(changes.set_allowed(True, actor="alex"))
    assert _notices(world) == [("loopy", CARD)]


def test_during_setup_nothing_is_on_yet_and_an_older_install_is_asked(world):
    with Session(world.engine) as session:
        conn = session.connection()
        for table in ("computer_access", "messages", "bot_profiles"):
            conn.execute(text(f"DELETE FROM {table}"))
        fresh = changes.state_of(conn)
        session.add(BotProfile(slug="loopy", name="Loopy", system_prompt="Help."))
        session.flush()
        older = changes.state_of(conn)
        session.rollback()
    assert (fresh["allowed"], fresh["decided"]) == (False, False)
    assert (older["allowed"], older["decided"]) == (True, False)


@pytest.mark.parametrize("card, other", [(CARD, "TASK-8"), (None, CARD)])
def test_not_now_on_an_older_question_answers_the_newer_one_too(world, card, other):
    older, newer, elsewhere = world.turn(task=card), world.turn(task=card), world.turn(task=other)
    for turn in (older, newer, elsewhere):
        world.ask(turn)

    def not_now(turn, user="sam"):
        state = asyncio.run(changes.dismiss(turn_id=turn, user_id=user))
        assert "dismissed" not in world.published[-1]
        return state["dismissed"], [r["turn_id"] for r in state["requests"]]

    assert not_now(older, "alex") == (False, [newer, elsewhere])
    assert not_now(older) == (True, [elsewhere])
    assert [r["turn_id"] for r in changes.read_state()["requests"]] == [elsewhere]
    assert not_now(newer) == (card is not None, [elsewhere])  # plain chat forgot it; the card's still waits
    assert not_now("turn-unknown") == (False, [elsewhere])


def test_a_new_chat_drops_what_the_old_one_asked(world):
    left, task_thread = world.turn(), world.turn(chat="archived")
    world.ask(left)
    gone, stays = world.approval(left), world.approval(task_thread)
    asyncio.run(left_questions.drop_questions_for_new_chat(world.service, "loopy", "sam"))
    assert world.status(gone) == (REQ_CANCELLED, NOT_NEEDED_BY)
    assert world.status(stays)[0] == REQ_PENDING
    assert changes.read_state()["requests"] == []


def test_a_closed_card_takes_back_only_what_was_asked_before_it_closed(world, monkeypatch):
    old = world.approval(world.turn(task=CARD))
    chat = world.approval(world.turn())
    release = world.approval(world.turn(task=CARD))
    with world.engine.begin() as conn:
        conn.execute(text("UPDATE tool_approval_requests SET request_kind = :k WHERE id = :id"),
                     {"k": KIND_ORCHESTRATION, "id": release})
    world.ask(world.turn(task=CARD))
    closed = {CARD: None}
    monkeypatch.setattr(closed_cards, "closed_at", closed.get)
    asyncio.run(closed_cards.settle(world.service, world.engine))
    assert world.status(old)[0] == REQ_PENDING and len(changes.read_state()["requests"]) == 1

    closed[CARD] = datetime.now(timezone.utc) - timedelta(hours=1)  # reopened work asked after an earlier close
    asyncio.run(closed_cards.settle(world.service, world.engine))
    assert world.status(old)[0] == REQ_PENDING

    closed[CARD] = datetime.now(timezone.utc) + timedelta(seconds=5)
    asyncio.run(closed_cards.settle(world.service, world.engine))
    assert world.status(old) == (REQ_CANCELLED, NOT_NEEDED_BY)
    assert world.status(chat)[0] == world.status(release)[0] == REQ_PENDING
    assert changes.read_state()["requests"] == []


@pytest.mark.parametrize("card, activity, expected", [
    ({"id": "c", "status": "IN_PROGRESS"}, None, None),
    ({"id": "c", "status": "REVIEW", "archivedAt": "2026-01-02T00:00:00.000Z"}, None, 2),
    ({"id": "c", "status": "COMPLETED"}, {"createdAt": "2026-01-03T00:00:00.000Z", "meta": {"to": "COMPLETED"}}, 3),
    ({"id": "c", "status": "COMPLETED"}, {"createdAt": "2026-01-03T00:00:00.000Z", "meta": {"to": "REVIEW"}}, None),
    (None, None, None),
])
def test_when_a_card_closed(monkeypatch, card, activity, expected):
    import httpx

    monkeypatch.setattr("llm_bawt.task_chain.wakeup_staleness.fetch_task", lambda ref: card)
    monkeypatch.setattr("llm_bawt.bawthub_auth.service_auth", lambda: None)
    monkeypatch.setattr(httpx, "get", lambda *a, **k: SimpleNamespace(
        raise_for_status=lambda: None, json=lambda: {"activities": [activity]}))
    when = closed_cards.closed_at(CARD)
    assert (when and when.day) == expected
