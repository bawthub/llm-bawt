"""Saving a new name changes the bot's ID once it is idle, or changes nothing (TASK-4564)."""
from __future__ import annotations

import asyncio
import json
import threading
import uuid
from types import SimpleNamespace

import httpx
import pytest
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi import HTTPException
from sqlalchemy import text

from llm_bawt.bot_identities import SYSTEM_BOT_ID
from llm_bawt.entity_presentation import stable_entity_color
from llm_bawt.renaming import bot_renames, renamed_bots
from llm_bawt.service.renaming import loop
from llm_bawt.service.renaming.requests import RenamedBotMiddleware
from llm_bawt.service.routes import settings
from llm_bawt.service.routes.bot_visibility import bot_view, refuse_hidden_bot
from llm_bawt.utils.bot_partition import sanitize_table_name
from tests.test_profile_route_gate_pg import _create, rig  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture(autouse=True)
def _tidy(rig):  # noqa: F811
    yield
    renamed_bots._renamed = {}
    with rig.engine.begin() as conn:
        for table in ("bot_renames", "bot_slug_aliases", "bot_profiles", "messages", "inter_bot_deliveries"):
            conn.execute(text(f"DELETE FROM {table}"))


@pytest.fixture
def fresh():
    """An ID no other test used; its name is the same words."""
    return f"fresh-{uuid.uuid4().hex[:8]}"


def _name(slug: str) -> str:
    return slug.replace("-", " ").title()


def _rename(rig, slug, name, by="person"):  # noqa: F811
    rig.store.upsert({"slug": slug, "name": name, "_changed_by": by}, require_existing=True)


def _move(rig):  # noqa: F811
    with rig.engine.connect() as conn:
        rename = bot_renames.unfinished(conn)[0]
    bot_renames.move(rig.engine, rename)
    return rename


def _rows(rig, sql, **params):  # noqa: F811
    with rig.engine.connect() as conn:
        return [tuple(row) for row in conn.execute(text(sql), params)]


def _queue(rig):  # noqa: F811
    return _rows(rig, "SELECT old_slug, new_slug, status FROM bot_renames ORDER BY id")


def _message(rig, slug):  # noqa: F811
    from llm_bawt.memory.postgresql import ensure_bot_partitions

    with rig.engine.begin() as conn:
        ensure_bot_partitions(conn, slug)
        conn.execute(text("INSERT INTO messages (id, bot_id, role, content, timestamp) "
                          "VALUES (gen_random_uuid()::text, :b, 'user', 'hello', 1)"),
                     {"b": sanitize_table_name(slug)})


def test_a_new_name_is_saved_at_once_and_the_id_follows_when_idle(rig, fresh):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _message(rig, slug)
    _rename(rig, slug, _name(fresh))
    assert rig.store.get(slug).name == _name(fresh)
    assert _queue(rig) == [(slug, fresh, "pending")]

    with rig.engine.begin() as conn:
        conn.execute(text("INSERT INTO turn_logs (id, created_at, path, stream, bot_id, status, lane) "
                          "VALUES ('rename-turn', now(), '/v1/chat', true, :b, 'streaming', 'main')"), {"b": slug})
    with pytest.raises(bot_renames.NotYet):
        _move(rig)
    assert rig.store.get(slug) is not None and rig.store.get(fresh) is None
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET status='completed', ended_at=now() WHERE id='rename-turn'"))

    rename = _move(rig)
    assert rig.store.get(slug) is None and rig.store.get(fresh).name == _name(fresh)
    assert rig.store.get(fresh).color == stable_entity_color("bot", slug), "it looks the same as before"
    assert _rows(rig, "SELECT bot_id, content FROM messages") == [(sanitize_table_name(fresh), "hello")]
    assert _rows(rig, "SELECT bot_id FROM turn_logs WHERE id='rename-turn'") == [(fresh,)]
    assert _rows(rig, "SELECT bot_slug, renamed_from FROM bot_slug_aliases") == [(fresh, slug)]

    # Work that was past its checks when the ID changed wrote under the old one.
    _message(rig, slug)
    assert bot_renames.settle(rig.engine, rename) == 1
    assert _rows(rig, "SELECT DISTINCT bot_id FROM messages") == [(sanitize_table_name(fresh),)]


def test_an_open_conversation_goes_on_in_a_session_that_knows_the_new_id(rig, fresh):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    keys = {"agent_session_keys": {"claude_code": "sdk-1"}, "agent_session_key_models": {"claude_code": "m"},
            "agent_session_key_places": {"claude_code": "workspace"}}
    before = {"open": ("active", keys | {"title": "Plans"}), "old": ("archived", keys),
              "side": ("active", keys | {"side_of": "open"}), "unused": ("active", {})}
    with rig.engine.begin() as conn:
        for name, (status, meta) in before.items():
            conn.execute(text("INSERT INTO sessions (id, bot_id, user_id, status, session_metadata) "
                              "VALUES (:id, :b, :u, :s, CAST(:m AS jsonb))"),
                         {"id": f"{fresh}-{name}", "b": slug, "u": name, "s": status, "m": json.dumps(meta)})
    _rename(rig, slug, _name(fresh))
    _move(rig)
    after = dict(_rows(rig, "SELECT user_id, session_metadata FROM sessions WHERE bot_id=:b", b=fresh))
    assert after["open"].pop("agent_session_released"), "its own messages are loaded into the new session"
    # The transcript it leaves behind is still to go with its person's account.
    assert after["open"] == {"title": "Plans", "agent_session_keys_before": ["sdk-1"]}
    assert {name: after[name] for name in ("old", "side", "unused")} == {
        name: before[name][1] for name in ("old", "side", "unused")}


@pytest.mark.parametrize("taken", ["other", "spelled differently", "earlier", "a job's", "coming"])
def test_a_name_whose_id_is_taken_changes_nothing(rig, fresh, taken):  # noqa: F811
    slug, renamed, waiting = rig.new_slug(), rig.new_slug(), rig.new_slug()
    for bot in (slug, renamed, waiting, fresh):
        _create(rig, bot)
    with rig.engine.begin() as conn:  # an ID another bot had before
        conn.execute(text("INSERT INTO bot_slug_aliases (old_slug, bot_slug, renamed_from) VALUES (:o, :b, :o)"),
                     {"o": f"e{sanitize_table_name(fresh)}", "b": renamed})
    _rename(rig, waiting, f"Coming {fresh}")  # and one another bot is about to get
    before = _queue(rig)
    name = {"other": _name(fresh), "spelled differently": fresh.replace("-", ""), "earlier": f"E-{fresh}",
            "a job's": SYSTEM_BOT_ID, "coming": f"Coming {fresh}"}[taken]
    with pytest.raises(bot_renames.BotSlugRefused, match="The name was not changed"):
        _rename(rig, slug, name)
    assert rig.store.get(slug).name == "New"
    assert _queue(rig) == before


def test_an_id_with_a_former_bots_data_is_refused(rig):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _message(rig, "gone-bot")
    with pytest.raises(bot_renames.BotSlugRefused, match="earlier bot"):
        _rename(rig, slug, "Gone Bot")
    assert rig.store.get(slug).name == "New"


def test_a_second_name_replaces_the_first_and_the_old_name_cancels_it(rig):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, "First")
    _rename(rig, slug, "Second")
    assert _queue(rig) == [(slug, "second", "pending")]
    _rename(rig, slug, slug.upper())
    assert _queue(rig) == [(slug, "second", "refused")]


def test_saving_the_same_name_brings_an_old_id_along_and_other_saves_do_not(rig, fresh):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE bot_profiles SET name=:n WHERE slug=:s"), {"n": _name(fresh), "s": slug})

    unsent = settings._patch_payload(rig.store.get(slug), settings.BotProfilePatchRequest(description="x"), "person")
    rig.store.upsert(unsent, require_existing=True)
    assert _queue(rig) == []
    sent = settings._patch_payload(rig.store.get(slug), settings.BotProfilePatchRequest(name=_name(fresh)), "person")
    rig.store.upsert(sent, require_existing=True)
    assert _queue(rig) == [(slug, fresh, "pending")]


def test_a_name_no_id_can_be_made_from_is_refused_and_changes_nothing(rig, fresh):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    for name, why in (("\U0001f98a", "letters from A to Z or digits"), ("A", "too short"), ("7!", "too short")):
        with pytest.raises(bot_renames.BotSlugRefused, match=why):
            _rename(rig, slug, name)
    assert rig.store.get(slug).name == _name(fresh) and _queue(rig) == [(slug, fresh, "pending")]


def test_a_bot_can_go_back_to_an_id_it_had(rig, fresh):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    _move(rig)
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE bot_renames SET status='done'"))
    _rename(rig, fresh, slug)
    _move(rig)
    assert rig.store.get(slug) is not None
    renamed_bots.load(rig.engine)
    assert dict(renamed_bots.names()) == {fresh: slug}


def test_a_move_that_fails_part_way_leaves_the_bot_as_it_was(rig, fresh, monkeypatch):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _message(rig, slug)
    _rename(rig, slug, _name(fresh))

    def broken(_conn, _params):
        raise RuntimeError("power cut")

    monkeypatch.setattr(bot_renames, "_update_values", broken)
    with pytest.raises(RuntimeError):
        _move(rig)
    monkeypatch.undo()
    assert rig.store.get(slug) is not None and rig.store.get(fresh) is None
    assert _rows(rig, "SELECT bot_id FROM messages") == [(sanitize_table_name(slug),)]
    assert _queue(rig) == [(slug, fresh, "pending")]
    _move(rig)  # nothing is left locked
    assert rig.store.get(fresh) is not None


def test_an_id_taken_while_the_bot_was_busy_puts_the_old_name_back(rig, fresh):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    _message(rig, fresh)
    with pytest.raises(bot_renames.Impossible):
        _move(rig)
    assert rig.store.get(slug).name == "New"
    assert _queue(rig) == [(slug, fresh, "refused")]


def test_deleting_a_renamed_bot_frees_its_earlier_id(rig, fresh):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    _move(rig)
    assert rig.store.delete(fresh) is True
    assert _queue(rig) == []
    _create(rig, slug)


# -- finishing in the app ----------------------------------------------------

def _service(rig):  # noqa: F811
    return SimpleNamespace(config=rig.config, dispatcher=SimpleNamespace(wake=lambda _bot: None))


class _BawtHub:
    """BawtHub and its voice service, as far as a rename talks to them."""

    def __init__(self, bots):
        self.bots, self.rows_under, self.on_call, self.up = bots, None, False, True
        self.told, self.held = [], []
        self.voice_error = None
        self.while_moving = None

    async def __call__(self, method, path, json=None, timeout=None):
        request = httpx.Request(method, f"http://bawthub{path}")
        *_, slug, action = path.split("/")
        self.told.append((action, slug, json and [*json.values()][0]))
        if self.voice_error and action.endswith("-calls"):
            status, body = self.voice_error
            return httpx.Response(status, json=body, request=request)
        if action == "hold-calls":
            if self.on_call:
                return httpx.Response(409, json={}, request=request)
            self.held = [slug]  # asking again replaces the earlier hold
            return httpx.Response(200, json={"seconds": 45}, request=request)
        if action == "release-calls":
            self.held.remove(slug)
            return httpx.Response(200, json={}, request=request)
        if not self.up:
            return httpx.Response(503, json={}, request=request)
        assert [bot for bot in (slug, json["slug"]) if self.bots(bot)], "neither ID is a bot"
        if self.while_moving:
            await self.while_moving()
        self.rows_under = json["slug"]
        return httpx.Response(200, json={}, request=request)


@pytest.fixture
def looped(rig, monkeypatch):  # noqa: F811
    """One pass of the loop at a time, against a stand-in BawtHub."""
    bawthub, events = _BawtHub(rig.store.get), []

    async def published(_service, bot, runtime=None, *, renamed_from=None):
        events.append((bot, renamed_from))

    monkeypatch.setattr(loop, "_bawthub", bawthub)
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(loop, "time", SimpleNamespace(monotonic=lambda: clock.now))
    for remembered in ("_retry_at", "_settled_at"):  # rename IDs start over in a fresh test database
        monkeypatch.setattr(loop, remembered, {})
    monkeypatch.setattr("llm_bawt.bot_reference_sweep.app_redis", lambda _config: None)
    live = loop.LiveBots(lambda *_a, **_k: None, published)
    return SimpleNamespace(bawthub=bawthub, events=events, clock=clock,
                           run=lambda: asyncio.run(loop.run_pass(_service(rig), rig.engine, live)))


def test_the_loop_waits_for_a_call_then_moves_then_finishes(rig, fresh, looped):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    looped.bawthub.on_call = True
    assert looped.run() is True and _queue(rig) == [(slug, fresh, "pending")]
    assert "on a call" in _rows(rig, "SELECT error FROM bot_renames")[0][0]

    looped.bawthub.on_call = False
    looped.bawthub.told.clear()
    assert looped.run() is True and _queue(rig) == [(slug, fresh, "moved")]
    assert looped.bawthub.told == [("hold-calls", slug, None), ("renamed", slug, fresh), ("release-calls", slug, fresh)]
    assert looped.events == [(fresh, slug)] and renamed_bots.current(slug) == fresh
    assert looped.run() is False and _queue(rig) == [(slug, fresh, "done")]
    assert looped.bawthub.told[-1] == ("renamed", slug, fresh)  # rows written meanwhile
    assert looped.run() is False


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_a_voice_service_that_cannot_answer_holds_the_rename(rig, fresh, looped, status):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    looped.bawthub.voice_error = (status, {"error": "Voice backend unavailable"})
    assert looped.run() is True and _queue(rig) == [(slug, fresh, "pending")]
    assert "calls can't be checked" in _rows(rig, "SELECT error FROM bot_renames")[0][0]
    assert not looped.events and looped.bawthub.rows_under is None
    looped.bawthub.voice_error = None
    assert looped.run() is True and _queue(rig) == [(slug, fresh, "moved")]


def test_without_a_voice_service_there_are_no_calls_to_hold(rig, fresh, looped):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    looped.bawthub.voice_error = (503, {"error": "Voice backend not configured", "code": "voice_not_configured"})
    assert looped.run() is True and _queue(rig) == [(slug, fresh, "moved")]


def _long_move(monkeypatch, work):
    """A bot with so much history that ``work`` happens while it moves."""
    real, runs = bot_renames._move_in_snapshot, []

    def long(raw, rename, last_step):
        def after_the_work():
            runs.append(rename.new_slug)
            work()
            last_step()
        return real(raw, rename, after_the_work)

    monkeypatch.setattr(bot_renames, "_move_in_snapshot", long)
    return runs


def _takes(looped, seconds):
    def work():
        looped.clock.now += seconds
    return work


def test_a_move_longer_than_one_hold_keeps_calls_waiting_and_finishes(rig, fresh, looped, monkeypatch):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    monkeypatch.setattr(loop, "RENEW_SECONDS", 0.001)
    asked, real = threading.Semaphore(0), loop._hold_calls

    async def hold_calls(bot):
        asked.release()
        return await real(bot)

    def work():
        looped.clock.now += 100  # past the first hold
        while asked.acquire(blocking=False):
            pass
        # The first may have read the clock before; the third means the second one's hold counts.
        for _ in range(3):
            assert asked.acquire(timeout=60), "calls were not asked to wait again"

    monkeypatch.setattr(loop, "_hold_calls", hold_calls)
    _long_move(monkeypatch, work)
    looped.run()
    assert _queue(rig) == [(slug, fresh, "moved")]
    assert looped.bawthub.told[-1][0] == "release-calls" and not looped.bawthub.held


@pytest.mark.parametrize("bawthub_was_asked", [False, True])
def test_a_call_that_got_in_stops_the_move_although_the_hold_had_time_left(
        rig, fresh, looped, monkeypatch, bawthub_was_asked):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    monkeypatch.setattr(loop, "RENEW_SECONDS", 0.001)
    noticed, real = threading.Event(), loop._keep_holding

    async def keep_holding(*args):
        await real(*args)
        noticed.set()

    monkeypatch.setattr(loop, "_keep_holding", keep_holding)

    def call_gets_in():
        looped.bawthub.on_call = True
        assert noticed.wait(60)

    async def call_gets_in_meanwhile():
        looped.bawthub.while_moving = None
        await asyncio.to_thread(call_gets_in)

    if bawthub_was_asked:
        looped.bawthub.while_moving = call_gets_in_meanwhile
    else:
        _long_move(monkeypatch, call_gets_in)
    assert looped.run() is True and _queue(rig) == [(slug, fresh, "pending")]
    assert rig.store.get(slug) is not None and not looped.events
    moves = [told for told in looped.bawthub.told if told[0] == "renamed"]
    assert moves == ([("renamed", slug, fresh), ("renamed", fresh, slug)] if bawthub_was_asked else [])


def test_a_long_move_that_fails_leaves_bawthub_alone_and_is_not_repeated_at_once(
        rig, fresh, looped, monkeypatch):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    monkeypatch.setattr(loop, "RENEW_SECONDS", 3600)  # never asked again, so the hold runs out
    runs = _long_move(monkeypatch, _takes(looped, 100))
    assert looped.run() is True
    assert "kept waiting" in _rows(rig, "SELECT error FROM bot_renames")[0][0]
    looped.clock.now += 100 * loop.RETRY_FACTOR - 1
    assert looped.run() is True and _queue(rig) == [(slug, fresh, "pending")]
    assert runs == [fresh] and looped.bawthub.rows_under is None
    looped.clock.now += 1
    looped.run()
    assert runs == [fresh, fresh]


@pytest.mark.parametrize("app_restarts", [False, True])
def test_bawthub_moving_its_rows_after_its_answer_was_given_up_on_is_undone(
        rig, fresh, looped, monkeypatch, app_restarts):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    runs = _long_move(monkeypatch, _takes(looped, 40))

    async def no_answer():
        looped.bawthub.while_moving = None
        raise httpx.ReadTimeout("no answer")

    def moves():
        return [told[1:] for told in looped.bawthub.told if told[0] == "renamed"]

    looped.bawthub.while_moving = no_answer
    assert looped.run() is True and _queue(rig) == [(slug, fresh, "pending")]
    if app_restarts:
        loop._settled_at.clear()
    assert looped.run() is True
    assert moves() == [(slug, fresh)], "putting back now could come before the late move"
    looped.bawthub.rows_under = fresh  # which happens here

    looped.clock.now += loop.BAWTHUB_SECONDS
    assert looped.run() is True
    assert moves() == [(slug, fresh), (fresh, slug)] and looped.bawthub.rows_under == slug
    assert runs == [fresh], "put back without moving everything again"
    assert _rows(rig, "SELECT bawthub_slug FROM bot_renames") == [(None,)]
    looped.clock.now += 40 * loop.RETRY_FACTOR
    looped.run()
    assert _queue(rig) == [(slug, fresh, "moved")] and looped.bawthub.rows_under == fresh


@pytest.mark.parametrize("failure, may_still_happen", [
    (httpx.ReadTimeout("x"), True), (httpx.RemoteProtocolError("x"), True), (502, True), (504, True),
    (httpx.ConnectError("x"), False), (404, False), (500, False), (503, False)])
def test_which_failures_leave_open_whether_bawthub_moves_its_rows(monkeypatch, failure, may_still_happen):
    async def bawthub(method, path, **_kwargs):
        if isinstance(failure, Exception):
            raise failure
        return httpx.Response(failure, request=httpx.Request(method, f"http://bawthub{path}"))

    monkeypatch.setattr(loop, "_bawthub", bawthub)
    with pytest.raises(bot_renames.NotYet) as raised:
        asyncio.run(loop.move_bawthub("old-bot", "new-bot"))
    assert isinstance(raised.value, loop.Unanswered) is may_still_happen


def test_when_bawthub_cannot_move_its_rows_the_bot_stays_as_it_was(rig, fresh, looped):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _message(rig, slug)
    _rename(rig, slug, _name(fresh))
    looped.bawthub.up = False
    for _ in range(2):  # the second pass starts from what the first left
        assert looped.run() is True and _queue(rig) == [(slug, fresh, "pending")]
        assert rig.store.get(slug) is not None and rig.store.get(fresh) is None
        assert _rows(rig, "SELECT bot_id FROM messages") == [(sanitize_table_name(slug),)]
        assert not looped.events and not looped.bawthub.held
    looped.bawthub.up = True
    looped.run()
    assert _queue(rig) == [(slug, fresh, "moved")] and looped.bawthub.rows_under == fresh


@pytest.mark.parametrize("undone_at_once", [True, False])
def test_a_commit_that_fails_puts_bawthubs_rows_back(rig, fresh, looped, monkeypatch, undone_at_once):  # noqa: F811
    slug, other = rig.new_slug(), f"{fresh}-other"
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    real = bot_renames._move_in_snapshot

    def cut_off(raw, rename, last_step):
        def then_fail():
            last_step()
            looped.bawthub.up = undone_at_once
            raise RuntimeError("connection lost")
        return real(raw, rename, then_fail)

    monkeypatch.setattr(bot_renames, "_move_in_snapshot", cut_off)
    assert looped.run() is True and _queue(rig) == [(slug, fresh, "pending")]
    assert rig.store.get(slug) is not None
    assert looped.bawthub.rows_under == (slug if undone_at_once else fresh)
    monkeypatch.setattr(bot_renames, "_move_in_snapshot", real)
    if undone_at_once:
        return
    # Its rows are still under the first new name. Nobody else gets that ID, and
    # they come back first even though the bot is now getting another one.
    taker = rig.new_slug()
    _create(rig, taker)
    with pytest.raises(bot_renames.BotSlugRefused):
        _rename(rig, taker, _name(fresh))
    _rename(rig, slug, "New")
    _rename(rig, slug, _name(other))
    looped.run()
    assert rig.store.get(slug) is not None and rig.store.get(other) is None
    looped.bawthub.up = True
    looped.bawthub.told.clear()
    looped.run()
    assert [told for told in looped.bawthub.told if told[0] == "renamed"] == [
        ("renamed", fresh, slug), ("renamed", slug, other)]
    assert rig.store.get(other) is not None


def test_a_commit_whose_answer_is_lost_still_counts(rig, fresh, looped, monkeypatch):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    real = bot_renames._move_in_snapshot

    def answer_lost(*args):
        real(*args)
        raise RuntimeError("connection lost")

    monkeypatch.setattr(bot_renames, "_move_in_snapshot", answer_lost)
    looped.run()
    assert _queue(rig) == [(slug, fresh, "moved")] and looped.bawthub.rows_under == fresh
    assert looped.events == [(fresh, slug)]


def test_a_second_id_waits_until_the_first_one_is_finished(rig, fresh, looped):  # noqa: F811
    slug, second = rig.new_slug(), f"{fresh}-second"
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    looped.run()
    _rename(rig, fresh, _name(second))
    looped.bawthub.up = False
    looped.run()
    assert _queue(rig) == [(slug, fresh, "moved"), (fresh, second, "pending")]
    looped.bawthub.up = True
    looped.run()
    looped.run()
    assert _queue(rig) == [(slug, fresh, "done"), (fresh, second, "done")]


# -- old names in requests ---------------------------------------------------

@pytest.fixture
def client(monkeypatch):
    return _client(monkeypatch, bot_view)


def _client(monkeypatch, view):
    monkeypatch.setattr(renamed_bots, "_renamed", {"old-bot": "new-bot"})
    router = APIRouter()

    async def echo(request: Request):
        raw = await request.body()
        return {"path": request.path_params, "query": dict(request.query_params), "body": raw.decode()}

    for path in ("/v1/bots/{slug}/profile", "/v1/tags/{slug}", "/v1/profiles/{entity_type}/{entity_id}", "/v1/chat",
                 "/v1/uploads"):
        router.add_api_route(path, echo, methods=["GET", "POST"])
    app = FastAPI()
    app.include_router(router, dependencies=[Depends(refuse_hidden_bot)])
    app.add_middleware(RenamedBotMiddleware, view=view)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app")


def _ask(client, method, path, **kwargs):
    async def go():
        reply = await client.request(method, path, **kwargs)
        assert reply.status_code == 200, reply.text
        return reply.json()
    return asyncio.run(go())


def test_an_old_name_reaches_the_bot_wherever_a_request_names_one(client):
    assert _ask(client, "GET", "/v1/bots/Old-Bot/profile")["path"] == {"slug": "new-bot"}
    assert _ask(client, "GET", "/v1/profiles/bot/old-bot")["path"]["entity_id"] == "new-bot"
    assert _ask(client, "GET", "/v1/chat?bot_id=old-bot&bot_ids=a,old-bot&q=old-bot")["query"] == {
        "bot_id": "new-bot", "bot_ids": "a,new-bot", "q": "old-bot"}
    assert _ask(client, "GET", "/v1/chat?scope_type=bot&scope_id=old-bot")["query"]["scope_id"] == "new-bot"
    body = {"bot_id": "old-bot", "message": "ask old-bot", "targets": ["old-bot", {"bot_id": "old-bot", "text": "é"}]}
    assert httpx.Response(200, text=_ask(client, "POST", "/v1/chat", json=body)["body"]).json() == {
        "bot_id": "new-bot", "message": "ask old-bot", "targets": ["new-bot", {"bot_id": "new-bot", "text": "é"}]}


def test_the_same_word_that_is_not_a_bot_is_left_alone(client):
    assert _ask(client, "GET", "/v1/tags/old-bot")["path"] == {"slug": "old-bot"}
    assert _ask(client, "GET", "/v1/profiles/user/old-bot")["path"]["entity_id"] == "old-bot"
    assert _ask(client, "POST", "/v1/uploads", content=b'{"bot_id": "old-bot"}')["body"] == '{"bot_id": "old-bot"}'
    assert _ask(client, "POST", "/v1/chat", content=b"not json, old-bot")["body"] == "not json, old-bot"


def test_a_private_bots_old_name_does_not_reveal_its_new_one(monkeypatch):
    limited = SimpleNamespace(limited=True, sees=lambda bot: bot != "new-bot")
    client = _client(monkeypatch, lambda _connection: limited)
    assert _ask(client, "GET", "/v1/bots/old-bot/profile")["path"] == {"slug": "old-bot"}


def test_refusals_reach_the_person_as_plain_words(rig, fresh):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _create(rig, fresh)
    with pytest.raises(HTTPException) as refused:
        rig.save({"slug": slug, "name": _name(fresh)})
    assert refused.value.status_code == 409
    assert refused.value.detail == (f"The name was not changed: another bot already uses the ID '{fresh}'. "
                                    "Choose a different name.")


def test_open_windows_are_told_the_name_and_the_coming_id(rig, fresh):  # noqa: F811
    told = []

    async def publish(event):
        told.append(event)
        return "1-0"

    service = SimpleNamespace(config=rig.config, _redis_subscriber=SimpleNamespace(publish_global_config_event=publish))
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    asyncio.run(settings._publish_bot_profile_changed(service, slug))
    _move(rig)
    asyncio.run(settings._publish_bot_profile_changed(service, fresh, renamed_from=slug))
    asyncio.run(settings._publish_bot_profile_changed(service, slug))  # that ID is no bot now
    assert told == [
        {"_type": "bot_profile_changed", "bot_id": slug, "identity": {"name": _name(fresh), "default_voice": None, "renaming_to": fresh}},
        {"_type": "bot_profile_changed", "bot_id": fresh, "identity": {"name": _name(fresh), "default_voice": None, "renaming_to": None},
         "renamed_from": slug},
        {"_type": "bot_profile_changed", "bot_id": slug},
    ]
