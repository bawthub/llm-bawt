"""Saving a new name changes the bot's ID once it is idle, or changes nothing (TASK-4564)."""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace

import httpx
import pytest
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi import HTTPException
from sqlalchemy import text

from llm_bawt.bot_identities import SYSTEM_BOT_ID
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
    assert _rows(rig, "SELECT bot_id, content FROM messages") == [(sanitize_table_name(fresh), "hello")]
    assert _rows(rig, "SELECT bot_id FROM turn_logs WHERE id='rename-turn'") == [(fresh,)]
    assert _rows(rig, "SELECT bot_slug, renamed_from FROM bot_slug_aliases") == [(fresh, slug)]

    # Work that was past its checks when the ID changed wrote under the old one.
    _message(rig, slug)
    assert bot_renames.settle(rig.engine, rename) == 1
    assert _rows(rig, "SELECT DISTINCT bot_id FROM messages") == [(sanitize_table_name(fresh),)]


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
    assert _queue(rig) == []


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


def test_the_loop_waits_for_a_call_then_moves_then_tells_bawthub(rig, fresh, monkeypatch):  # noqa: F811
    slug = rig.new_slug()
    _create(rig, slug)
    _rename(rig, slug, _name(fresh))
    calls, told, bawthub_up = [{"bot_id": slug}], [], []

    async def bawthub(method, path, **kwargs):
        request = httpx.Request(method, f"http://bawthub{path}")
        if path.endswith("/voice/sessions"):
            return httpx.Response(200, json={"sessions": calls}, request=request)
        told.append((path, kwargs["json"]))
        return httpx.Response(200 if bawthub_up else 502, json={}, request=request)

    events = []

    async def published(_service, bot, runtime=None, *, renamed_from=None):
        events.append((bot, renamed_from))

    live = loop.LiveBots(lambda *_a, **_k: None, published)
    monkeypatch.setattr(loop, "_bawthub", bawthub)
    monkeypatch.setattr("llm_bawt.bot_reference_sweep.app_redis", lambda _config: None)

    def run():
        return asyncio.run(loop.run_pass(_service(rig), rig.engine, live))

    assert run() is True and _queue(rig) == [(slug, fresh, "pending")]
    assert "on a call" in _rows(rig, "SELECT error FROM bot_renames")[0][0]
    calls.clear()
    assert run() is True and _queue(rig) == [(slug, fresh, "moved")]
    assert events == [(fresh, slug)] and renamed_bots.current(slug) == fresh
    assert run() is True and _queue(rig) == [(slug, fresh, "moved")]
    bawthub_up.append(True)
    run()
    assert _queue(rig) == [(slug, fresh, "done")]
    assert told[-1] == (f"/api/system/bots/{slug}/renamed", {"slug": fresh})
    assert run() is False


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
