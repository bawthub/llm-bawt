"""Both destructive purge routes go through the guarded executor (TASK-2045)."""
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt import bot_purge_execute as ex
from llm_bawt.bawthub_auth.service_token import TokenCheck
from llm_bawt.service.routes import service_auth, settings

DIGEST = "a" * 64


def _bearer(monkeypatch, result):
    monkeypatch.setattr(service_auth, "service_token_source",
                        lambda: SimpleNamespace(check=lambda header: result))


@pytest.fixture
def env(monkeypatch):
    service = SimpleNamespace(config=object())
    engine = object()
    monkeypatch.setattr(settings, "get_service", lambda: service)
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda config: engine)
    store = SimpleNamespace(engine=MagicMock(), get=Mock(return_value=object()), delete=Mock(return_value=True))
    monkeypatch.setattr(settings, "get_bot_profile_store", lambda config: store)
    monkeypatch.setattr("llm_bawt.bot_slug_aliases.aliases_for", lambda conn, slug: [])
    effects = {}
    for name in ("_reload_bot_registry", "_reload_service_model_catalog",
                 "_invalidate_bot_instance_cache", "_clear_session_model_overrides"):
        effects[name] = Mock()
        monkeypatch.setattr(settings, name, effects[name])
    published = AsyncMock()
    monkeypatch.setattr(settings, "_publish_bot_profile_changed", published)
    bawthub_rows = AsyncMock(return_value={"status": "done", "removed": {}})
    monkeypatch.setattr(settings, "_remove_bawthub_rows", bawthub_rows)
    monkeypatch.setattr(settings, "_end_voice_calls", AsyncMock())
    execute = Mock(return_value={"slug": "source", "deleted_rows": {"sessions": 3}, "profile_deleted": True})
    monkeypatch.setattr(ex, "execute_bot_purge", execute)
    _bearer(monkeypatch, TokenCheck.OK)
    app = FastAPI()
    app.include_router(settings.router)
    with TestClient(app) as client:
        yield SimpleNamespace(client=client, store=store, effects=effects, published=published,
                              execute=execute, engine=engine, bawthub_rows=bawthub_rows)


def test_combined_delete_runs_one_guarded_transaction_then_refreshes(env):
    response = env.client.delete(f"/v1/bots/SOURCE/profile?purge=true&manifest_digest={DIGEST}")
    assert response.status_code == 200
    assert response.json() == {"success": True, "slug": "source", "purge": env.execute.return_value,
                               "bawthub_cleanup": {"status": "done", "removed": {}}}
    env.execute.assert_called_once_with(env.engine, "source", manifest_digest=DIGEST, delete_profile=True)
    env.store.delete.assert_not_called()  # the executor deletes the profile in its transaction
    env.bawthub_rows.assert_awaited_once_with("source", ANY)  # TASK-3403
    for effect in env.effects.values():
        effect.assert_called_once()
    env.published.assert_awaited_once()


def test_standalone_purge_requires_digest_and_keeps_profile(env):
    response = env.client.post(f"/v1/bots/source/purge-data?manifest_digest={DIGEST}")
    assert response.status_code == 200
    env.execute.assert_called_once_with(env.engine, "source", manifest_digest=DIGEST, delete_profile=False)
    env.store.delete.assert_not_called()


@pytest.mark.parametrize("error,status,code", [
    (ex.PurgeStale("A manifest_digest from a fresh purge preview is required", code="preview_required"), 409, "preview_required"),
    (ex.PurgeStale("changed"), 409, "stale_preview"),
    (ex.PurgeLocked("running", code="active"), 423, "active"),
    (ex.PurgeLocked("reserved", code="protected"), 423, "protected"),
    (ex.PurgeRefused("missing", code="not_found"), 404, "not_found"),
    (ex.PurgeRefused("aliases", code="aliases"), 409, "aliases"),
    (ex.PurgeUnavailable("PostgreSQL is unavailable"), 503, "unavailable"),
])
@pytest.mark.parametrize("path,method", [
    ("/v1/bots/source/profile?purge=true", "delete"),
    ("/v1/bots/source/purge-data", "post"),
])
def test_refusals_map_to_contract_and_leave_caches_alone(env, error, status, code, path, method):
    env.execute.side_effect = error
    response = getattr(env.client, method)(path)
    assert response.status_code == status
    detail = response.json()["detail"]
    assert detail["code"] == code and "Nothing was deleted" in detail["message"]
    env.store.delete.assert_not_called()
    for effect in env.effects.values():
        effect.assert_not_called()
    env.published.assert_not_awaited()


def test_legacy_purge_without_digest_reaches_the_guard(env):
    env.execute.side_effect = ex.PurgeStale("required", code="preview_required")
    assert env.client.delete("/v1/bots/source/profile?purge=true").status_code == 409
    assert env.client.post("/v1/bots/source/purge-data").status_code == 409
    assert all(call.kwargs["manifest_digest"] is None for call in env.execute.call_args_list)


def test_profile_only_delete_is_unchanged(env):
    # TASK-3321: a bare DELETE never reaches the purge, whatever the bot's age,
    # so an open old tab's "Delete profile only" can't erase a young real bot.
    response = env.client.delete("/v1/bots/source/profile")
    assert response.status_code == 200
    assert response.json() == {"success": True, "slug": "source",
                               "bawthub_cleanup": {"status": "done", "removed": {}}}
    env.execute.assert_not_called()
    # TASK-2044: without a purge the data is retained, so privacy tags stay.
    env.store.delete.assert_called_once_with("source", drop_privacy_tags=False)
    # TASK-3536: BawtHub keeps its rows too, but unassigns the bot's open cards.
    env.bawthub_rows.assert_awaited_once_with("source", ANY, keep_data=True)


def test_delete_runs_blocking_db_work_off_the_event_loop(env):
    """TASK-2801: the purge and the plain delete must not run on the loop thread."""
    import threading

    seen = {}
    loop_thread = {}

    async def record_loop(*_a, **_k):
        loop_thread["id"] = threading.get_ident()

    env.published.side_effect = record_loop
    env.execute.side_effect = lambda *a, **k: seen.setdefault("purge", threading.get_ident()) and {"slug": "source"}
    env.store.delete.side_effect = lambda *a, **k: seen.setdefault("delete", threading.get_ident()) or True

    assert env.client.delete(f"/v1/bots/source/profile?purge=true&manifest_digest={DIGEST}").status_code == 200
    assert seen["purge"] != loop_thread["id"]
    assert env.client.delete("/v1/bots/source/profile").status_code == 200
    assert seen["delete"] != loop_thread["id"]


def test_throwaway_delete_purges_in_one_call(env):
    """TASK-3321: explicit throwaway=true takes the data too, with no preview."""
    response = env.client.delete("/v1/bots/source/profile?throwaway=true")
    assert response.status_code == 200
    assert response.json()["purge"]["deleted_rows"] == {"sessions": 3}
    env.execute.assert_called_once_with(env.engine, "source", manifest_digest=None, delete_profile=True,
                                        throwaway=True)
    env.store.delete.assert_not_called()
    env.published.assert_awaited_once()
    env.bawthub_rows.assert_awaited_once_with("source", ANY)  # TASK-3403


def test_throwaway_delete_ignores_a_digest(env):
    env.client.delete(f"/v1/bots/source/profile?throwaway=true&manifest_digest={DIGEST}")
    assert env.execute.call_args.kwargs["manifest_digest"] is None


def test_throwaway_delete_of_an_older_bot_deletes_nothing(env):
    env.execute.side_effect = ex.NotThrowaway("source is older than 48h")
    response = env.client.delete("/v1/bots/source/profile?throwaway=true")
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "not_throwaway"
    env.store.delete.assert_not_called()
    env.published.assert_not_awaited()
    env.bawthub_rows.assert_not_awaited()


def test_purge_and_throwaway_together_are_rejected(env):
    response = env.client.delete(f"/v1/bots/source/profile?purge=true&throwaway=true&manifest_digest={DIGEST}")
    assert response.status_code == 422
    env.execute.assert_not_called()
    env.store.delete.assert_not_called()


def test_plain_delete_of_a_disposable_bot_takes_its_data(env, monkeypatch):
    """TASK-3327: an agent's signed delete of its young test bot needs no flag."""
    monkeypatch.setattr(settings, "_is_disposable", lambda config, slug: slug == "source")
    monkeypatch.setattr(settings, "open_task_turn_context", lambda _cap: SimpleNamespace(bot_id="agent"))
    response = env.client.delete("/v1/bots/source/profile", headers={settings.TASK_TURN_CONTEXT_HEADER: "signed"})
    assert response.status_code == 200
    assert response.json()["purge"]["deleted_rows"] == {"sessions": 3}
    env.execute.assert_called_once_with(env.engine, "source", manifest_digest=None, delete_profile=True,
                                        throwaway=True)
    env.store.delete.assert_not_called()


def test_plain_delete_of_an_owner_bot_keeps_its_data(env, monkeypatch):
    monkeypatch.setattr(settings, "_is_disposable", lambda config, slug: False)
    assert env.client.delete("/v1/bots/source/profile").json()["success"] is True
    env.execute.assert_not_called()
    env.store.delete.assert_called_once_with("source", drop_privacy_tags=False)


def test_previewed_purge_never_turns_into_a_throwaway(env, monkeypatch):
    monkeypatch.setattr(settings, "_is_disposable", lambda config, slug: True)
    env.client.delete(f"/v1/bots/source/profile?purge=true&manifest_digest={DIGEST}")
    env.execute.assert_called_once_with(env.engine, "source", manifest_digest=DIGEST, delete_profile=True)


@pytest.mark.parametrize("query,signed", [
    ("purge=false", True), ("", False), ("user_id=owner", False), ("user_id=bot:fixture", False)])
def test_profile_only_intent_keeps_a_test_bots_data(env, monkeypatch, query, signed):
    """TASK-3327: purge=false, or any unsigned delete (any UI version, the service
    client, a user_id that only looks like a bot), never takes the data."""
    disposable = Mock(return_value=True)
    monkeypatch.setattr(settings, "_is_disposable", disposable)
    monkeypatch.setattr(settings, "open_task_turn_context", lambda _cap: SimpleNamespace(bot_id="agent"))
    headers = {settings.TASK_TURN_CONTEXT_HEADER: "signed"} if signed else {}
    response = env.client.delete(f"/v1/bots/source/profile?{query}", headers=headers)
    assert response.json()["success"] is True
    env.execute.assert_not_called()
    disposable.assert_not_called()


def test_a_signed_agent_delete_purges_its_test_bot_even_with_a_user(env, monkeypatch):
    monkeypatch.setattr(settings, "_is_disposable", lambda config, slug: True)
    monkeypatch.setattr(settings, "open_task_turn_context", lambda _cap: SimpleNamespace(bot_id="agent"))
    response = env.client.delete("/v1/bots/source/profile?user_id=owner",
                                 headers={settings.TASK_TURN_CONTEXT_HEADER: "signed"})
    assert response.status_code == 200 and "purge" in response.json()


def test_a_refused_implicit_purge_deletes_nothing(env, monkeypatch):
    monkeypatch.setattr(settings, "_is_disposable", lambda config, slug: True)
    monkeypatch.setattr(settings, "open_task_turn_context", lambda _cap: SimpleNamespace(bot_id="agent"))
    env.execute.side_effect = ex.PurgeLocked("running", code="active")
    response = env.client.delete("/v1/bots/source/profile", headers={settings.TASK_TURN_CONTEXT_HEADER: "signed"})
    assert response.status_code == 423
    env.store.delete.assert_not_called()


@pytest.mark.parametrize("signed,user_id,expected", [
    (True, "owner", "bot"),
    (True, None, "bot"),
    (False, "owner", "user"),
    (False, "bot:fixture", "user"),  # an audit-label lookalike is not a signature
    (False, None, "api"),
])
def test_created_via_records_how_the_bot_was_created(monkeypatch, signed, user_id, expected):
    monkeypatch.setattr(settings, "open_task_turn_context", lambda _cap: SimpleNamespace(bot_id="agent"))
    request = SimpleNamespace(headers={settings.TASK_TURN_CONTEXT_HEADER: "signed"} if signed else {})
    assert settings._created_via(request, user_id) == expected
    assert settings._created_via(request, user_id, True) == ("test" if signed else expected)


@pytest.mark.parametrize("query, signed, disposable, allowed", [
    ("throwaway=true", True, True, True),    # bawt-testbot
    ("throwaway=true", True, False, False),  # a person's bot, however new
    ("", True, True, True),                  # a test bot an agent made
    ("", True, False, False),                # anyone else's bot
    ("purge=false", True, True, False),
    (f"purge=true&manifest_digest={DIGEST}", True, True, False),
    ("throwaway=true", False, True, False),  # an API key alone, or nothing
])
def test_without_the_service_token_a_bot_deletes_only_a_test_bot(
        env, monkeypatch, query, signed, disposable, allowed):
    """TASK-3999: any API key could delete any bot with its data."""
    _bearer(monkeypatch, TokenCheck.INVALID)
    monkeypatch.setattr(service_auth.bot_admin_access, "is_enabled", lambda: False)
    monkeypatch.setattr(settings, "_is_disposable", lambda config, slug: disposable)
    monkeypatch.setattr(settings, "open_task_turn_context", lambda _cap: SimpleNamespace(bot_id="agent"))
    headers = {settings.TASK_TURN_CONTEXT_HEADER: "signed"} if signed else {}
    response = env.client.delete(f"/v1/bots/source/profile?{query}", headers=headers)
    assert response.status_code == (200 if allowed else 401)
    assert env.execute.called is allowed
    env.store.delete.assert_not_called()


def test_an_invalid_signature_is_refused(env):
    response = env.client.delete("/v1/bots/source/profile", headers={settings.TASK_TURN_CONTEXT_HEADER: "forged"})
    assert response.status_code == 403
    env.execute.assert_not_called()
    env.store.delete.assert_not_called()


def test_bawthub_cleanup_gets_the_time_the_delete_began(env):
    """TASK-3403: BawtHub keeps rows a bot recreated under the slug makes later."""
    from datetime import datetime, timezone
    before = datetime.now(timezone.utc)
    env.client.delete("/v1/bots/source/profile?throwaway=true")
    started = datetime.fromisoformat(env.bawthub_rows.await_args.args[1])
    assert before <= started <= datetime.now(timezone.utc)


def test_retry_bawthub_cleanup_for_a_deleted_bot(env):
    env.store.get.return_value = None
    response = env.client.post("/v1/bots/source/bawthub-cleanup?before=2026-12-17T16:00:00%2B00:00")
    assert response.status_code == 200
    assert response.json() == {"slug": "source", "bawthub_cleanup": {"status": "done", "removed": {}}}
    env.bawthub_rows.assert_awaited_once_with("source", "2026-12-17T16:00:00+00:00", keep_data=False)


def test_retry_bawthub_cleanup_refuses_a_live_bot(env):
    response = env.client.post("/v1/bots/source/bawthub-cleanup?before=2026-12-17T16:00:00%2B00:00")
    assert response.status_code == 409
    env.bawthub_rows.assert_not_awaited()


def test_retry_bawthub_cleanup_needs_a_time(env):
    env.store.get.return_value = None
    assert env.client.post("/v1/bots/source/bawthub-cleanup?before=soon").status_code == 422
    env.bawthub_rows.assert_not_awaited()
