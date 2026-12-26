"""TASK-4313: without admin, a person deletes only a summary of their own chat."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_bawt.api_auth.middleware import WEB_SERVER
from llm_bawt.bawthub_auth import TokenCheck
from llm_bawt.service.routes import history_summaries, service_auth
from llm_bawt.service.routes.service_auth import WEB_ADMIN_HEADER, WEB_USER_HEADER
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)
from tests.test_forget_owner_scope_pg import backend  # noqa: F401  (fixture)
from tests.test_signed_in_reads_pg import people  # noqa: F401  (fixture)

pytestmark = pytest.mark.integration

ALICE = {WEB_USER_HEADER: "alice"}
ADMIN = {WEB_USER_HEADER: "carol", WEB_ADMIN_HEADER: "1"}


@pytest.fixture(params=[WEB_SERVER, None], ids=["web-key", "api-auth-off"])
def rig(request, backend, people, monkeypatch):  # noqa: F811
    """The route behind BawtHub's bearer, with and without the web server's own API key."""
    with backend.engine.begin() as conn:
        for made in people.values():
            conn.execute(text("UPDATE messages SET summarized = TRUE WHERE id = ANY(:ids)"), {"ids": made.said})
            conn.execute(text("UPDATE messages SET summary_metadata = CAST(:m AS jsonb) WHERE id = :i"),
                         {"m": json.dumps({"message_ids": made.said}), "i": made.summary})
    cached = Mock()
    service = SimpleNamespace(config=backend.config, _default_bot=backend.bot_id,
                              _llm_bawt_cache={("model", backend.bot_id, "alice"): cached})
    monkeypatch.setattr(history_summaries, "get_service", lambda: service)
    monkeypatch.setattr(service_auth, "service_token_source",
                        lambda: SimpleNamespace(check=lambda sent: TokenCheck.OK if sent == "Bearer good"
                                                else TokenCheck.INVALID))
    app = FastAPI()

    @app.middleware("http")
    async def principal(http: Request, call_next):
        http.state.api_principal = request.param
        return await call_next(http)

    app.include_router(history_summaries.delete_router)

    def delete(caller, summary_id):
        response = TestClient(app).delete(f"/v1/history/summary/{summary_id}", params={"bot_id": backend.bot_id},
                                          headers={"Authorization": "Bearer good", **caller})
        assert response.status_code == 200, response.text
        return response.json()

    def state():
        with backend.engine.connect() as conn:
            return {r.id: r.summarized for r in conn.execute(
                text(f"SELECT id, summarized FROM {backend._messages_table_name}"))}

    return SimpleNamespace(delete=delete, state=state, cached=cached)


def test_your_own_summary_goes_and_its_messages_come_back(rig, people):  # noqa: F811
    mine = people["alice"]
    answer = rig.delete(ALICE, mine.summary)
    assert (answer["success"], answer["messages_restored"]) == (True, 4)
    after = rig.state()
    assert mine.summary not in after and not any(after[mid] for mid in mine.said)
    assert people["bob"].summary in after and all(after[mid] for mid in people["bob"].said)
    rig.cached.invalidate_history_cache.assert_called_once()


def test_someone_elses_summary_is_answered_like_one_that_does_not_exist(rig, people):  # noqa: F811
    before, theirs = rig.state(), people["bob"].summary
    missing = "0" * 36
    for wanted, absent in ((theirs, missing), (theirs[:12], missing[:12])):
        refused, unknown = rig.delete(ALICE, wanted), rig.delete(ALICE, absent)
        assert refused["success"] is False
        assert json.dumps(refused).replace(wanted, "ID") == json.dumps(unknown).replace(absent, "ID")
    assert rig.state() == before
    rig.cached.invalidate_history_cache.assert_not_called()


@pytest.mark.parametrize("caller", [ADMIN, {}], ids=["admin", "bot-or-internal"])
def test_an_admin_and_internal_callers_still_delete_anyones(rig, people, caller):  # noqa: F811
    for made in people.values():
        assert rig.delete(caller, made.summary)["success"] is True
        assert made.summary not in rig.state()


def test_a_blank_name_reaches_nothing(rig, people):  # noqa: F811
    assert rig.delete({WEB_USER_HEADER: ""}, people["alice"].summary)["success"] is False
