"""TASK-4204: without admin, a signed-in person reaches only their own records.

Each route is asked as two people, an admin, and a bot or internal caller.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlmodel import Session

from llm_bawt.api_auth.middleware import WEB_SERVER
from llm_bawt.approvals.models import ToolApprovalDecision
from llm_bawt.approvals.policy_store import ToolApprovalPolicyStore
from llm_bawt.profiles import EntityType, ProfileManager
from llm_bawt.runtime_settings import RuntimeSettingsStore
from llm_bawt.service import turn_abort
from llm_bawt.service.changed_files.store import ChangedFileInput
from llm_bawt.service.routes import approval_policies, chat, profiles, settings, turn_logs, turn_tasks
from llm_bawt.service.routes.service_auth import WEB_ADMIN_HEADER, WEB_USER_HEADER
from llm_bawt.service.turn_logs import TurnLogStore
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration

BOT = "own-or-admin-bot"
PEOPLE = ("alice", "bob")
#: How each caller reaches llm-bawt, and whose records they may see.
CALLERS = {
    "alice": ({WEB_USER_HEADER: "alice"}, {"alice"}),
    "bob": ({WEB_USER_HEADER: "bob"}, {"bob"}),
    "admin": ({WEB_USER_HEADER: "carol", WEB_ADMIN_HEADER: "1"}, set(PEOPLE)),
    "bot": ({}, set(PEOPLE)),
}


@pytest.fixture
def rig(private_app_pg, monkeypatch, tmp_path):  # noqa: F811
    config = private_app_pg
    monkeypatch.setenv("LLM_BAWT_DIFFBLOBS_FS_ROOT", str(tmp_path))
    monkeypatch.setenv("LLM_BAWT_STORAGE_BACKEND", "fs")
    store = TurnLogStore(config)
    service = SimpleNamespace(config=config, _turn_log_store=store)
    for module in (approval_policies, chat, profiles, settings, turn_logs, turn_tasks):
        monkeypatch.setattr(module, "get_service", lambda: service)
    people = ProfileManager(config)
    policies = ToolApprovalPolicyStore(config)
    runtime = RuntimeSettingsStore(config)
    monkeypatch.setattr(profiles, "get_profile_manager", lambda _: people)
    monkeypatch.setattr(approval_policies, "get_tool_approval_policy_store", lambda _: policies)
    monkeypatch.setattr(settings, "get_runtime_settings_store", lambda _: runtime)
    app = FastAPI()

    @app.middleware("http")
    async def web_server(request: Request, call_next):
        if request.headers.get(WEB_USER_HEADER):
            request.state.api_principal = WEB_SERVER
        return await call_next(request)

    for module in (approval_policies, chat, profiles, settings, turn_logs, turn_tasks):
        app.include_router(module.router)
    client = TestClient(app)
    turns = {}
    with store.engine.begin() as conn:
        conn.execute(text("DELETE FROM turn_logs WHERE bot_id=:b"), {"b": BOT})
        conn.execute(text("DELETE FROM tool_approval_decisions"))
        for person in PEOPLE:
            turns[person] = f"turn-{uuid.uuid4().hex}"
            conn.execute(text("""
                INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,
                                       response_text, task_ref)
                VALUES (:id, now(), '/test', true, :bot, :person, 'streaming', '', '', 'TASK-7')
            """), {"id": turns[person], "bot": BOT, "person": person})
    for person in PEOPLE:
        people.get_or_create_profile(EntityType.USER, person)
        people.update_profile(EntityType.USER, person, email=f"{person}@example.com")
        people.set_attribute(EntityType.USER, person, "fact", "town", f"{person} town")
        runtime.set_value("user", person, "time_zone", "Etc/UTC")
        store._changed_files_store().save_turn_files(
            turn_id=turns[person], bot_id=BOT, user_id=person, trigger_message_id=f"msg-{person}",
            files=[ChangedFileInput(repo_key="repo", repo_label="repo", path="a.py", change_kind="modified",
                                    before=b"old\n", after=b"new\n")])
        with Session(store.engine) as session:
            session.add(ToolApprovalDecision(
                backend="x", tool_name="Bash", action="deny", severity="high", subject="s",
                bundle_etag="e", invocation_hash=uuid.uuid4().hex, bot_id=BOT, user_id=person))
            session.commit()
    people.get_or_create_profile(EntityType.BOT, BOT)
    people.set_attribute(EntityType.BOT, BOT, "fact", "town", "bot town")

    def ask(caller, path, method="GET", **kwargs):
        return client.request(method, path, headers=CALLERS[caller][0], **kwargs)

    return SimpleNamespace(ask=ask, turns=turns, store=store)


@pytest.mark.parametrize("caller", CALLERS)
def test_profiles_and_their_attributes(rig, caller):
    seen = CALLERS[caller][1]
    listed = rig.ask(caller, "/v1/profiles").json()
    users = {p["entity_id"] for p in listed["profiles"] if p["entity_type"] == "user"}
    assert users & set(PEOPLE) == seen
    assert BOT in {p["entity_id"] for p in listed["profiles"] if p["entity_type"] == "bot"}
    attributes = rig.ask(caller, "/v1/profiles/attribute?key=town").json()
    # A bot's attributes go into its instructions, so a non-admin gets neither the rows nor their count.
    bots = set() if caller in PEOPLE else {"bot town"}
    assert {a["value"] for a in attributes["attributes"]} == {f"{person} town" for person in seen} | bots
    assert attributes["total_count"] == len(seen) + len(bots)
    for person in PEOPLE:
        status = 200 if person in seen else 404
        for path in (f"/v1/profiles/user/{person}", f"/v1/profiles/{person}", f"/v1/profiles/user/{person.upper()}"):
            assert rig.ask(caller, path).status_code == status, path
        found = rig.ask(caller, f"/v1/profiles/lookup?email={person}@example.com").json()
        assert found["found"] is (person in seen)
        assert found["entity_id"] == (person if person in seen else None)
    assert rig.ask(caller, f"/v1/profiles/bot/{BOT}").status_code == 200


@pytest.mark.parametrize("caller", CALLERS)
def test_settings_decisions_and_turn_tasks(rig, caller):
    seen = CALLERS[caller][1]
    rows = rig.ask(caller, "/v1/settings/all?key=time_zone").json()
    assert {r["scope_id"] for r in rows["settings"] if r["scope_type"] == "user"} == seen
    decisions = rig.ask(caller, "/v1/tool-approval-decisions").json()
    assert {d["user_id"] for d in decisions["decisions"]} == seen
    assert decisions["total"] == len(seen)
    found = rig.ask(caller, f"/v1/turn-tasks?bot={BOT}").json()["turns"]
    assert {t["turn_id"] for t in found} == {rig.turns[person] for person in seen}


@pytest.mark.parametrize("caller", CALLERS)
def test_changed_files(rig, caller):
    seen = CALLERS[caller][1]
    for person in PEOPLE:
        turn = rig.turns[person]
        content = rig.ask(caller, f"/v1/turn-changed-files/{turn}/content?repo_key=repo&path=a.py")
        assert content.status_code == (200 if person in seen else 404)
        summary = rig.ask(caller, f"/v1/turn-changed-files?turn_id={turn}").json()["turn"]
        assert len(summary["files"]) == (person in seen)
    by_message = rig.ask(caller, "/v1/turn-changed-files?message_ids=msg-alice,msg-bob").json()["by_message"]
    assert set(by_message) == {f"msg-{person}" for person in seen}


@pytest.mark.parametrize("caller", CALLERS)
def test_only_your_own_turn_can_be_stopped(rig, caller, monkeypatch):
    stopped = []

    async def abort(_service, turn, **_):
        stopped.append(turn.user_id)
        return "aborted:unbound"

    monkeypatch.setattr(turn_abort, "abort_turn", abort)
    seen = CALLERS[caller][1]
    for person in PEOPLE:
        answer = rig.ask(caller, "/v1/chat/abort", "POST", json={"turn_id": rig.turns[person]})
        assert answer.status_code == (200 if person in seen else 403), answer.text
    assert set(stopped) == seen
