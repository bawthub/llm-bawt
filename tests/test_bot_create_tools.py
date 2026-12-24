"""bots_create and bots_role_create: what they send, refuse and report (TASK-4080)."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from llm_bawt.mcp_server import bot_create_tools as tools
from llm_bawt.mcp_server import bot_grant_tools, bot_profile_tools
from llm_bawt.service.schemas import BotCreateRequest, BotTagCreateRequest
from llm_bawt.task_turn_context import TaskTurnContextError

CREATOR = {"slug": "fixture-caller", "agent_backend": "fixture-harness", "bot_type": "agent",
           "default_model": "fixture-model-a", "endpoint_id": 1, "harness": "fixture-harness"}


class _Response:
    def __init__(self, status_code, body):
        self.status_code, self._body, self.text = status_code, body, json.dumps(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        assert self.status_code < 400


@pytest.fixture
def app(monkeypatch):
    rig = SimpleNamespace(calls=[], answers={})

    async def request(method, path, body, _capability):
        rig.calls.append((method, path, body))
        return rig.answers.get(path) or _Response(200, {**body, "slug": body.get("slug", "researcher")})

    async def profile(_method, _slug, _body=None):
        return _Response(200, CREATOR)

    async def picker(_backend):
        return [{"id": 2, "model_key": "fixture-model-b", "harness": "fixture-proxy"}]

    monkeypatch.setattr(tools, "current_task_turn_context", lambda: SimpleNamespace(bot_id="fixture-caller"))
    monkeypatch.setattr(tools, "request_profile", profile)
    monkeypatch.setattr(tools, "_protected_roles", lambda: frozenset({"fixture_manager"}))
    monkeypatch.setattr(bot_profile_tools, "_picker_endpoints", picker)
    monkeypatch.setattr(bot_grant_tools, "current_task_turn_capability", lambda: "signed")
    monkeypatch.setattr(bot_grant_tools, "_request", request)
    return rig


def _create(**kwargs):
    return json.loads(asyncio.run(tools.bots_create(
        **{"name": "Paper Reader", "system_prompt": "You are Paper Reader.", **kwargs})))


def _role(**kwargs):
    return json.loads(asyncio.run(tools.bots_role_create(
        **{"name": "Field Researcher", "description": "Finds things out.",
           "instructions": "Cite sources.", **kwargs})))


def test_a_new_bot_runs_like_its_creator(app):
    result = _create(tags=["fixture_role"], description="Reads papers.", avatar="📄")

    assert result["created"]["slug"] == "paper-reader"
    ((method, path, body),) = app.calls
    assert (method, path) == ("POST", "/v1/bots")
    # The app refuses unknown fields, so the body must be one it accepts.
    sent = BotCreateRequest(**body)
    assert (sent.name, sent.tags, sent.avatar, sent.uses_tools) == ("Paper Reader", ["fixture_role"], "📄", True)
    assert {k: body[k] for k in CREATOR if k != "slug"} == {k: v for k, v in CREATOR.items() if k != "slug"}


def test_another_model_comes_from_the_creators_picker(app):
    _create(endpoint_id=2)
    body = app.calls[0][2]
    assert (body["default_model"], body["endpoint_id"], body["harness"]) == ("fixture-model-b", 2, "fixture-proxy")

    assert _create(endpoint_id=99)["error"] == "unknown_endpoint"
    assert len(app.calls) == 1


@pytest.mark.parametrize(("tags", "error"), [
    (["private"], "private_tag_locked"), (["fixture_manager"], "tag_locked"),
    ([" fixture_manager "], "tag_locked")])
def test_tags_only_a_person_can_give_are_refused_before_anything_is_sent(app, tags, error):
    assert _create(tags=tags)["error"] == error
    assert app.calls == []


def test_the_apps_reason_reaches_the_bot(app):
    app.answers["/v1/bots"] = _Response(409, {"detail": "Bot 'paper-reader' already exists"})
    assert _create() == {"error": "rejected", "message": "Bot 'paper-reader' already exists", "status_code": 409}


def test_a_role_and_its_instructions_are_one_write_without_capabilities(app):
    assert _role()["created"]["slug"] == "field_researcher"

    ((method, path, body),) = app.calls
    assert (method, path) == ("POST", "/v1/bot-tags")
    sent = BotTagCreateRequest(**body)
    assert (sent.capabilities, sent.instructions, sent.updated_by) == (
        [], "Cite sources.", "bot:fixture-caller")


def test_a_refused_role_reports_the_apps_reason_and_sends_nothing_more(app):
    app.answers["/v1/bot-tags"] = _Response(409, {"detail": "tag 'field_researcher' already exists"})
    assert _role()["message"] == "tag 'field_researcher' already exists"
    assert len(app.calls) == 1


@pytest.mark.parametrize("call", [_create, _role])
def test_an_unsigned_call_creates_nothing(app, monkeypatch, call):
    def unsigned():
        raise TaskTurnContextError("unsigned")

    monkeypatch.setattr(tools, "current_task_turn_context", unsigned)
    assert call()["error"] == "unauthorized"
    assert app.calls == []


@pytest.mark.parametrize("avatar, locked, refused", [
    ("http://192.0.2.7/relay/0?turn=off", True, True),
    (" https://example.test/a.png", True, True),
    ("http://192.0.2.7/a.png", False, False),
    ("📄", True, False),
    ("data:image/png;base64,AAAA", True, False),
])
def test_a_locked_bot_cant_have_the_app_fetch_an_avatar(app, monkeypatch, avatar, locked, refused):
    """TASK-4073: the app requests a web avatar from the home network."""
    monkeypatch.setattr("llm_bawt.computer_access.tools_held", lambda: locked)
    result = _create(avatar=avatar)
    assert (result.get("error") == "computer_access_off") is refused
    assert bool(app.calls) is not refused  # a refusal saves nothing
