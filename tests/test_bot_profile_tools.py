"""bots_profile_patch: caller, target and compare-and-set contract (TASK-1521).

Also the model switch and protected roles (TASK-1818).

The app route is replaced by a recorder that answers like
``PATCH /v1/bots/{slug}/profile``; the route itself is covered against
PostgreSQL in ``test_bot_profile_patch_pg.py``.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from llm_bawt.bot_access import BotAccessError
from llm_bawt.mcp_server import bot_profile_tools as tools
from llm_bawt.mcp_server.server import mcp
from llm_bawt.task_turn_context import TaskTurnContext

TARGET = "fixture-target"
HIDDEN = "fixture-hidden"
CALLER = "fixture-caller"


class _Response:
    def __init__(self, status_code: int, body: dict):
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class _App:
    """Answers GET with ``profile`` and PATCH with ``patch`` (or the merged profile)."""

    def __init__(self, profile: dict, patch: _Response | None = None):
        self.profile = profile
        self.patch = patch
        self.calls: list[tuple[str, str, dict | None]] = []

    async def __call__(self, method, slug, body=None):
        self.calls.append((method, slug, body))
        if method == "GET":
            return _Response(200, self.profile)
        if self.patch is not None:
            return self.patch
        merged = dict(self.profile)
        merged.update({k: v for k, v in body.items()
                       if k in tools.ALLOWED_FIELDS | {tools.HARNESS}})
        return _Response(200, merged)

    @property
    def writes(self):
        return [body for method, _slug, body in self.calls if method == "PATCH"]


def _profile(**fields):
    return {"slug": TARGET, "name": "Target", "description": "old", "color": None,
            "system_prompt": "fixture", "tags": ["inactive"], "agent_backend": "fixture-harness",
            "default_model": "fixture-model-a", "endpoint_id": 1, "harness": "fixture-harness",
            **fields}


#: The picker list for the target's runtime: what GET /v1/models/catalog/endpoints answers.
ENDPOINTS = [
    {"id": 1, "model_key": "fixture-model-a", "harness": "fixture-harness",
     "eligibility": {"eligible": True}},
    {"id": 2, "model_key": "fixture-model-b", "harness": "fixture-proxy",
     "eligibility": {"eligible": True}},
    {"id": 3, "model_key": "fixture-model-c", "harness": "fixture-harness",
     "eligibility": {"eligible": False, "reason": "fixture route not connected"}},
]


@pytest.fixture
def rig(monkeypatch):
    turn = TaskTurnContext(session_id="s", turn_id="t", trigger_message_id="m",
                           bot_id=CALLER, user_id="fixture-user", issued_at=0)
    access = SimpleNamespace(partitions={TARGET: TARGET, HIDDEN: HIDDEN, CALLER: CALLER},
                             private_bots=frozenset({HIDDEN}))
    app = _App(_profile())

    async def resolve():
        return access

    monkeypatch.setattr(tools, "current_task_turn_context", lambda: turn)
    monkeypatch.setattr(tools, "_resolve_access", resolve)
    monkeypatch.setattr(tools, "request_profile", app)
    monkeypatch.setattr(tools, "_protected_roles", lambda: frozenset({"fixture-manager"}))
    monkeypatch.setattr(tools, "_registered_backends",
                        lambda: frozenset({"fixture-harness", "fixture-proxy"}))
    catalog_reads: list[str | None] = []

    async def picker(backend):
        catalog_reads.append(backend)
        return ENDPOINTS

    monkeypatch.setattr(tools, "_picker_endpoints", picker)
    return SimpleNamespace(app=app, access=access,
                           catalog_reads=catalog_reads)


def _call(**kwargs) -> dict:
    kwargs.setdefault("bot_id", TARGET)
    kwargs.setdefault("reason", "fixture reason")
    return json.loads(asyncio.run(tools.bots_profile_patch(**kwargs)))


def test_an_unsigned_call_is_refused_before_anything_is_read(monkeypatch):
    monkeypatch.setattr(tools, "_resolve_access", lambda: pytest.fail("policy read unsigned"))
    monkeypatch.setattr(tools, "request_profile", lambda *_a: pytest.fail("app reached unsigned"))

    assert _call(changes={"description": "x"})["error"] == "unauthorized"


def test_a_private_bot_and_an_unknown_bot_get_the_same_refusal(rig):
    hidden = _call(bot_id=HIDDEN, changes={"description": "x"})
    unknown = _call(bot_id="fixture-nobody", changes={"description": "x"})

    assert hidden == unknown == {"error": "access_denied", "message": "no such editable bot"}
    assert rig.app.calls == []


def test_a_private_bot_can_rename_itself_and_is_told_its_new_id(rig):
    rig.access.private_bots = frozenset({HIDDEN, CALLER})
    rig.app.profile = _profile(slug=CALLER, tags=["private"], renaming_to="lantern")

    renamed = _call(bot_id=CALLER, changes={"name": "Lantern"})

    assert renamed["changed"]["name"]["after"] == "Lantern" and renamed["new_bot_id"] == "lantern"
    assert _call(bot_id=CALLER, changes={"name": "X", "description": "y"})["error"] == "access_denied"
    assert _call(bot_id=HIDDEN, changes={"name": "X"})["error"] == "access_denied"
    assert len(rig.app.writes) == 1


def test_a_bot_whose_id_never_followed_its_name_can_be_renamed_to_the_same_name(rig):
    rig.app.profile = _profile(name="Lantern", renaming_to="lantern")

    assert _call(changes={"name": "Lantern"})["new_bot_id"] == "lantern"
    rig.app.profile = _profile(name="Fixture Target")
    assert _call(changes={"name": "Fixture Target"})["error"] == "no_change"


def test_a_bot_that_reads_back_private_is_refused(rig):
    rig.app.profile = _profile(tags=["private"])

    assert _call(changes={"description": "x"})["error"] == "access_denied"
    assert rig.app.writes == []


@pytest.mark.parametrize("tags", [["inactive", "private"], ["private"]])
def test_the_private_tag_cannot_be_added(rig, tags):
    assert _call(changes={"tags": tags})["error"] == "private_tag_locked"
    assert rig.app.writes == []


@pytest.mark.parametrize("field", ["harness", "bot_type", "include_in_global_search"])
def test_derived_and_privacy_fields_are_refused(rig, field):
    result = _call(changes={field: "x"})

    assert result["error"] == "field_not_allowed"
    assert rig.app.calls == []


@pytest.mark.parametrize("kwargs", [
    {"changes": {}}, {"changes": {"description": "x"}, "reason": " "},
    {"changes": {"tags": "inactive"}},
    {"changes": {"description": "x"}, "expected": {"color": None}},
])
def test_malformed_calls_are_refused(rig, kwargs):
    assert _call(**kwargs)["error"] == "invalid_request"
    assert rig.app.calls == []


def test_every_write_is_pinned_to_what_was_read_and_stamped_from_the_turn(rig):
    result = _call(changes={"description": "new", "color": "#123456"}, reason=" why ")

    assert rig.app.writes == [{
        "description": "new", "color": "#123456", "updated_by": f"bot:{CALLER}",
        "change_note": "why", "expected_tags": ["inactive"],
        "expected_fields": {"description": "old", "color": None}}]
    assert result == {
        "bot_id": TARGET, "updated_by": f"bot:{CALLER}", "reason": "why",
        "changed": {"description": {"before": "old", "after": "new"},
                    "color": {"before": None, "after": "#123456"}},
        "rollback": {"changes": {"description": "old", "color": None},
                     "expected": {"description": "new", "color": "#123456"}}}


def test_a_tag_write_pins_the_tag_set_and_sends_no_field_pin(rig):
    result = _call(changes={"tags": ["no_global_search", "inactive"]})

    assert rig.app.writes[0]["tags"] == ["no_global_search", "inactive"]
    assert rig.app.writes[0]["expected_tags"] == ["inactive"]
    assert "expected_fields" not in rig.app.writes[0]
    assert result["changed"] == {"tags": {"before": ["inactive"],
                                          "after": ["inactive", "no_global_search"]}}


def test_the_callers_expected_value_is_checked_and_sent(rig):
    stale = _call(changes={"description": "new"}, expected={"description": "older"})
    assert stale["error"] == "conflict" and stale["current"] == {"description": "old"}
    assert rig.app.writes == []

    _call(changes={"description": "new"}, expected={"description": "old"})
    assert rig.app.writes[0]["expected_fields"] == {"description": "old"}


def test_unchanged_fields_are_dropped_and_an_all_unchanged_call_writes_nothing(rig):
    assert _call(changes={"description": "old", "tags": ["inactive"]})["error"] == "no_change"
    assert rig.app.writes == []

    result = _call(changes={"description": "old", "color": "#123456"})
    assert set(result["changed"]) == {"color"}
    assert "description" not in rig.app.writes[0]


def test_a_conflict_from_the_app_passes_through(rig):
    rig.app.patch = _Response(409, {"detail": {
        "code": "fields_changed", "message": "changed", "current": {"description": "theirs"}}})

    result = _call(changes={"description": "new"})

    assert result == {"error": "conflict", "message": "changed", "code": "fields_changed",
                      "current": {"description": "theirs"}}


def test_a_bot_turned_private_between_read_and_write_is_access_denied(rig):
    rig.app.patch = _Response(409, {"detail": {
        "code": "tags_changed", "message": "changed", "current_tags": ["inactive", "private"]}})

    assert _call(changes={"description": "new"})["error"] == "access_denied"


def test_a_policy_outage_fails_closed(rig, monkeypatch):
    async def down():
        raise BotAccessError("policy_unavailable")

    monkeypatch.setattr(tools, "_resolve_access", down)

    assert _call(changes={"description": "x"})["error"] == "policy_unavailable"
    assert rig.app.calls == []


def test_the_catalog_summary_keeps_the_write_contract_inline():
    summary = mcp._tool_manager.get_tool("bots_profile_patch").description
    for words in ("compare-and-set", "409 writes nothing", "Private bots and own tags refused", "rollback"):
        assert words in summary


@pytest.mark.parametrize("target", [CALLER, f" {CALLER.upper()} "])
def test_a_caller_cannot_change_its_own_tags(rig, target):
    result = _call(bot_id=target, changes={"tags": ["coder"]})

    assert result["error"] == "self_tag_edit_refused"
    assert rig.app.calls == []


def test_a_caller_may_edit_its_own_other_fields(rig):
    result = _call(bot_id=CALLER, changes={"description": "new"})

    assert result["changed"] == {"description": {"before": "old", "after": "new"}}


@pytest.mark.parametrize("held, wanted", [
    (["inactive"], ["inactive", "fixture-manager"]),
    (["inactive", "fixture-manager"], ["inactive"]),
])
def test_a_grant_manager_role_cannot_be_added_or_removed(rig, held, wanted):
    """A bot that could hand out manager roles could ordain a peer that ordains it."""
    rig.app.profile = _profile(tags=held)

    result = _call(changes={"tags": wanted})

    assert result["error"] == "tag_locked"
    assert result["tags"] == ["fixture-manager"]
    assert rig.app.writes == []


def test_a_tag_write_that_keeps_a_held_manager_role_passes(rig):
    rig.app.profile = _profile(tags=["inactive", "fixture-manager"])

    result = _call(changes={"tags": ["fixture-manager", "no_global_search"]})

    assert result["changed"]["tags"]["after"] == ["fixture-manager", "no_global_search"]


def test_unreadable_protected_roles_fail_closed_for_a_tag_write(rig, monkeypatch):
    def down():
        raise RuntimeError("settings store down")

    monkeypatch.setattr(tools, "_protected_roles", down)

    assert _call(changes={"tags": ["no_global_search"]})["error"] == "unavailable"
    assert rig.app.writes == []
    assert _call(changes={"description": "new"})["changed"]


# --- Model switch (TASK-1818) ------------------------------------------------


def test_a_model_switcher_writes_exactly_what_a_picker_pick_writes(rig):
    result = _call(changes={"endpoint_id": 2}, reason="quota")

    assert rig.catalog_reads == ["fixture-harness"]
    assert rig.app.writes == [{
        "default_model": "fixture-model-b", "endpoint_id": 2, "harness": "fixture-proxy",
        "updated_by": f"bot:{CALLER}", "change_note": "quota", "expected_tags": ["inactive"],
        "expected_fields": {"default_model": "fixture-model-a", "endpoint_id": 1,
                            "harness": "fixture-harness"}}]
    assert result["changed"] == {
        "default_model": {"before": "fixture-model-a", "after": "fixture-model-b"},
        "endpoint_id": {"before": 1, "after": 2},
        "harness": {"before": "fixture-harness", "after": "fixture-proxy"}}
    # harness follows the endpoint, so the rollback names only the switch.
    assert result["rollback"] == {
        "changes": {"default_model": "fixture-model-a", "endpoint_id": 1},
        "expected": {"default_model": "fixture-model-b", "endpoint_id": 2}}


def test_the_rollback_of_a_model_switch_is_itself_a_valid_switch(rig):
    rollback = _call(changes={"endpoint_id": 2})["rollback"]
    rig.app.profile = _profile(default_model="fixture-model-b", endpoint_id=2,
                               harness="fixture-proxy")

    undone = _call(**rollback)

    assert undone["changed"]["endpoint_id"] == {"before": 2, "after": 1}
    assert rig.app.writes[-1]["harness"] == "fixture-harness"


def test_a_matching_default_model_is_accepted_with_its_endpoint(rig):
    result = _call(changes={"endpoint_id": 2, "default_model": "fixture-model-b"})

    assert result["changed"]["endpoint_id"]["after"] == 2


def test_switching_a_model_needs_no_role(rig, monkeypatch):
    """TASK-3746: no tag or setting is consulted for the caller."""
    monkeypatch.setattr(tools, "_global_settings", lambda: pytest.fail("no setting gates a model switch"))

    assert _call(changes={"endpoint_id": 2})["changed"]["endpoint_id"]["after"] == 2


def test_a_bot_may_switch_its_own_model(rig):
    rig.app.profile = _profile(slug=CALLER)

    assert _call(bot_id=CALLER, changes={"endpoint_id": 2})["changed"]["endpoint_id"]["after"] == 2


@pytest.mark.parametrize("changes, error", [
    ({"endpoint_id": 99}, "unknown_endpoint"),
    ({"endpoint_id": 2, "default_model": "fixture-model-a"}, "model_endpoint_mismatch"),
    ({"endpoint_id": 3}, "endpoint_ineligible"),
])
def test_a_switch_the_catalog_refuses_writes_nothing(rig, changes, error):
    assert _call(changes=changes)["error"] == error
    assert rig.app.writes == []


@pytest.mark.parametrize("changes", [
    {"default_model": "fixture-model-b"}, {"endpoint_id": "2"}, {"endpoint_id": True},
    {"endpoint_id": 2, "default_model": 5},
])
def test_malformed_model_switches_are_refused_before_anything_is_read(rig, changes):
    assert _call(changes=changes)["error"] == "invalid_request"
    assert rig.app.calls == [] and rig.catalog_reads == []


def test_an_unreadable_catalog_fails_closed(rig, monkeypatch):
    async def down(_backend):
        raise RuntimeError("catalog down")

    monkeypatch.setattr(tools, "_picker_endpoints", down)

    assert _call(changes={"endpoint_id": 2})["error"] == "unavailable"
    assert rig.app.writes == []


@pytest.mark.parametrize("changes", [
    {"endpoint_id": None}, {"endpoint_id": None, "default_model": None},
    {"endpoint_id": None, "default_model": "fixture-model-a"},
])
def test_a_null_endpoint_is_refused_because_the_route_has_no_model_clear(rig, changes):
    result = _call(changes=changes)

    assert result["error"] == "invalid_request" and "not cleared" in result["message"]
    assert rig.app.calls == [] and rig.catalog_reads == []


@pytest.mark.parametrize("harness", ["chat", "claude-code", "claude-proxy", "codex"])
def test_the_profile_route_refuses_a_null_endpoint_on_every_harness(harness):
    """Route-level pin for the refusal above: PATCH /v1/bots/{slug}/profile
    validates through this function, which 422s without an integer endpoint."""
    from fastapi import HTTPException

    from llm_bawt.service.routes import bot_profile_validation as validation

    with pytest.raises(HTTPException) as exc:
        validation._validate_model_endpoint(
            {"slug": "fixture-bot", "harness": harness, "endpoint_id": None, "default_model": None})
    assert exc.value.status_code == 422


def test_a_model_switch_of_a_private_bot_is_refused(rig):
    assert _call(bot_id=HIDDEN, changes={"endpoint_id": 2})["error"] == "access_denied"
    rig.app.profile = _profile(tags=["private"])
    assert _call(changes={"endpoint_id": 2})["error"] == "access_denied"
    assert rig.app.writes == []


def test_a_stale_model_switch_is_a_conflict(rig):
    stale = _call(changes={"endpoint_id": 2}, expected={"endpoint_id": 7})
    assert stale["error"] == "conflict" and stale["current"] == {"endpoint_id": 1}
    assert rig.app.writes == []

    rig.app.patch = _Response(409, {"detail": {
        "code": "fields_changed", "message": "changed", "current": {"endpoint_id": 3}}})
    raced = _call(changes={"endpoint_id": 2})
    assert raced["error"] == "conflict" and raced["code"] == "fields_changed"


@pytest.mark.parametrize("held, wanted", [
    (["inactive"], ["inactive", "fixture-coordinator"]),
    (["inactive", "fixture-coordinator"], ["inactive"]),
])
def test_a_coordinator_role_can_be_added_or_removed(rig, monkeypatch, held, wanted):
    """TASK-3353: only grant tags stay locked; coordinator-style roles are editable."""
    monkeypatch.setattr(tools, "_protected_roles", lambda: frozenset({"fixture-manager"}))
    rig.app.profile = _profile(tags=held)

    result = _call(changes={"tags": wanted})

    assert result["changed"]["tags"]["after"] == sorted(wanted)


def test_protected_roles_are_only_grant_manager_roles(monkeypatch):
    from llm_bawt.bot_tags import grants

    monkeypatch.setattr(tools, "_global_settings", lambda: {
        grants.MANAGER_CAPABILITY_SETTING: "fixture-manage"})
    monkeypatch.setattr(grants, "manager_roles", lambda _conn, cap, **_kw: frozenset({"fixture-manager"}))
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _cfg: _Engine())

    assert tools._protected_roles() == {"fixture-manager"}


def test_an_unset_manager_capability_protects_nothing(monkeypatch):
    monkeypatch.setattr(tools, "_global_settings", lambda: {})
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine",
                        lambda _cfg: pytest.fail("no capability configured, nothing to read"))

    assert tools._protected_roles() == frozenset()


# --- agent runtime (TASK-1581) ---


def test_agent_backend_config_is_a_pinned_full_replace(rig):
    rig.app.profile = _profile(agent_backend_config={"effort": "high"})
    out = _call(changes={"agent_backend_config": {"effort": "low"}})

    assert out["changed"] == {"agent_backend_config": {"before": {"effort": "high"},
                                                       "after": {"effort": "low"}}}
    (write,) = rig.app.writes
    assert write["agent_backend_config"] == {"effort": "low"}
    assert write["expected_fields"] == {"agent_backend_config": {"effort": "high"}}
    assert out["rollback"] == {"changes": {"agent_backend_config": {"effort": "high"}},
                               "expected": {"agent_backend_config": {"effort": "low"}}}


def test_a_stale_agent_backend_config_is_a_conflict_and_writes_nothing(rig):
    rig.app.profile = _profile(agent_backend_config={"effort": "high"})
    out = _call(changes={"agent_backend_config": {"effort": "low"}},
                expected={"agent_backend_config": {"effort": "medium"}})

    assert out["error"] == "conflict"
    assert out["current"] == {"agent_backend_config": {"effort": "high"}}
    assert rig.app.writes == []


def test_a_config_the_app_refuses_passes_the_400_through(rig):
    rig.app.patch = _Response(400, {"detail": "skill_bundle is no longer supported; use skill assignments"})
    out = _call(changes={"agent_backend_config": {"skill_bundle": "tenant"}})

    assert out["error"] == "rejected"
    assert out["detail"] == "skill_bundle is no longer supported; use skill assignments"


def test_a_backend_switch_picks_from_the_new_runtimes_catalog(rig):
    out = _call(changes={"agent_backend": " Fixture-Proxy ", "endpoint_id": 2})

    assert rig.catalog_reads == ["fixture-proxy"]
    (write,) = rig.app.writes
    assert write["agent_backend"] == "fixture-proxy"
    assert (write["endpoint_id"], write["default_model"], write["harness"]) == (
        2, "fixture-model-b", "fixture-proxy")
    rollback = out["rollback"]["changes"]
    assert rollback == {"agent_backend": "fixture-harness",
                        "default_model": "fixture-model-a", "endpoint_id": 1}


def test_an_unknown_backend_is_refused_before_anything_is_read(rig):
    out = _call(changes={"agent_backend": "retired-runtime", "endpoint_id": 1})

    assert out["error"] == "unknown_backend"
    assert out["backends"] == ["fixture-harness", "fixture-proxy"]
    assert rig.app.calls == []


def test_a_chat_to_agent_switch_returns_a_usable_rollback(rig):
    rig.app.profile = _profile(agent_backend=None, harness="chat")
    out = _call(changes={"agent_backend": "fixture-proxy", "endpoint_id": 2})
    assert out["rollback"]["changes"]["agent_backend"] is None

    rig.app.profile = {**rig.app.profile, **rig.app.writes[0]}
    back = _call(**out["rollback"])
    assert "error" not in back, back
    assert rig.catalog_reads[-1] == ""
    assert rig.app.writes[-1]["agent_backend"] is None


def test_a_first_config_returns_a_usable_null_rollback(rig):
    rig.app.profile = _profile(agent_backend_config=None)
    out = _call(changes={"agent_backend_config": {"effort": "low"}})

    rig.app.profile = _profile(agent_backend_config={"effort": "low"})
    back = _call(**out["rollback"])
    assert "error" not in back, back
    assert rig.app.writes[-1]["agent_backend_config"] is None


@pytest.mark.parametrize("changes", [
    {"agent_backend": "fixture-proxy"},
    {"agent_backend": None},
    {"agent_backend": 7, "endpoint_id": 1},
    {"agent_backend": "  ", "endpoint_id": 1},
    {"agent_backend_config": "effort=low"},
    {"agent_backend_config": ["effort"]},
])
def test_malformed_runtime_changes_are_refused_before_anything_is_read(rig, changes):
    assert _call(changes=changes)["error"] == "invalid_request"
    assert rig.app.calls == []


class _Engine:
    def connect(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


# ------------------------------------------------------------ house (TASK-2175)


@pytest.fixture
def coordinators(rig, monkeypatch):
    held = {CALLER}
    monkeypatch.setattr(tools, "_may_assign_houses", lambda slug: slug in held)
    monkeypatch.setattr("llm_bawt.computer_access.tools_held", lambda: False)
    return held


def test_with_computer_access_off_a_coordinator_can_only_clear_a_house(rig, coordinators, monkeypatch):
    """TASK-5091: a locked bot's turns run in the workspace, whatever house it holds."""
    monkeypatch.setattr("llm_bawt.computer_access.tools_held", lambda: True)
    rig.app.profile = _profile(house="h1", house_pinned=True)
    for changes in ({"house": "h2"}, {"house_pinned": True}, {"house": "h2", "house_pinned": True}):
        assert _call(changes=changes)["error"] == "computer_access_off"
    assert rig.app.calls == []
    assert "error" not in _call(changes={"house": None, "house_pinned": False})


def test_a_coordinator_assigns_and_pins_another_bots_house_as_a_pinned_write(rig, coordinators):
    rig.app.profile = _profile(house=None, house_pinned=False)

    result = _call(changes={"house": "h2", "house_pinned": True}, reason="menu preview")

    [write] = rig.app.writes
    assert write["house"] == "h2" and write["house_pinned"] is True
    assert write["expected_fields"] == {"house": None, "house_pinned": False}
    assert write["updated_by"] == f"bot:{CALLER}"
    assert result["changed"]["house"] == {"before": None, "after": "h2"}
    assert result["rollback"]["changes"] == {"house": None, "house_pinned": False}


def test_a_bot_without_the_coordinator_role_cannot_touch_a_house(rig, coordinators):
    coordinators.clear()
    for changes in ({"house": "h1"}, {"house_pinned": False}, {"house": None}):
        result = _call(changes=changes)
        assert result["error"] == "capability_required"
    assert rig.app.calls == []


def test_a_coordinator_moves_itself_only_with_self_house(rig, coordinators):
    result = _call(bot_id=CALLER, changes={"house": "h1"})

    assert result["error"] == "self_house_refused"
    assert rig.app.calls == []


def test_an_unreadable_house_capability_fails_closed(rig, monkeypatch):
    def down(_slug):
        raise RuntimeError("tags down")

    monkeypatch.setattr(tools, "_may_assign_houses", down)
    assert _call(changes={"house": "h1"})["error"] == "unavailable"
    assert rig.app.calls == []


def test_the_house_capability_defaults_to_coordinate_and_follows_the_setting(monkeypatch):
    from llm_bawt.bot_tags import grants

    asked = []
    monkeypatch.setattr(grants, "holds_capability",
                        lambda conn, slug, cap: asked.append(cap) or True)

    class _Engine:
        def connect(self):
            from contextlib import nullcontext
            return nullcontext(None)

    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _cfg: _Engine())
    monkeypatch.setattr(tools, "_global_settings", lambda: {})
    assert tools._may_assign_houses(CALLER) is True
    monkeypatch.setattr(tools, "_global_settings",
                        lambda: {tools.HOUSE_ASSIGN_CAPABILITY_SETTING: "fixture-cap"})
    tools._may_assign_houses(CALLER)
    assert asked == ["coordinate", "fixture-cap"]


def test_omitting_changes_reads_profile_endpoints_and_tag_catalog(rig, monkeypatch):
    """TASK-2910: one call shows what a model switch or tag edit can pick."""
    monkeypatch.setattr(tools, "_tag_catalog",
                        lambda: {"inactive": {"kind": "behavior", "description": "Hidden."}})

    result = json.loads(asyncio.run(tools.bots_profile_patch(bot_id=TARGET)))

    assert result["profile"]["endpoint_id"] == 1 and result["profile"]["tags"] == ["inactive"]
    assert result["profile"]["system_prompt_chars"] == len("fixture")
    assert [e["id"] for e in result["endpoints"]] == [1, 2, 3]
    assert result["endpoints"][2]["unusable"] == "fixture route not connected"
    assert result["tag_catalog"]["inactive"]["description"] == "Hidden."
    assert rig.catalog_reads == ["fixture-harness"]
    assert all(call[0] == "GET" for call in rig.app.calls)


def test_a_read_of_a_private_bot_is_refused(rig):
    result = json.loads(asyncio.run(tools.bots_profile_patch(bot_id=HIDDEN)))

    assert result == {"error": "access_denied", "message": "no such editable bot"}


@pytest.mark.parametrize("avatar, locked, refused", [
    ("http://192.0.2.7/relay/0?turn=off", True, True),
    (" https://example.test/a.png", True, True),
    ("http://192.0.2.7/a.png", False, False),
    ("📄", True, False),
    ("data:image/png;base64,AAAA", True, False),
    (None, True, False),
])
def test_a_locked_bot_cant_have_the_app_fetch_an_avatar(rig, monkeypatch, avatar, locked, refused):
    """TASK-4073: the app requests a web avatar from the home network."""
    monkeypatch.setattr("llm_bawt.computer_access.tools_held", lambda: locked)
    rig.app.profile["avatar"] = "🤖"
    result = _call(changes={"avatar": avatar})
    assert (result.get("error") == "computer_access_off") is refused
    assert bool(rig.app.writes) is not refused


# ------------------------------------------------------------ voice (TASK-5156)


def _voice(voice_id, provider, gender=None, locale=None, **extras):
    return {"id": voice_id, "name": voice_id.title(), "provider": provider, "description": None,
            "extras": {"gender": gender, "locale": locale, **extras}}


VOICES = [
    _voice("en-GB-FixtureMaleNeural", "azure", "Male", "en-GB"),
    _voice("en-GB-FixtureFemaleNeural", "azure", "Female", "en-GB"),
    _voice("en-US-FixtureMaleNeural", "azure", "Male", "en-US"),
    _voice("en-GB-BrokenMale", "azure", "Male", "en-GB", unavailable_reason="fixture file missing"),
    _voice("plain", "pocket"),
]


@pytest.fixture
def voice_server(monkeypatch):
    """The voice server's three answers; ``checks`` records each voice it was asked about."""
    from llm_bawt.mcp_server import voices

    server = SimpleNamespace(checks=[], speakable={"plain"}, azure=True, down=None)

    async def get(path, params=None):
        if server.down:
            raise voices.VoicesUnreadable(server.down)
        if path.endswith("/check"):
            server.checks.append(params["voice"])
            ok = params["voice"] in server.speakable
            return {"ok": ok, "reason": None if ok else "This voice needs Fixture connected"}
        if path.endswith("/providers"):
            return {"providers": [{"name": "azure", "configured": server.azure, "healthy": server.azure},
                                  {"name": "pocket", "configured": True, "healthy": True}]}
        return {"voices": VOICES}

    monkeypatch.setattr(voices, "_get", get)
    return server


def _find(words):
    return json.loads(asyncio.run(tools.bots_profile_patch(bot_id=TARGET, find_voice=words)))


def test_a_voice_is_found_by_how_a_person_describes_it(rig, voice_server):
    """Male never matches female, and a voice that can't be spoken isn't offered."""
    assert [v["id"] for v in _find("a British man")["voices"]] == ["en-GB-FixtureMaleNeural"]
    assert len(_find("")["voices"]) == 4
    assert rig.app.calls == []


def test_a_voice_that_needs_a_connection_is_listed_apart(rig, voice_server):
    voice_server.azure = False

    found = _find("British man")

    assert found["voices"] == [] and found["not_matched"] == ["en-gb", "male"]
    assert found["need_connection"][0]["id"] == "en-GB-FixtureMaleNeural"
    assert found["engines_not_connected"] == ["azure"]


def test_a_long_list_is_cut_and_says_so(rig, voice_server, monkeypatch):
    monkeypatch.setattr("llm_bawt.mcp_server.voices.MAX_LISTED", 2)

    found = _find("")

    assert len(found["voices"]) == 2 and found["note"].startswith("2 of 4")


def test_only_a_voice_that_can_speak_is_saved(rig, voice_server):
    refused = _call(changes={"default_voice": "en-GB-FixtureMaleNeural"})
    assert refused["error"] == "voice_unavailable" and "needs Fixture connected" in refused["message"]
    assert "Narrator" in _call(changes={"default_voice": "vesper"})["message"]
    assert rig.app.writes == []

    assert _call(changes={"default_voice": " plain "})["changed"]["default_voice"]["after"] == "plain"


def test_a_bot_with_a_broken_voice_can_still_be_edited_or_cleared(rig, voice_server):
    rig.app.profile = _profile(default_voice="gone")

    assert "changed" in _call(changes={"description": "new", "default_voice": "gone"})
    assert "changed" in _call(changes={"default_voice": None})
    assert voice_server.checks == []


def test_an_unreachable_voice_server_is_not_called_a_bad_voice(rig, voice_server):
    voice_server.down = "The voice server can't be reached right now."

    result = _call(changes={"default_voice": "plain"})

    assert result["error"] == "voice_unchecked" and "can't be reached" in result["message"]
    assert _find("")["error"] == "voice_unchecked"
    assert rig.app.writes == []
