"""Unit proof for working-memory contracts, policy and the trusted tools (TASK-1281)."""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

from llm_bawt.mcp_server import working_memory_tools as tools
from llm_bawt.mcp_server.server import mcp
from llm_bawt.working_memory.contracts import (
    WorkingMemoryError,
    create_fingerprint,
    normalize_changes,
    normalize_create,
    normalize_idempotency_key,
    normalize_item_id,
)
from llm_bawt.working_memory import policy as policy_module
from llm_bawt.working_memory.policy import WorkingMemoryPolicy
from llm_bawt.working_memory.store import Actor, WorkingMemoryStore


def _code(call) -> str:
    with pytest.raises(WorkingMemoryError) as raised:
        call()
    return raised.value.code


@pytest.mark.parametrize("key", [
    "Ship slice 1", "", None, 42,
    "{9b2f1c3e-4d5a-4b6c-8d7e-0f1a2b3c4d5e}", "9b2f1c3e4d5a4b6c8d7e0f1a2b3c4d5e",
])
def test_idempotency_key_must_be_canonical_uuid(key):
    assert _code(lambda: normalize_idempotency_key(key)) == "invalid_idempotency_key"


def test_idempotency_key_is_lowercased():
    key = str(uuid.uuid4())
    assert normalize_idempotency_key(f" {key.upper()} ") == key


def test_fingerprint_covers_normalized_create_with_defaults():
    explicit = normalize_create({"objective": "Café ", "status": "planned", "kind": "personal", "refs": []})
    implicit = normalize_create({"objective": "Café"})
    assert explicit == implicit
    assert create_fingerprint(explicit) == create_fingerprint(implicit)
    assert create_fingerprint(implicit) != create_fingerprint(normalize_create({"objective": "Café", "priority": 1}))


@pytest.mark.parametrize("fields, code", [
    ({"objective": "x" * 161}, "cap_exceeded"),
    ({"objective": "ok", "next_action": "x" * 601}, "cap_exceeded"),
    ({"objective": "ok", "refs": [{"kind": "k", "id": str(n)} for n in range(21)]}, "cap_exceeded"),
    ({"objective": "ok", "refs": [{"kind": "k", "id": "i", "excerpt": "x" * 201}]}, "cap_exceeded"),
    ({"objective": "ok", "refs": [{"kind": "k", "id": "i", "body": "nope"}]}, "invalid_request"),
    ({"objective": "  "}, "invalid_request"),
    ({"objective": "ok", "status": "done"}, "invalid_request"),
    ({"objective": "ok", "priority": True}, "invalid_request"),
    ({"objective": "ok", "kind": "initiative_link"}, "invalid_request"),
    ({"objective": "ok", "initiative_task_id": "TASK-1"}, "invalid_request"),
    ({"objective": "ok", "kind": "initiative_link", "initiative_task_id": "not a key!"}, "invalid_request"),
])
def test_create_validation(fields, code):
    assert _code(lambda: normalize_create(fields)) == code


def test_initiative_link_normalizes_task_key():
    payload = normalize_create({"objective": "ok", "kind": "initiative_link", "initiative_task_id": "task-12"})
    assert payload["initiative_task_id"] == "TASK-12"


def test_changes_clear_and_caps():
    assert normalize_changes({"next_action": None, "priority": None, "checkpoint": " "}) == {
        "next_action": None, "priority": None, "checkpoint": None,
    }
    assert _code(lambda: normalize_changes({"objective": None})) == "invalid_request"
    assert _code(lambda: normalize_changes({"kind": "initiative_link"})) == "invalid_request"
    assert _code(lambda: normalize_changes({"blockers": ["b"] * 6})) == "cap_exceeded"


def test_bad_item_id_is_not_found():
    assert _code(lambda: normalize_item_id("../etc")) == "not_found"


@pytest.mark.parametrize("scope_type, value", [("global", True), ("global", False), ("bot", "true"), ("bot", 1)])
def test_setting_refused_without_reading_the_database(scope_type, value):
    policy = WorkingMemoryPolicy(engine=None)
    assert _code(lambda: policy.validate_setting_write(scope_type, "vex", "working_memory_enabled", value)) == "invalid_setting"
    policy.validate_setting_write("global", "*", "some_other_key", "anything")
    policy.validate_setting_write("bot", "vex", "working_memory_enabled", False)


def test_private_tag_is_not_a_working_memory_gate(monkeypatch):
    """TASK-2985: a private bot uses its own namespace like any bot; the tag isn't read."""
    class _Tags:
        def __init__(self, engine=None):
            pass

        def has(self, bot, tag, conn=None):
            raise AssertionError("working memory policy must not read the private tag")

    monkeypatch.setattr(policy_module, "BotTags", _Tags)
    assert WorkingMemoryPolicy(engine=None).describe("fixture-private").tools_allowed is False


@pytest.mark.parametrize("profile, backend", [
    ({"agent_backend": "claude-code", "harness": "claude-code"}, "claude-code"),
    ({"agent_backend": None, "harness": "chat"}, "chat"),
    ({"agent_backend": "codex", "harness": "codex"}, "codex"),
    (None, None),
])
def test_backend_kinds(profile, backend):
    assert policy_module._backend(profile) == backend
    allowed = policy_module.BotPolicy("b", profile is not None, True, backend).tools_allowed
    assert allowed is (backend in ("claude-code", "chat"))


def test_an_unreadable_policy_is_not_enabled():
    class _Down:
        def connect(self):
            raise OperationalError("SELECT", {}, Exception("down"))

    assert WorkingMemoryPolicy(_Down()).describe("fixture-public").tools_allowed is False
    assert _code(lambda: WorkingMemoryPolicy(_Down()).require_tools("fixture-public")) == "not_enabled"


class _DownEngine:
    """A PostgreSQL engine whose database is unreachable."""

    class dialect:  # noqa: N801 - mirrors Engine.dialect
        name = "postgresql"

    def _down(self, *_args, **_kwargs):
        raise OperationalError("SELECT 1", None, Exception("connection refused"))

    begin = connect = _down


def test_storage_failure_is_unavailable_not_empty():
    store = WorkingMemoryStore(_DownEngine())
    assert _code(lambda: store.list_items("vex", "operator")) == "unavailable"
    assert _code(lambda: store.create("vex", "operator", {"objective": "x"}, idempotency_key=str(uuid.uuid4()),
                                      actor=Actor("bot", "vex"))) == "unavailable"
    assert _code(lambda: WorkingMemoryStore(create_engine("sqlite://"))) == "unavailable"


def _tool(coro) -> dict:
    """A tool's JSON payload; a refusal must be a real tool error and nothing else may be."""
    result = asyncio.run(coro)
    if isinstance(result, str):
        payload = json.loads(result)
        assert "error" not in payload
        return payload
    assert result.is_error is True
    return json.loads(result.content[0].text)


class _UpdateSpy:
    def __init__(self, error=None):
        self.changes, self.error = None, error

    def bot_update(self, context, item_id, expected_revision, changes):
        if self.error:
            raise self.error
        self.changes = changes
        return {"changed": True}


def _trusted(monkeypatch, service):
    monkeypatch.setattr(tools, "current_task_turn_context", lambda: object())
    monkeypatch.setattr(tools, "_service", lambda: service)


def test_tools_refuse_without_capability(monkeypatch):
    monkeypatch.setattr(tools, "_service", lambda: pytest.fail("service reached without a capability"))
    assert _tool(tools.working_memory_list())["error"] == "unauthorized"
    assert _tool(tools.working_memory_create(objective="x", idempotency_key=str(uuid.uuid4())))["error"] == "unauthorized"
    assert _tool(tools.working_memory_update(item_id=str(uuid.uuid4()), expected_revision=1))["error"] == "unauthorized"


def test_update_tool_set_value_wins_over_clear(monkeypatch):
    spy = _UpdateSpy()
    _trusted(monkeypatch, spy)
    _tool(tools.working_memory_update(
        item_id=str(uuid.uuid4()), expected_revision=1, next_action="n", clear=["next_action", "checkpoint"],
    ))
    assert spy.changes == {"next_action": "n", "checkpoint": None}


def test_conflict_is_a_tool_error_carrying_the_current_item(monkeypatch):
    conflict = WorkingMemoryError("revision_conflict", "stale", item={"id": "i", "revision": 7})
    _trusted(monkeypatch, _UpdateSpy(conflict))
    refused = _tool(tools.working_memory_update(item_id="i", expected_revision=1, checkpoint="c"))
    assert refused["error"] == "revision_conflict" and refused["item"]["revision"] == 7


def test_refusal_reaches_the_wire_as_an_error_with_the_actual_length(monkeypatch):
    """Through argument validation and result conversion, as a real call goes."""
    from llm_bawt.mcp_server.registry import mcp

    class _Validates:
        def bot_update(self, context, item_id, expected_revision, changes):
            return normalize_changes(changes)

    _trusted(monkeypatch, _Validates())
    metadata = mcp._tool_manager.get_tool("working_memory_update").fn_metadata
    arguments = metadata.validate_arguments({"item_id": "i", "expected_revision": 1, "next_action": "x" * 734})
    result = metadata.convert_result(asyncio.run(tools.working_memory_update(**arguments)))
    assert result.is_error is True
    refused = json.loads(result.content[0].text)
    assert (refused["error"], refused["length"], refused["limit"]) == ("cap_exceeded", 734, 600)
    assert "734" in refused["message"] and "600" in refused["message"]


def test_tools_are_catalogued_under_memory_history():
    for name in ("working_memory_list", "working_memory_create", "working_memory_update"):
        text = mcp._tool_manager.get_tool(name).description
        assert text.endswith("Details: bawthub-mcp/references/memory-history.md.")


def test_plain_chat_bots_are_a_supported_backend():
    """TASK-2987: chat bots may opt in; codex and unknown bots still can't."""
    assert policy_module._backend({"agent_backend": None, "harness": "chat"}) == "chat"
    assert policy_module._backend({"agent_backend": "claude-code", "harness": "claude-code"}) == "claude-code"
    assert policy_module._backend({"agent_backend": "codex", "harness": "codex"}) == "codex"
    assert policy_module._backend(None) is None
    assert policy_module.BotPolicy("b", True, True, "chat").tools_allowed
    assert not policy_module.BotPolicy("b", True, True, "codex").tools_allowed


def test_fleet_reader_refused_only_for_other_bots_on_private_targets(monkeypatch):
    """TASK-2985 review: REST owner paths serve a private bot's items to owners only."""
    from types import SimpleNamespace as P

    monkeypatch.setattr(policy_module, "is_protected", lambda bot, engine=None: bot == "secret")
    refused = policy_module.fleet_reader_refused
    assert refused("secret", P(kind="bot", name="other"))
    assert refused("secret", P(kind="bridge", name="bridge-claude-code"))
    assert refused("secret", P(kind="key", name="bridge-claude-code"))  # the mounted bridge API key
    assert not refused("public", P(kind="key", name="bridge-claude-code"))
    assert not refused("Secret", P(kind="bot", name="secret"))  # the bot itself
    for owner in (P(kind="key", name="bawthub"), P(kind="service", name="s"), P(kind="user", name="u"), None):
        assert not refused("secret", owner)
    assert refused("public", P(kind="bot", name="other"))  # signed bots write only their own
    # TASK-3703: reads of a non-private bot's list are open to other bots; private stays refused.
    assert not refused("public", P(kind="bot", name="other"), write=False)
    assert refused("secret", P(kind="bot", name="other"), write=False)


def test_peer_list_refuses_private_and_marks_prompt_placement(monkeypatch):
    """TASK-3703: a bot reads another non-private bot's items, each marked by how its prompt shows it."""
    from unittest.mock import MagicMock

    import pytest

    from llm_bawt.task_turn_context import TaskTurnContext
    from llm_bawt.working_memory.contracts import WorkingMemoryError
    from llm_bawt.working_memory.service import WorkingMemoryService

    monkeypatch.setattr(policy_module, "is_protected", lambda bot, engine=None: bot == "secret")
    service = WorkingMemoryService.__new__(WorkingMemoryService)
    service.store = MagicMock()
    open_items = [{"id": f"i{n}", "objective": f"o{n}", "status": "active", "revision": 1} for n in range(9)]
    service.store.render_snapshot.return_value = {"items": open_items}
    service.store.list_items.return_value = {"items": [*open_items, {"id": "old", "status": "done"}]}
    ctx = TaskTurnContext(session_id="s", turn_id="t", trigger_message_id="m", bot_id="me", user_id="u", issued_at=0)

    with pytest.raises(WorkingMemoryError) as caught:
        service.peer_list(ctx, "secret")
    assert caught.value.code == "protected_bot"
    service.store.list_items.assert_not_called()

    marks = [item["in_prompt"] for item in service.peer_list(ctx, "public")["items"]]
    assert marks == ["shown"] * 9 + ["no"]  # open items are summary lines; archived ones are not in the prompt
    assert service.store.list_items.call_args.args == ("public", "u")


def test_private_session_working_memory_writes_are_not_saved(monkeypatch):
    """TASK-3002: in a private turn, create/update go through the session sink
    and keep nothing."""
    from unittest.mock import MagicMock

    from llm_bawt.sessions import persistence
    from llm_bawt.task_turn_context import TaskTurnContext
    from llm_bawt.working_memory.service import NOT_SAVED_PRIVATE, WorkingMemoryService

    monkeypatch.setattr(persistence, "_lookup_private", lambda sid: sid == "priv-s")
    persistence._private_cache.clear()
    service = WorkingMemoryService.__new__(WorkingMemoryService)
    service.store, service.policy, service.catalog = MagicMock(), MagicMock(), MagicMock()
    ctx = TaskTurnContext(session_id="priv-s", turn_id="t", trigger_message_id="m",
                          bot_id="b", user_id="u", issued_at=0)
    assert service.bot_create(ctx, {"objective": "secret"}, "k") == NOT_SAVED_PRIVATE
    assert service.bot_update(ctx, "i", 1, {"checkpoint": "secret"}) == NOT_SAVED_PRIVATE
    assert service.link_associated(ctx, "task") == NOT_SAVED_PRIVATE
    service.store.create.assert_not_called()
    service.store.update.assert_not_called()


def test_tool_key_coercion_keeps_retries_idempotent():
    from llm_bawt.working_memory.contracts import coerce_idempotency_key
    key = str(uuid.uuid4())
    assert coerce_idempotency_key(key.upper()) == key
    assert coerce_idempotency_key("ship-it") == coerce_idempotency_key(" ship-it ")
    assert normalize_idempotency_key(coerce_idempotency_key("ship-it"))
    assert coerce_idempotency_key(None) != coerce_idempotency_key("")


def test_tool_schemas_declare_caps():
    import asyncio
    from llm_bawt.mcp_server import working_memory_tools  # noqa: F401
    from llm_bawt.mcp_server.registry import mcp
    tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    def schema(tool):
        return getattr(tool, "input_schema", None) or tool.inputSchema
    create = schema(tools["working_memory_create"])
    update = schema(tools["working_memory_update"])
    assert "idempotency_key" not in create.get("required", [])
    assert "160" in str(create["properties"]["objective"])
    assert "600" in str(update["properties"]["checkpoint"])
    for properties in (create["properties"], update["properties"]):
        assert "'maxLength': 600" in str(properties["next_action"])


def _linked_service(monkeypatch, count):
    from unittest.mock import MagicMock

    from llm_bawt.working_memory import service as module
    monkeypatch.setattr(module, "_refreshed", {})
    service = module.WorkingMemoryService.__new__(module.WorkingMemoryService)
    service.store, service.policy, service.catalog = MagicMock(), MagicMock(), MagicMock()
    service.store.render_snapshot.return_value = {"items": [
        {"kind": "initiative_link", "id": n, "canonical_task_id": f"t{n}", "revision": 1} for n in range(count)]}
    return service


def test_prompt_refresh_is_skipped_while_recent_but_an_explicit_read_is_fresh(monkeypatch):
    service = _linked_service(monkeypatch, 3)
    service.reconcile("b", "u", max_age=60)
    service.reconcile("b", "u", max_age=60)
    assert service.catalog.get.call_count == 3
    service.reconcile("other", "u", max_age=60)
    service.reconcile("b", "u")
    assert service.catalog.get.call_count == 9


def test_prompt_waits_for_the_refresh_already_running(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    service = _linked_service(monkeypatch, 1)
    started, release = threading.Event(), threading.Event()

    def slow(_task):
        started.set()
        release.wait(5)

    service.catalog.get.side_effect = slow
    with ThreadPoolExecutor(2) as pool:
        early = pool.submit(service.reconcile, "b", "u", max_age=60)
        assert started.wait(5)
        prompt = pool.submit(service.reconcile, "b", "u", max_age=60)
        with pytest.raises(TimeoutError):
            prompt.result(0.1)
        release.set()
        early.result(5)
        prompt.result(5)
    service.store.refresh_task.assert_called_once()
    assert service.catalog.get.call_count == 1


def test_refresh_stops_when_bawthub_does_not_answer(monkeypatch):
    import httpx

    from llm_bawt.working_memory import task_links
    from llm_bawt.working_memory.contracts import TaskServiceUnreachable

    tried = []

    def refuse(request):
        tried.append(request.url.path)
        raise httpx.ConnectError("refused")

    real = httpx.Client
    monkeypatch.setattr(task_links, "service_auth", lambda: None)
    monkeypatch.setattr(task_links.httpx, "Client",
                        lambda **kw: real(transport=httpx.MockTransport(refuse), base_url="http://hub"))
    service = _linked_service(monkeypatch, 20)
    service.store.prepare_links.side_effect = lambda _b, _u, resolve, **_kw: resolve("TASK-1")
    service.catalog = task_links.TaskCatalog()
    with pytest.raises(TaskServiceUnreachable) as caught:
        service.catalog.get("TASK-1")
    assert caught.value.code == "task_unavailable"
    tried.clear()
    service.reconcile("b", "u")
    assert len(tried) == 1
    service.store.refresh_task.assert_not_called()
