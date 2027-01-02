"""Catalog size, semantic compatibility, skill discovery and dispatch contracts."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import tiktoken
from mcp.server.mcpserver import MCPServer as FastMCP

from llm_bawt.mcp_server.approval_interceptor import ApprovalAwareFastMCP
from llm_bawt.mcp_server import catalog
from llm_bawt.mcp_server.catalog import (
    CatalogFastMCP,
    compact_schema, published_schema, tool_reference,
)
from llm_bawt.ready_tools import preload
from llm_bawt.ready_tools.preload import ALWAYS_LOAD_META
from llm_bawt.setting_definitions import SETTING_DEFINITIONS

from llm_bawt.mcp_server.server import mcp
from llm_bawt.mcp_server.tool_access import Access

# TASK-4657/4660: web_browse and call_action; TASK-4946: approved_by; TASK-4931: task labels;
# TASK-5145: release component names, which bots guessed wrong about 20 times a day (5,052)
PRELOAD_TOKEN_CEILING = 5100


def _description(name):
    return mcp._tool_manager.get_tool(name).description


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_catalog_covers_every_registered_tool_without_changing_validation(monkeypatch):
    registered = await FastMCP.list_tools(mcp)
    # A tool listed by what is connected now has its own tests (test_one_search_tool).
    monkeypatch.setattr(mcp, "listings", {})
    compact = await mcp.list_tools()
    assert [tool.name for tool in registered] == [tool.name for tool in compact]
    for before, after in zip(registered, compact, strict=True):
        assert after.input_schema == published_schema(
            compact_schema(before.input_schema), mcp.published_fields.get(after.name))
        # Everything outside the presentation fields stays identical; _meta
        # carries only the core always-load flag (TASK-2970).
        excluded = {"input_schema", "meta"}
        assert before.model_dump(exclude=excluded) == after.model_dump(exclude=excluded)
        # Only a tool registered with description= gets the pointer.
        assert after.description.endswith(f"Details: {tool_reference(after.name)}.")
    # Reading discovery must not mutate FastMCP's actual validator schemas.
    assert registered == await FastMCP.list_tools(mcp)
    # TASK-1222 intentionally wraps both entry points. Preserve the approval
    # superclass, and prove delegation below rather than requiring method identity.
    assert CatalogFastMCP.__bases__ == (ApprovalAwareFastMCP,)


@pytest.mark.anyio
async def test_authorization_adapters_still_delegate_both_approval_entry_points(monkeypatch):
    calls = []

    async def ordinary(self, name, arguments, context=None):
        calls.append(("ordinary", name, arguments))
        return "ordinary-result"

    async def approved(self, name, arguments, **kwargs):
        calls.append(("approved", name, arguments, kwargs))
        return "approved-result"

    monkeypatch.setattr(ApprovalAwareFastMCP, "call_tool", ordinary)
    monkeypatch.setattr(ApprovalAwareFastMCP, "call_approved_tool", approved)
    server = CatalogFastMCP("contract")
    assert await server.call_tool("unregistered", {"x": 1}) == "ordinary-result"
    assert await server.call_approved_tool("unregistered", {"x": 2}, expected_invocation_hash="h") == "approved-result"
    assert calls == [("ordinary", "unregistered", {"x": 1}),
                     ("approved", "unregistered", {"x": 2}, {"expected_invocation_hash": "h"})]


def test_schema_compaction_preserves_title_fields_and_arbitrary_data():
    schema = {
        "title": "Root generated title", "type": "object",
        "properties": {
            "title": {"title": "Title annotation", "type": "string", "minLength": 1},
            "payload": {"type": "object", "default": {"title": "KEEP"},
                        "const": {"title": "KEEP"}, "examples": [{"title": "KEEP"}]},
            "optional": {"anyOf": [{"title": "String", "type": "string"}, {"type": "null"}], "default": None},
            "ref": {"$ref": "#/$defs/Row"},
        },
        "required": ["title"], "additionalProperties": False,
        "$defs": {"Row": {"title": "Row", "type": "object", "properties": {"title": {"type": "string"}}}},
        "description": "KEEP semantic description",
    }
    before = deepcopy(schema)
    result = compact_schema(schema)
    assert schema == before
    assert "title" not in result
    assert "title" in result["properties"]
    assert result["properties"]["title"] == {"type": "string", "minLength": 1}
    assert result["properties"]["payload"] == before["properties"]["payload"]
    # TASK-2972: nullable filler is published-only; registered validation keeps it.
    assert result["properties"]["optional"] == {"type": "string"}
    assert result["properties"]["ref"] == {"$ref": "#/$defs/Row"}
    assert result["required"] == ["title"]
    assert result["additionalProperties"] is False
    assert "title" in result["$defs"]["Row"]["properties"]
    assert "title" not in result["$defs"]["Row"]
    assert result["description"] == schema["description"]


def test_nested_schema_keywords_and_data_are_distinct():
    schema = {
        "dependentSchemas": {"title": {"title": "annotation", "properties": {"title": {"type": "string"}}}},
        "patternProperties": {"title": {"title": "annotation", "type": "string"}},
        "if": {"title": "annotation", "const": {"title": "data"}},
        "then": {"not": {"title": "annotation", "enum": [{"title": "data"}]}},
        "items": [{"title": "annotation", "type": "string"}],
        "prefixItems": [{"title": "annotation", "type": "integer"}],
    }
    result = compact_schema(schema)
    assert "title" in result["dependentSchemas"]
    assert "title" not in result["dependentSchemas"]["title"]
    assert result["patternProperties"]["title"] == {"type": "string"}
    assert result["if"] == {"const": {"title": "data"}}
    assert result["then"]["not"] == {"enum": [{"title": "data"}]}
    assert result["items"] == [{"type": "string"}]
    assert result["prefixItems"] == [{"type": "integer"}]


@pytest.mark.anyio
async def test_task_outcome_guidance_survives_catalog_compaction():
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    for name in ("tasks_create", "tasks_update"):
        field = tools[name].input_schema["properties"]["outcome"]
        for wording in ("What changed", "1-3 plain sentences", "400 chars",
                        "No task IDs", "receipts", "tests", "file names",
                        "review steps", "response/check_links"):
            assert wording in field["description"]


DEFAULT_PRELOAD = frozenset(SETTING_DEFINITIONS["mcp_always_loaded_tools"].default["default"])


@pytest.mark.anyio
async def test_only_configured_tools_are_always_loaded(monkeypatch):
    async def ready(_bot_id):
        return DEFAULT_PRELOAD
    monkeypatch.setattr(catalog, "resolve_always_loaded", ready)
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    assert DEFAULT_PRELOAD <= set(tools)
    loaded = {name for name, tool in tools.items()
              if (tool.meta or {}).get(ALWAYS_LOAD_META) is True}
    assert loaded == DEFAULT_PRELOAD
    wire = tools["tasks_board"].model_dump(by_alias=True, exclude_none=True)
    assert wire["_meta"] == {ALWAYS_LOAD_META: True}
    enc = tiktoken.get_encoding("cl100k_base")
    core_tokens = sum(len(enc.encode(json.dumps(tools[name].model_dump(
        by_alias=True, exclude_none=True)))) for name in DEFAULT_PRELOAD)
    # TASK-2972: measured total of the defaults after the filler strip, plus ~5%.
    assert core_tokens < PRELOAD_TOKEN_CEILING, core_tokens


@pytest.mark.anyio
async def test_preload_never_raises_and_keeps_last_good(monkeypatch):
    import threading
    import llm_bawt.runtime_setting_resolution as rsr

    def bad_caller():
        raise RuntimeError("expired header")
    monkeypatch.setattr(catalog, "trusted_caller", bad_caller)
    monkeypatch.setattr(rsr, "resolve_global_runtime_setting",
                        lambda *_a, **_k: {"default": ["x"]})
    preload._last_resolved.clear()
    assert await preload.resolve_always_loaded(catalog._caller_bot()) == {"x"}

    def db_down(*_a, **_k):
        raise RuntimeError("db")
    monkeypatch.setattr(rsr, "resolve_global_runtime_setting", db_down)
    assert await preload.resolve_always_loaded(catalog._caller_bot()) == {"x"}  # last good, not the code default

    release = threading.Event()

    def db_stalled(*_a, **_k):
        release.wait(5)
        return {"default": ["y"]}
    monkeypatch.setattr(rsr, "resolve_global_runtime_setting", db_stalled)
    monkeypatch.setattr(preload, "PRELOAD_RESOLVE_TIMEOUT", 0.05)
    assert await preload.resolve_always_loaded(catalog._caller_bot()) == {"x"}  # timeout keeps last good
    release.set()  # let the abandoned worker thread finish before teardown
    preload._last_resolved.clear()
    monkeypatch.setattr(rsr, "resolve_global_runtime_setting", db_down)
    assert await preload.resolve_always_loaded(catalog._caller_bot()) == DEFAULT_PRELOAD


@pytest.mark.anyio
async def test_local_model_header_loads_only_web_search(monkeypatch):
    import llm_bawt.runtime_setting_resolution as rsr
    from llm_bawt.mcp_server.bot_access_identity import BotAccessMiddleware

    monkeypatch.setattr(catalog, "trusted_caller", lambda: None)
    monkeypatch.setattr(rsr, "resolve_global_runtime_setting", lambda *_a, **_k: {"default": ["x"]})
    seen = []

    async def app(_scope, _receive, _send):
        seen.append(await preload.resolve_always_loaded(catalog._caller_bot()))

    preload._last_resolved.clear()
    for headers in ([(b"x-llm-bawt-local-model", b"1")], []):
        await BotAccessMiddleware(app)({"type": "http", "headers": headers}, None, None)
    preload._last_resolved.clear()
    assert seen == [{"web_search"}, {"x"}]


def test_published_schema_drops_null_filler_but_validation_accepts_null():
    schema = {"type": "object", "properties": {
        "a": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None,
              "description": "d"},
        "b": {"type": "boolean", "default": False},
        "c": {"type": "integer", "default": 3},
        "d": {"type": "integer", "default": 0},
    }, "required": []}
    out = compact_schema(schema)["properties"]
    assert out["a"] == {"type": "string", "description": "d"}
    assert out["b"] == {"type": "boolean"}
    assert out["c"]["default"] == 3
    assert out["d"]["default"] == 0  # 0 == False, but it is a real default


@pytest.mark.anyio
async def test_explicit_null_still_validates_on_collapsed_field():
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    assert "anyOf" not in json.dumps(tools["tasks_update"].input_schema["properties"]["status"])
    registered = {t.name: t for t in await FastMCP.list_tools(mcp)}
    status = registered["tasks_update"].input_schema["properties"]["status"]
    assert {"type": "null"} in status["anyOf"]

    toy = CatalogFastMCP("toy")
    seen = []

    @toy.tool(name="toy_optional", access=Access.NOT_HISTORY)
    async def toy_optional(value: str | None = None) -> str:
        seen.append(value)
        return "ok"
    listed = {t.name: t for t in await toy.list_tools()}
    assert listed["toy_optional"].input_schema["properties"]["value"] == {"type": "string"}
    await FastMCP.call_tool(toy, "toy_optional", {"value": None})
    assert seen == [None]


@pytest.mark.anyio
async def test_catalog_token_budgets():
    encoder = tiktoken.get_encoding("o200k_base")
    tools = await mcp.list_tools()
    descriptions = [len(encoder.encode(tool.description or "")) for tool in tools]
    # TASK-2121: the user required their "finished" definition verbatim in
    # ops_quiesce_ack's description, so that one tool has its own cap.
    # TASK-3553 added "needs no wake-up of its own" for a stopping ack.
    exempt = {"ops_quiesce_ack": 313}
    for tool, size in zip(tools, descriptions):
        assert size <= exempt.get(tool.name, 100), f"{tool.name}: {size} description tokens"
    # Both totals leave about 5% headroom, so an ordinary new tool or field needs no
    # edit here. Raise one only on purpose, saying what the growth buys in the commit.
    # TASK-4657: `web_browse` replaces writing browser code or shell commands for every step.
    # TASK-4985: `avatar_animation` lets a bot wave or nod when asked (measured 6,809).
    assert sum(descriptions) <= 7100, f"Descriptions grew to {sum(descriptions)} tokens"
    definitions = [{"name": f"mcp__bawthub__{t.name}", "description": t.description or "", "input_schema": t.input_schema} for t in tools]
    total = len(encoder.encode(json.dumps(definitions, ensure_ascii=False, separators=(",", ":"))))
    # TASK-4660: `call_action` lets a bot hang up and work the app when asked on a call (measured 18,467).
    # TASK-4919: `bug_report` lets a bot write up a BawtHub fault for its user to send (measured 19,309).
    assert total <= 20250, f"Catalog grew to {total} tokens; see docs/MCP_TOOL_DESIGN.md"
    assert all("Args:" not in (tool.description or "") for tool in tools)


@pytest.mark.parametrize("name,words", [
    ("tasks_update", ("REVIEW", "COMPLETED", "BUG")),
    ("tasks_list", ("focused=true", "archived=false", "tasks_update edits both")),
    ("tasks_associate_current", ("actually", "mention", "fails closed")),
    ("steps_set", ("ENTIRE", "deleting", "[]")),
    ("tasks_delete", ("Permanently", "CANCELLED")),
    ("projects_delete", ("Permanently", "unassigned")),
    ("messages_restore_ignored", ("ALL",)),
    ("sessions_rotate", ("active thread",)),
    ("self_system_prompt", ("fully replace", "own")),
    ("self_model", ("persistently", "next turn", "when_idle")),
    ("self_tail", ("do not reprint",)),
    ("bots_send_message", ("async", "when_idle", "force never")),
    ("bots_delivery_cancel", ("QUEUED", "cannot abort")),
    ("ops_run", ("Approval/queued is not success", "Never bypass")),
    ("media_add", ("downloading", "first match")),
])
def test_call_critical_warnings_stay_inline(name, words):
    for word in words:
        assert word in _description(name)


# TASK-1555: a bulky lookup tool names the cheaper one to try first; one
# question once cost a bot ~48k tokens through these.
@pytest.mark.parametrize("name,cheaper", [
    ("tasks_list", ("tasks_board(q=)",)),
    ("tasks_search_semantic", ("tasks_board(q=)",)),
    ("messages_search_all", ("context_recall", "messages_find")),
    ("tasks_board", ("Start here for active work",)),
])
def test_bulky_lookups_name_the_cheaper_tool(name, cheaper):
    for hint in cheaper:
        assert hint in _description(name)


def test_tool_results_are_compact_json():
    from mcp.types import CallToolResult, ImageContent, TextContent

    from llm_bawt.mcp_server.catalog import finished_call_result

    pretty = TextContent(type="text", text=json.dumps({"a": [1, {"b": "é"}]}, indent=2, ensure_ascii=False))
    image = ImageContent(type="image", data="AA==", mime_type="image/png")
    plain = TextContent(type="text", text="{not json")

    result = finished_call_result(CallToolResult(content=[pretty, image, plain]))
    [compact, untouched_image, untouched_text] = result.content
    assert compact.text == '{"a":[1,{"b":"é"}]}'
    assert json.loads(compact.text) == json.loads(pretty.text)
    assert (untouched_image, untouched_text) == (image, plain)

    structured = finished_call_result(CallToolResult(content=[pretty], structured_content={"result": 1}))
    assert structured.content[0].text == compact.text
    assert structured.structured_content == {"result": 1}
    unchanged = CallToolResult(content=[plain])
    assert finished_call_result(unchanged) is unchanged


@pytest.mark.parametrize("answer, failed", [
    ([{"error": "not_found"}], True),
    ([[{"error": "no provider"}]], True),
    ([{"error": None, "job": 1}], False),
    ([{"id": "job-1", "status": "failed", "error": "speaker offline"}], False),
    ([{"ref": "a"}, {"ref": "b", "error": "missing"}], False),
    (["plain text"], False),
    ([], False),
])
def test_an_answer_that_is_only_an_error_is_a_failed_call(answer, failed):
    """Audit F141: refusals went out as successes, so nothing marked them failed."""
    from mcp.types import CallToolResult, TextContent

    from llm_bawt.mcp_server.catalog import finished_call_result

    content = [TextContent(type="text", text=json.dumps(value)) for value in answer]
    assert bool(finished_call_result(CallToolResult(content=content)).is_error) is failed


@pytest.mark.anyio
async def test_call_tool_returns_compact_json(monkeypatch):
    # FastMCP renders a dict result with indent=2; the catalog server re-emits it.
    from mcp.types import CallToolResult, TextContent

    async def fastmcp_result(self, name, arguments, context=None):
        value = {"rows": [{"id": 1}, {"id": 2}]}
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(value, indent=2))],
            structured_content=value,
        )

    async def allow(self, name, arguments):
        return None

    monkeypatch.setattr(ApprovalAwareFastMCP, "call_tool", fastmcp_result)
    server = CatalogFastMCP("compact-test")
    monkeypatch.setattr(type(server.bot_access), "preflight", allow)

    result = await server.call_tool("rows", {})
    assert result.content[0].text == '{"rows":[{"id":1},{"id":2}]}'
    assert result.structured_content == {"rows": [{"id": 1}, {"id": 2}]}


def test_task_update_closure_guidance_matches_visual_review_policy():
    from llm_bawt.mcp_server.task_tools import update_task

    for text in (_description("tasks_update"), update_task.__doc__):
        assert "REVIEW" in text and "COMPLETED" in text
        assert "NEEDS_USER" in text and "coordinator" in text
        assert "BUG" in text
        assert "Nick-requested" not in text
        assert "REVIEW by default" not in text


@pytest.mark.anyio
async def test_task_and_step_status_guidance_uses_canonical_values():
    from llm_bawt.mcp_server.task_step_types import STEP_STATUSES, TASK_STATUSES
    from llm_bawt.mcp_server.task_tools import list_tasks, update_task

    assert TASK_STATUSES == (
        "QUEUED", "PLANNING", "REFINED", "IN_PROGRESS", "REVIEW", "NEEDS_USER",
        "COMPLETED", "FAILED", "BUG", "CANCELLED", "DELETED", "BLOCKED", "WAITING",
    )
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    for status in TASK_STATUSES:
        assert status in tools["tasks_list"].description
        assert status in list_tasks.__doc__
        assert status in update_task.__doc__
    assert "excludes DELETED" in tools["tasks_list"].description
    for name in ("steps_add", "steps_update", "steps_set"):
        for status in STEP_STATUSES:
            assert status in tools[name].description
        assert "not IN_PROGRESS" in tools[name].description


@pytest.mark.anyio
async def test_blocked_definition_reaches_task_write_tools():
    # TASK-1368: the user's BLOCKED definition rides every task-writing surface.
    from llm_bawt.mcp_server.task_step_types import BLOCKED_DEFINITION
    from llm_bawt.mcp_server.task_tools import create_task, update_task

    tools = {tool.name: tool for tool in await mcp.list_tools()}
    for name, function in (("tasks_create", create_task), ("tasks_update", update_task)):
        description = tools[name].description
        assert "blocked_reason" in description and "what the user must do/decide" in description
        assert ("Never nits" if name == "tasks_create" else "rules in tasks_create") in description
        assert BLOCKED_DEFINITION in function.__doc__
        assert "{blocked_definition}" not in function.__doc__
        assert "blocked_reason" in tools[name].input_schema["properties"]
    for clause in ("only the user can make", "restart, deploy/ship, credentials", "against the user's stated intent",
                   "bot-vs-bot disagreements (the arbiter mediates)", "misusing BLOCKED is a process failure"):
        assert clause in BLOCKED_DEFINITION


@pytest.mark.anyio
async def test_unknown_tools_remain_discoverable_and_callables_unchanged():
    server = CatalogFastMCP("test-catalog")

    @server.tool(name="new_unmigrated_tool", access=Access.NOT_HISTORY)
    async def sample(title: str = "hello") -> str:
        """An unconverted tool's description must not disappear."""
        return title

    tool = (await server.list_tools())[0]
    assert tool.description == "An unconverted tool's description must not disappear."
    assert tool.input_schema["properties"]["title"]["default"] == "hello"
    # Isolated pure callable only; direct base dispatch tests unchanged binding.
    result = await FastMCP.call_tool(server, "new_unmigrated_tool", {"title": "preserved"})
    assert "preserved" in str(result)
    assert await sample() == "hello"


@pytest.mark.anyio
async def test_a_signed_call_with_a_renamed_bots_old_id_reaches_the_bot(monkeypatch):
    from uuid import uuid4

    from cryptography.fernet import Fernet

    from agent_bridge.mcp_call_context import MCP_CALL_CONTEXT_KEY, mint_mcp_call_context
    from llm_bawt import task_turn_context as turn_codec
    from llm_bawt.mcp_server import task_association
    from llm_bawt.renaming import renamed_bots

    signer = Fernet(Fernet.generate_key())
    monkeypatch.setattr(turn_codec, "_get_fernet", lambda: signer)
    monkeypatch.setattr("llm_bawt.computer_access.tools_held", lambda: False)
    monkeypatch.setattr(renamed_bots, "_renamed", {"old-name": "new-name"})
    capability = turn_codec.mint_task_turn_context(
        session_id=str(uuid4()), turn_id="turn-" + uuid4().hex,
        trigger_message_id=str(uuid4()), bot_id="fixture_bot", user_id="fixture_user")
    reached = []
    server = CatalogFastMCP("test-renamed")

    @server.tool(name="fixture_send", access=Access.NOT_HISTORY)
    async def send(target_bot_id: str, message: str):
        reached.append((target_bot_id, message))
        return {"ok": True}

    await server.list_tools()
    sent = {"target_bot_id": "old-name", "message": "ask old-name"}
    stamp = mint_mcp_call_context(
        capability=capability, tool_name="fixture_send", tool_input=sent,
        tool_use_id="fixture-tool-use", agent_request_id="fixture-request",
        session_key="fixture-session", backend="claude-code")
    binding = task_association.set_current_task_turn_capability(capability)
    try:
        await server.call_tool("fixture_send", {**sent, MCP_CALL_CONTEXT_KEY: stamp})
        forged = await server.call_tool(
            "fixture_send", {**sent, "message": "changed", MCP_CALL_CONTEXT_KEY: stamp})
    finally:
        task_association.reset_current_task_turn_capability(binding)
    assert reached == [("new-name", "ask old-name")]
    assert forged.structured_content["status"] == "approval_context_invalid"


@pytest.mark.anyio
@pytest.mark.parametrize("trusted", [False, True])
async def test_real_mutation_still_passes_through_catalog_admission(monkeypatch, trusted):
    from uuid import uuid4

    from cryptography.fernet import Fernet

    from agent_bridge.mcp_call_context import MCP_CALL_CONTEXT_KEY, mint_mcp_call_context
    from llm_bawt import task_turn_context as turn_codec
    from llm_bawt.mcp_server import task_association
    from llm_bawt.ops import invocation_attestation
    from llm_bawt.ops.service import OpsDispatchError

    signer = Fernet(Fernet.generate_key())
    monkeypatch.setattr(turn_codec, "_get_fernet", lambda: signer)
    monkeypatch.setattr(invocation_attestation, "control_token", lambda: "synthetic-control-token")
    monkeypatch.setattr("llm_bawt.computer_access.tools_held", lambda: False)
    capability = turn_codec.mint_task_turn_context(
        session_id=str(uuid4()), turn_id="turn-" + uuid4().hex,
        trigger_message_id=str(uuid4()), bot_id="fixture_bot", user_id="fixture_user")
    called, requested = [], []
    arguments = {"operation": "fixture.unavailable", "args": {}, "idempotency_key": "fixture-key"}

    def request(envelope):
        invocation = invocation_attestation.verify(envelope)
        assert invocation.arguments == arguments
        assert invocation.caller.bot_id == "fixture_bot"
        assert invocation.caller.user_id == "fixture_user"
        assert invocation.caller.tool_use_id == "fixture-tool-use"
        requested.append(invocation)
        raise OpsDispatchError("operation_not_found", "Catalog operation unavailable")

    server = CatalogFastMCP(
        "test-denial", operations_requester=request,
        approval_store_provider=lambda: pytest.fail("ops call read legacy policies"))

    @server.tool(name="ops_run", access=Access.NOT_HISTORY)
    async def delete(operation: str, args: dict, idempotency_key: str):
        called.append(operation)
        return {"ok": True}

    await server.list_tools()
    received = dict(arguments)
    if trusted:
        received[MCP_CALL_CONTEXT_KEY] = mint_mcp_call_context(
            capability=capability, tool_name="ops_run", tool_input=arguments,
            tool_use_id="fixture-tool-use", agent_request_id="fixture-request",
            session_key="fixture-session", backend="claude-code")
    binding = task_association.set_current_task_turn_capability(capability if trusted else None)
    try:
        result = await server.call_tool("ops_run", received)
    finally:
        task_association.reset_current_task_turn_capability(binding)
    assert result.structured_content["status"] == (
        "operation_not_found" if trusted else "approval_context_missing")
    assert len(requested) == int(trusted)
    assert called == []


@pytest.mark.anyio
async def test_mcp_protocol_advertises_compact_catalog(monkeypatch):
    from mcp import Client
    from unittest.mock import Mock
    from llm_bawt.utils import db

    # Exercises the MCP handler bound during FastMCP initialization, not just
    # direct Python calls. The real lifespan runs too, but catalog discovery
    # needs no policy DB. Explicitly model an unconfigured DB instead of letting
    # host settings start a denied refresher and exhaust its readiness timeout.
    # Real policy startup/teardown is covered by test_bot_policy_refresh_pg.py.
    engine_factory = Mock(return_value=None)
    monkeypatch.setattr(db, "get_shared_engine", engine_factory)
    # Claude and Codex connect with the initialize handshake ("legacy" in 2.x).
    async with Client(mcp, mode="legacy") as session:
        result = await session.list_tools()
    engine_factory.assert_called_once()
    listed = {tool.name for tool in result.tools}
    # vrchat is listed only for a bot on a call there (test_vrchat_tool).
    assert listed == {tool.name for tool in await FastMCP.list_tools(mcp)} - {"vrchat"}
    task = next(t for t in result.tools if t.name == "tasks_create")
    assert "Details: bawthub-mcp/" in task.description
    assert "title" in task.input_schema["properties"]
    assert "title" not in task.input_schema


# The bawthub-mcp skill publishes exactly these pages. Its own check
# (agent-skills scripts/test_bawthub_mcp_references.py) pins the same set, so a
# rename on either side fails one of the two suites.
PUBLISHED_REFERENCES = frozenset({
    "bawthub-mcp/references/tasks.md",
    "bawthub-mcp/references/memory-history.md",
    "bawthub-mcp/references/sessions-delivery.md",
    "bawthub-mcp/references/ops-media.md",
})


def test_every_tool_points_at_a_published_skill_reference():
    used = {tool_reference(name) for name in mcp.bot_access.kinds}
    # No pointer to an unpublished page, and no published page left unused.
    assert used == PUBLISHED_REFERENCES


def test_published_references_ship_in_the_tenant_skills_bundle():
    # The vendored product skills (tenant-skills/) are what public CI and the
    # tenant images carry, so every cited page must exist there too.
    bundle = Path(__file__).resolve().parents[1] / "tenant-skills"
    manifest = json.loads((bundle / "BUNDLE.json").read_text())
    assert "bawthub-mcp" in manifest["skills"]
    missing = sorted(p for p in PUBLISHED_REFERENCES if not (bundle / p).is_file())
    assert not missing, f"cited by MCP tools but absent from tenant-skills: {missing}"


@pytest.mark.anyio
async def test_hidden_fields_stay_registered_and_accepted():
    """TASK-2973: rare fields leave the published schema, never validation."""
    registered = {t.name: t for t in await FastMCP.list_tools(mcp)}
    listed = {t.name: t for t in await mcp.list_tools()}
    for name, keep in mcp.published_fields.items():
        published = set(listed[name].input_schema["properties"])
        assert published == keep & set(registered[name].input_schema["properties"])
        hidden = set(registered[name].input_schema["properties"]) - keep
        assert hidden, name  # something was actually hidden
        assert hidden <= set(registered[name].input_schema["properties"])
    assert {"title", "description", "priority", "focus", "archived"} <= set(
        listed["tasks_update"].input_schema["properties"])
    assert {"hold", "model_id", "planned"} <= set(
        registered["tasks_update"].input_schema["properties"]) - mcp.published_fields["tasks_update"]
    assert "sender_bot_id" not in listed["bots_send_message"].input_schema["properties"]


@pytest.mark.anyio
async def test_only_tools_that_change_nothing_are_marked_read_only():
    """Marked tools run side by side and Stop abandons them, so a tool that can
    also write (its ``action`` picks) must not be marked."""
    read = {t.name: bool(t.annotations and t.annotations.read_only_hint)
            for t in await FastMCP.list_tools(mcp)}
    assert not any(read[n] for n in ("self_house", "initiative_state", "self_model", "self_system_prompt"))
    assert all(read[n] for n in ("media_queue", "self_tail", "tool_calls", "notifications_list",
                                 "home_audio_status", "messages_preview_recent", "context_get_recent"))
    acts = {t.name for t in await FastMCP.list_tools(mcp) if "action" in t.input_schema["properties"]}
    assert not {name for name in acts if read[name]}
