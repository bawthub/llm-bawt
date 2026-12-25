"""mcp 1.x behaviour the bawthub server keeps on mcp 2.x (TASK-2298).

Exercised through a real protocol session using the initialize handshake that
Claude and Codex use, not by calling Python methods directly.
"""

import json
import threading
from types import SimpleNamespace

import pytest
from agent_bridge.approval import ApprovalPolicy, PolicyAction
from mcp import Client

from llm_bawt.mcp_server import approval_interceptor
from llm_bawt.mcp_server.catalog import CatalogFastMCP
from llm_bawt.mcp_server.tool_access import Access


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def _computer_access_on(monkeypatch):
    monkeypatch.setattr("llm_bawt.computer_access.tools_held", lambda: False)


def _server(policies=()):
    store = SimpleNamespace(
        compile_bundle=lambda: SimpleNamespace(policies=list(policies)),
        record_decision=lambda **kwargs: None,
    )
    return CatalogFastMCP("wire-compat", approval_store_provider=lambda: store)


@pytest.mark.anyio
async def test_tool_exception_text_reaches_the_model():
    # 2.x would send only "Error executing tool refuse"; bots act on the reason.
    server = _server()

    @server.tool(name="refuse", access=Access.NOT_HISTORY)
    def refuse() -> str:
        raise ValueError("[args_invalid] use args, not top-level fields")

    async with Client(server, mode="legacy") as client:
        result = await client.call_tool("refuse", {})
    assert result.is_error is True
    assert result.content[0].text == (
        "Error executing tool refuse: [args_invalid] use args, not top-level fields")


@pytest.mark.anyio
async def test_an_exception_without_text_is_named():
    server = _server()

    @server.tool(name="slow", access=Access.NOT_HISTORY)
    def slow() -> str:
        raise TimeoutError

    async with Client(server, mode="legacy") as client:
        result = await client.call_tool("slow", {})
    assert result.content[0].text == "Error executing tool slow: TimeoutError"


@pytest.mark.anyio
async def test_sync_tools_still_run_on_the_event_loop_thread():
    # 2.x moves sync tools to a worker thread; that change is not part of this migration.
    server = _server()
    seen = []

    @server.tool(name="where", access=Access.NOT_HISTORY)
    def where() -> str:
        seen.append(threading.get_ident())
        return "ok"

    async with Client(server, mode="legacy") as client:
        await client.call_tool("where", {})
    assert seen == [threading.get_ident()]


@pytest.mark.anyio
async def test_catalog_context_refusal_keeps_its_wire_form():
    server = _server([ApprovalPolicy(id="p1", tool_name="ops_run", action=PolicyAction.DENY)])
    ran = []

    @server.tool(name="ops_run", access=Access.NOT_HISTORY, structured_output=False)
    async def guarded():
        ran.append(True)
        return "ran"

    async with Client(server, mode="legacy") as client:
        result = await client.call_tool("ops_run", {})
    assert ran == []
    assert result.is_error is False
    assert result.structured_content["status"] == "approval_context_missing"
    assert result.structured_content["tool"] == "ops_run"
    assert result.structured_content["is_error"] is True
    # Even a legacy DENY row cannot replace catalog admission. The refusal
    # remains indented as 1.x wrote it and is not compacted by the catalog.
    assert result.content[0].text == json.dumps(result.structured_content, indent=2)


APPROVAL_REQUIRED = {
    "status": "approval_required",
    "approval_request_id": "req-1",
    "tool": "guarded",
    "subject": "guarded",
    "continuation_capable": True,
    "message": "Approval is required. The call was not executed.",
}


@pytest.mark.anyio
@pytest.mark.parametrize("outcome", ["denied", "approval_required", "approval_context_missing"])
async def test_policy_outcome_on_an_output_schema_tool_reaches_the_model(outcome, monkeypatch):
    # Deliberate change: 1.x failed output validation on these and the model saw
    # only "Output validation error". Now it is isError with the outcome JSON.
    server = _server([ApprovalPolicy(id="p1", tool_name="ops_run", action=PolicyAction.DENY)])
    ran = []

    @server.tool(name="ops_run", access=Access.NOT_HISTORY)
    async def guarded() -> str:  # str return => the tool has an output schema
        ran.append(True)
        return "ran"

    if outcome == "approval_context_missing":
        # A caller context without a turn capability: the real interceptor path.
        monkeypatch.setattr(approval_interceptor, "current_mcp_request_context", lambda: {"x": 1})
    else:
        # Pin the protocol conversion independently of admission ownership.
        # Catalog refusal/context and real card creation are covered by the
        # admission/interceptor suites; no retired policy evaluator is invoked.
        async def intercept(*args, **kwargs):
            if outcome == "approval_required":
                return dict(APPROVAL_REQUIRED)
            return {
                "status": "denied", "tool": "ops_run", "is_error": True,
                "message": "The operation was not executed.",
            }
        monkeypatch.setattr(server, "_intercept_call", intercept)

    async with Client(server, mode="legacy") as client:
        result = await client.call_tool("ops_run", {})
    assert ran == []
    assert result.is_error is True
    assert result.structured_content is None
    payload = json.loads(result.content[0].text)
    assert payload["status"] == outcome
    if outcome == "approval_required":
        assert payload == APPROVAL_REQUIRED
    elif outcome == "approval_context_missing":
        assert payload["tool"] == "ops_run" and payload["is_error"] is True
    assert result.content[0].text == json.dumps(payload, indent=2)
