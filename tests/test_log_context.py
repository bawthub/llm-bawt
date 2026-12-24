"""Log lines of a turn carry its ids wherever the work runs (TASK-3996)."""
from __future__ import annotations

import asyncio
import contextvars
import threading
from types import SimpleNamespace

from agent_bridge import logfmt
from agent_bridge.bridge_shell import BridgeShell
from llm_bawt.mcp_server import task_association
from llm_bawt.service.chat_streaming import ChatStreamingMixin
from llm_bawt.service.turn_execution import TurnExecution
from tests.test_mcp_approval_interceptor import _server, _stamped_args, FakeStore, capability  # noqa: F401


def _ids():
    return dict(logfmt._ctx.get())


def test_a_bridge_command_logs_with_its_run_bot_and_session():
    seen = []

    async def handle(_fields, _msg_id, _redis):
        seen.append(_ids())

    async def scenario():
        bridge = SimpleNamespace(PRIVATE_HOME=None, _house_slot=None, _backend_name="codex",
                                 _command_handlers=lambda: {"chat.steer": handle, "chat.abort": handle})
        fields = {"backend": "codex", "session_key": "al:sam", "request_id": "own"}
        await BridgeShell._dispatch_command(
            bridge, {**fields, "action": "chat.steer", "target_request_id": "run-1"}, "1", None)
        await BridgeShell._dispatch_command(bridge, {**fields, "action": "chat.abort"}, "2", None)
        assert _ids() == {}  # the listener keeps nothing for the next command
        await asyncio.sleep(0)

    asyncio.run(scenario())
    assert seen == [{"req": "run-1", "bot": "al", "session": "al:sam"},
                    {"req": "own", "bot": "al", "session": "al:sam"}]


def test_the_turn_worker_gets_the_ids_and_nothing_else():
    other = contextvars.ContextVar("other", default=None)

    async def scenario():
        other.set("caller only")
        execution = TurnExecution("turn-1", threading.Event(), is_agent=True, store=None)
        with logfmt.log_context(req="turn-1", bot="al"):
            return await execution.launch_worker(
                asyncio.get_running_loop(), lambda: (_ids(), other.get()))

    assert asyncio.run(scenario()) == ({"req": "turn-1", "bot": "al"}, None)


def test_starting_a_turn_binds_its_bot_only_while_it_starts(monkeypatch):
    seen = []

    class Service(ChatStreamingMixin):
        _turn_log_store = None

        async def _start_turn(self, request, *, terminal_scope):
            logfmt.bind_log_context(req="turn-1")
            seen.append(_ids())

    async def scenario():
        await Service().start_turn(SimpleNamespace(bot_id="al", inter_bot_bridge_request_id="req_delivery_1"))
        assert _ids() == {}

    monkeypatch.setattr("llm_bawt.service.turn_terminal_follower.TerminalFollowerScope",
                        lambda _store: SimpleNamespace(close_if_unlaunched=lambda: None))
    asyncio.run(scenario())
    assert seen == [{"req": "turn-1", "bot": "al"}]


def test_a_tool_call_logs_with_its_caller(capability, monkeypatch):  # noqa: F811
    seen = []
    mcp = _server(FakeStore(None, []), [], [], approval_required=False)
    monkeypatch.setattr(mcp, "_operations_requester",
                        lambda _envelope: seen.append(_ids()) or {"status": "refused"})

    async def scenario():
        await mcp.call_tool("ops_run", _stamped_args(capability))
        assert _ids() == {}

    binding = task_association.set_current_task_turn_capability(capability)
    try:
        asyncio.run(scenario())
    finally:
        task_association.reset_current_task_turn_capability(binding)
    [ids] = seen
    assert (ids["req"], ids["session"], ids["tool_use"]) == ("req_123", "snark:operator", "toolu_123")
    assert ids["bot"]
