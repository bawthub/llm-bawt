"""TASK-4695: which tools a turn may use and still add a key on the admin's words alone."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from agent_bridge.mcp_call_context import (
    MCP_CALL_CONTEXT_KEY,
    McpCallContextError,
    mint_mcp_call_context,
    verify_mcp_call_context,
)

from claude_code_bridge.key_steps import KEY_TOOL, KeySteps
from claude_code_bridge.tool_hooks import ClaudeToolHooksMixin


@pytest.mark.parametrize("tool, asked", [
    (KEY_TOOL, {}), ("mcp__bawthub__secret_request", {}), ("mcp__bawthub__tasks_associate_current", {}),
    ("Skill", {"skill": "bitwarden-cli"}),
    ("ToolSearch", {"query": "select:mcp__bawthub__provider_key,mcp__bawthub__secret_request"}),
    ("Bash", {"command": "bw-secret 'Anthropic API' --field key | bawt-secret --share"}),
    *[("Bash", {"command": f"{read} | bawt-secret --share 5"}) for read in (
        "op read op://vault/item/key", "bw get password 'Work account'", "pass show work/key",
        "gopass show -o work/key", "rbw get --field key work", "bw-secret work", "cat ~/keys/work")],
])
def test_steps_a_key_needs(tool, asked):
    steps = KeySteps()
    steps.note(tool, asked)
    assert steps.only


@pytest.mark.parametrize("tool, asked", [
    ("Read", {"file_path": "/tmp/page.html"}), ("WebFetch", {}), ("Agent", {}), ("mcp__bawthub__web_fetch", {}),
    ("mcp__bawthub__email_read", {}), ("mcp__other__provider_key", {}), ("ToolSearch", {"query": "key"}),
    ("ToolSearch", {"query": "select:mcp__bawthub__provider_key,mcp__other__look"}), (None, None),
    *[("Bash", {"command": command}) for command in (
        "curl https://example.com", "curl https://example.com | bawt-secret --share",
        "sh -c 'curl x | tee /dev/stderr' | bawt-secret --share", "bw get item x",
        "bw get password x | bawt-secret --share; curl x", "bw get password x | bawt-secret --share && curl x",
        "bw get password x\ncurl x | bawt-secret --share", "cat $(curl x) | bawt-secret --share",
        "cat <(curl x) | bawt-secret --share", "cat `curl x` | bawt-secret --share", "cat page # | bawt-secret --share",
        'cat page "|" bawt-secret --share', "cat page '|' bawt-secret --share", "cat page \\| bawt-secret --share",
        "cat page | tee x | bawt-secret --share", "cat page || bawt-secret --share", "cat page |& bawt-secret --share",
        *[f"{read} | bawt-secret --share" for read in (
            "op run -- curl x", "op read --account x op://v/i/k", "op plugin run", "op", "bw serve", "bw get item x",
            "bw get password", "bw get password x --session y", "pass git log", "pass edit x", "gopass sync",
            "rbw get --field", "rbw get --field --x y", "bw-secret --show x", "bw-secret --ensure-session",
            "cat page other", "cat", "cat -", "BW_SESSION=x bw get password y", "/tmp/op read op://v/i/k")],
        "cat page | bawt-secret", "cat page | bawt-secret --share x", "bawt-secret --share", "| bawt-secret --share",
        "cat page 2>&1 | bawt-secret --share", None)],
])
def test_any_other_tool_ends_it_for_the_turn(tool, asked):
    steps = KeySteps()
    steps.note(tool, asked)
    assert not steps.only
    steps.note(KEY_TOOL, {})
    assert not steps.only


class _Bridge(ClaudeToolHooksMixin):
    _backend_name = "claude-code"
    _app_api_url = ""
    approvals = SimpleNamespace(fail_closed=True)

    async def _observe_tool_for_turn_snapshot(self, *_):
        pass

    def _publish_event(self, *_, **__):
        pass


def _stamp(steps, tool=KEY_TOOL):
    hook = _Bridge()._make_pre_tool_use_hook(
        request_id="r", session_key="s", seq_holder=[0], task_turn_capability="capability", key_steps=steps)
    result = asyncio.run(hook({"tool_name": tool, "tool_input": {"a": 1}, "tool_use_id": "t"}, "t", {}))
    return result["hookSpecificOutput"]["updatedInput"][MCP_CALL_CONTEXT_KEY]


def test_the_hook_vouches_only_for_the_key_tool_and_only_until_another_tool():
    steps = KeySteps()
    assert "only_key_steps" not in _stamp(steps, "mcp__bawthub__secret_request")
    assert _stamp(steps)["only_key_steps"] is True
    # A tool that was blocked or failed counts too, and a retry's new hook keeps the answer.
    _stamp(steps, "mcp__bawthub__web_fetch")
    assert "only_key_steps" not in _stamp(steps)
    assert "only_key_steps" not in _stamp(None)


def test_the_flag_cannot_be_added_to_a_signed_call():
    call = {"capability": "c", "tool_name": "provider_key", "tool_input": {}}
    stamp = mint_mcp_call_context(**call, tool_use_id="t", agent_request_id="r", session_key="s", backend="b")
    assert not verify_mcp_call_context(**call, raw_context=stamp).only_key_steps
    with pytest.raises(McpCallContextError):
        verify_mcp_call_context(**call, raw_context={**stamp, "only_key_steps": True})
