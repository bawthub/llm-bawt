"""TASK-3887: a side chat's first turn copies main's transcript, in its own run."""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from claude_agent_sdk import ResultMessage, SystemMessage

from agent_bridge.user_scope import session_user
from llm_bawt.agent_backends.claude_code import ClaudeCodeBackend
from llm_bawt.agent_backends.codex import CodexBackend
from tests.test_claude_code_send_boundaries import _SDKStream, _SendHarness


class _ForkedSDK(_SDKStream):
    async def receive_messages(self):
        yield SystemMessage(subtype="init", data={"session_id": "side-sdk"})
        yield ResultMessage(
            subtype="success", duration_ms=1, duration_api_ms=1, is_error=False,
            num_turns=1, session_id="side-sdk", usage={"input_tokens": 1, "output_tokens": 1},
        )


@pytest.mark.parametrize("fork", [True, False])
def test_fork_is_requested_once_and_saved_to_the_side_thread(monkeypatch, fork):
    async def run():
        harness = _SendHarness()
        harness._set_thread_session = AsyncMock(return_value=True)
        harness._build_agent_options = Mock(return_value=None)
        monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient",
                            lambda **kwargs: _ForkedSDK())
        await harness.send(
            resume_id="main-sdk" if fork else "side-sdk", session_key="bot:user:side",
            thread_session_id="side-thread", **({"fork_session": "1"} if fork else {}))
        options = harness._build_agent_options.call_args.kwargs
        assert options["fork_session"] is fork
        assert options["resume_id"] == ("main-sdk" if fork else "side-sdk")
        saved = [call.args for call in harness._set_thread_session.await_args_list]
        if fork:
            assert saved and all("side-thread" in args and "side-sdk" in args for args in saved)
            assert all("main-sdk" not in args for args in saved)
        else:
            assert saved == []
    asyncio.run(run())


def test_side_runs_under_its_own_key():
    base = {"bot_id": "bot", "user_id": "user"}
    for backend in (ClaudeCodeBackend, CodexBackend):
        resolve = backend.__new__(backend)._resolve_session_key
        assert resolve(base) == "bot:user"
        assert resolve({**base, "lane": "main"}) == "bot:user"
        assert resolve({**base, "lane": "side"}) == "bot:user:side"
    assert session_user("bot:user:side") == "user"
