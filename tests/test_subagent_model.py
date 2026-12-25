"""Regression tests for TASK-546: proxy-compatible subagent model selection.

Tests that the ``subagent_model`` setting flows correctly from the typed
setting declaration through the config pipeline to the bridge command. The
bridge's use of it is covered by test_proxy_context_window_env.py.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from tests.publish_eval_args import split_publish_eval


# ---------------------------------------------------------------------------
# Setting definition
# ---------------------------------------------------------------------------

class TestSubagentModelSetting:
    def test_setting_is_declared(self):
        from llm_bawt.setting_definitions import SETTING_DEFINITIONS
        assert "subagent_model" in SETTING_DEFINITIONS

    def test_setting_applies_to_agent_only(self):
        from llm_bawt.setting_definitions import SETTING_DEFINITIONS
        d = SETTING_DEFINITIONS["subagent_model"]
        assert "agent" in d.applies_to
        assert "chat" not in d.applies_to

    def test_setting_uses_agent_backend_config_storage(self):
        from llm_bawt.setting_definitions import (
            SETTING_DEFINITIONS, STORAGE_AGENT_BACKEND_CONFIG,
        )
        d = SETTING_DEFINITIONS["subagent_model"]
        assert d.storage == STORAGE_AGENT_BACKEND_CONFIG

    def test_setting_has_model_ui_widget(self):
        from llm_bawt.setting_definitions import SETTING_DEFINITIONS
        d = SETTING_DEFINITIONS["subagent_model"]
        assert d.ui_widget == "model"

    def test_setting_default_is_none(self):
        from llm_bawt.setting_definitions import SETTING_DEFINITIONS
        d = SETTING_DEFINITIONS["subagent_model"]
        assert d.default is None


# ---------------------------------------------------------------------------
# Subscriber: send_command forwards subagent_model
# ---------------------------------------------------------------------------


def fake_publish_eval(captured_fields: dict):
    """Model the dedupe Lua success return and capture XADD's field pairs."""
    async def evaluate(_script, numkeys, *args):
        _keys, _request_id, pairs = split_publish_eval(numkeys, args)
        captured_fields.update(zip(pairs[::2], pairs[1::2], strict=True))
        return [1, b"1"]

    return evaluate


class TestSubscriberForwardsSubagentModel:
    @pytest.mark.asyncio
    async def test_send_command_includes_subagent_model(self):
        from agent_bridge.subscriber import RedisSubscriber
        sub = RedisSubscriber("redis://localhost:6379/0")
        sub._pub_redis = MagicMock()

        captured_fields: dict = {}

        sub._pub_redis.eval = fake_publish_eval(captured_fields)

        await sub.send_command(
            session_key="test-session",
            message="hello",
            request_id="req_test",
            model="openai_chatgpt/gpt-5.4",
            subagent_model="openai_chatgpt/gpt-5.4-mini",
        )

        assert captured_fields.get("subagent_model") == "openai_chatgpt/gpt-5.4-mini"

    @pytest.mark.asyncio
    async def test_send_command_omits_subagent_model_when_none(self):
        from agent_bridge.subscriber import RedisSubscriber
        sub = RedisSubscriber("redis://localhost:6379/0")
        sub._pub_redis = MagicMock()

        captured_fields: dict = {}

        sub._pub_redis.eval = fake_publish_eval(captured_fields)

        await sub.send_command(
            session_key="test-session",
            message="hello",
            request_id="req_test",
            model="openai_chatgpt/gpt-5.4",
        )

        assert "subagent_model" not in captured_fields


# ---------------------------------------------------------------------------
# Agent bridge: config forwarding
# ---------------------------------------------------------------------------

class TestAgentBridgeConfigForwarding:
    def test_command_carries_the_configured_subagent_model(self):
        from tests.bridge_command_support import command_for

        assert command_for({"subagent_model": " haiku "})["subagent_model"] == "haiku"
        assert command_for({})["subagent_model"] is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
