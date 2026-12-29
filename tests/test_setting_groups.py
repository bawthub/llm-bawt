"""TASK-3195: every setting carries a Tuning page topic group."""

from llm_bawt.setting_definitions import SETTING_DEFINITIONS, SETTING_GROUPS


# Registered so every read has a declared default, but not offered on Tuning (TASK-3996).
NOT_ON_TUNING = {
    "bawthub_mcp_tool_allowlist", "bots_house_assign_capability", "history_reload_ttl_seconds",
    "live_voice_model", "live_voice_name", "live_voice_answers", "narrates_calls", "narrator_model",
    "temperature", "top_p", "agent_compact_size", "job_model_source",
    "web_search", "web_search_model",  # their own page
}


def test_every_definition_has_a_known_group_or_is_deliberately_off_tuning():
    missing = {k for k, d in SETTING_DEFINITIONS.items() if d.group not in SETTING_GROUPS}
    assert missing == NOT_ON_TUNING


def test_schema_route_exposes_group_and_order():
    import asyncio

    from llm_bawt.service.routes.config import get_config_schema

    body = asyncio.run(get_config_schema(bot_type=None))
    assert body["groups"] == list(SETTING_GROUPS)
    assert not NOT_ON_TUNING & set(body["settings"])
    assert body["settings"]["mcp_always_loaded_tools"]["group"] == "Claude Code agents"
