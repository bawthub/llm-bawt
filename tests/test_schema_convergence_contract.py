"""Source-owned schema facts that must agree with the migrated tables."""

from __future__ import annotations

from sqlalchemy import BigInteger, Boolean, String, Text

from llm_bawt.profiles import EntityProfile
from llm_bawt.runtime_settings import BotProfile
from llm_bawt.sessions.chat_pending_questions import PendingQuestion
from llm_bawt.sessions.tool_call_store import ToolCallRecord


def test_fresh_schema_column_contract():
    bot = BotProfile.__table__.c
    assert isinstance(bot.endpoint_id.type, BigInteger)
    for name, default in (
        ("tts_mode", "false"),
        ("include_summaries", "true"),
        ("include_in_global_search", "true"),
    ):
        column = bot[name]
        assert isinstance(column.type, Boolean)
        assert not column.nullable
        assert str(column.server_default.arg) == default

    summary = EntityProfile.__table__.c.summary
    assert isinstance(summary.type, Text) and summary.nullable
    origin = PendingQuestion.__table__.c.origin_harness
    assert isinstance(origin.type, String) and origin.type.length == 32
    assert not origin.nullable and str(origin.server_default.arg) == "'claude'"
    payload = ToolCallRecord.__table__.c.result_payload_available
    assert not payload.nullable and str(payload.server_default.arg) == "false"
    for name in ("tool_use_id", "parent_tool_use_id", "approval_request_id", "approval_status"):
        column = ToolCallRecord.__table__.c[name]
        assert column.type.length is None  # SQLModel AutoString compiles to unbounded VARCHAR
