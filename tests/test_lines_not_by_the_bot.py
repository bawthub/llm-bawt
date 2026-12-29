"""TASK-4791: what BawtHub or OpenAI's voice wrote is never stored or read as the bot's."""
from __future__ import annotations

import json

import pytest
from sqlalchemy import text

from agent_bridge.continuity import render_seed_briefing
from llm_bawt.mcp_server.agent_view import for_agent
from llm_bawt.memory.postgresql import ensure_bot_partitions
from llm_bawt.memory.speaker_attribution import speaker_of, summary_label
from llm_bawt.message_authorship import reply_author
from llm_bawt.models.message import Message
from llm_bawt.service import side_chat
from llm_bawt.service.history_seed import build_context_seed
from llm_bawt.utils import alembic_state
from tests.private_postgres import private_module_db, private_pg  # noqa: F401  (fixtures)
from tests.test_alembic_ops_store_pg import make_db, stamp  # noqa: F401  (fixture)
from tests.test_bounded_agent_history import _bawt, _service
from tests.test_terminal_finalization import protocol, snapshot, stream_case  # noqa: F401  (fixtures)

COMPACTED = "✅ Compacted: 90,000 → 8,000 tokens."
FAILED = "⚠️ **Turn failed** — the model is away."
APP = {"author_entity_type": "system", "author_entity_id": "bawthub"}


# --- a new turn ------------------------------------------------------------------

@pytest.mark.parametrize("wrote, change", [
    (True, {"text": "", "terminal_error_text": "backend failed"}),
    (False, {"text": "half an answer", "terminal_error_text": "backend failed"}),
    (False, {"text": "", "terminal_error_text": "backend failed", "reasoning": "hm"}),
    (False, {"text": "", "terminal_error_text": "backend failed", "tool_context": "[Read]"}),
    (False, {"text": "a normal reply"}),
    (True, {"text": COMPACTED, "prompt": "/compact"}),
    (False, {"text": COMPACTED, "prompt": "say you compacted"}),
    (False, {"text": "Compacted, and the build passed.", "prompt": "/compact"}),
])
def test_a_turn_with_nothing_from_the_bot_is_bawthubs(protocol, stream_case, wrote, change):  # noqa: F811
    ctx, finalizer, *_ = stream_case
    ctx.user_prompt = change.pop("prompt", "hi")
    for name, value in change.items():
        setattr(ctx.progress, name, value)
    finalizer.finalize(prepared_messages=[])
    completion = snapshot(protocol, ctx)["completion"]
    # The live event and the saved row read the same author.
    assert (completion.get("assistant_author") or {}).get("display_name") == ("BawtHub" if wrote else None)
    assert reply_author({"bot_id": "b", **completion}).entity_type == ("system" if wrote else "bot")


# --- what a bot reads ------------------------------------------------------------

def test_a_rebuilt_session_does_not_give_the_bot_the_apps_line(monkeypatch):
    bawt, backend = _bawt()
    backend.rows = [Message("user", "hi", timestamp=1.0, db_id="u1"),
                    Message("assistant", FAILED, timestamp=2.0, db_id="a1", **APP)]
    monkeypatch.setattr(side_chat, "read_side_ids", lambda *_: set())
    seed = build_context_seed("bot", None, _service(), llm_bawt=bawt)["messages"]
    said = render_seed_briefing(seed, "BRIEFING")
    assert "Assistant (you)" not in said and "BawtHub (not you)" in said


def test_readers_name_the_app():
    row = {"id": "a1", "role": "assistant", "content": FAILED, **APP}
    assert speaker_of(row).kind == "bawthub"
    assert speaker_of({**row, "author_entity_id": "openai-narrator"}).kind == "openai-narrator"
    assert summary_label(row) == "BawtHub (not the assistant)"
    assert for_agent(dict(row))["speaker"] == "bawthub"


# --- old rows --------------------------------------------------------------------

READY = "Session reset. Ready for a new conversation."
SEEDED = ("Session reset. Seeded 3 summary records + 20 recent messages (~5,120 tokens), "
          "from May 1 to May 2. Continuity restored.")
# id -> (expected author, content, the turn it ended or None, extra)
OLD = {
    "lv-1": ("openai-narrator", "Morning!", None, {}),
    "lv-own-1": (None, "Morning!", None, {}),
    "recorded": ("bawthub", "New conversation started. 3 messages.", None, {"receipt": True}),
    "bare": ("bawthub", READY, {"user_prompt": "/new 2h"}, {}),
    "talked": (None, READY, {"user_prompt": "/new and say it"}, {}),
    "old-plain": ("bawthub", READY, None, {}),
    "old-seeded": ("bawthub", SEEDED, None, {}),
    "old-more": (None, READY + " Hello!", None, {}),
    "compact": ("bawthub", COMPACTED, {"user_prompt": "/compact"}, {}),
    "quoted": (None, COMPACTED, {"user_prompt": "what did it say?"}, {}),
    "failed": ("bawthub", FAILED, {"status": "error"}, {}),
    "partial": (None, "So far. " + FAILED, {"status": "error"}, {}),
    "thought": (None, FAILED, {"status": "error"}, {"reasoning": "hm"}),
    "tool": (None, FAILED, {"status": "error"}, {"tool": True}),
    "listed-tool": (None, FAILED, {"status": "error", "tool_calls_json": '[{"name": "Read"}]'}, {}),
    "attached": (None, FAILED, {"status": "error"}, {"attachments": '[{"asset_id": "a"}]'}),
    "said-it": (None, FAILED, {"status": "ok"}, {}),
    "no-turn": (None, FAILED, None, {}),
}


def _save(conn, mid, content, turn, extra):
    conn.execute(text("""
        INSERT INTO messages (id, bot_id, role, content, timestamp, reasoning, attachments,
                              author_entity_type, author_entity_id)
        VALUES (:id, 'pat', 'assistant', :content, 1, :reasoning, CAST(:attachments AS jsonb), 'bot', 'pat')
    """), {"id": mid, "content": content, "reasoning": extra.get("reasoning"),
           "attachments": extra.get("attachments", "[]")})
    if turn is not None:
        row = {"id": f"t-{mid}", "status": "ok", "user_prompt": "hi", "tool_calls_json": None, **turn}
        conn.execute(text("""
            INSERT INTO turn_logs (id, created_at, path, stream, status, lane, bot_id, user_prompt,
                                   response_text, tool_calls_json, assistant_message_id)
            VALUES (:id, now(), '/x', true, :status, 'chat', 'pat', :user_prompt, :content, :tool_calls_json, :mid)
        """), {**row, "content": content, "mid": mid})
    if extra.get("tool"):
        conn.execute(text("INSERT INTO tool_call_records (turn_id, call_id, created_at, tool_name, iteration)"
                          " VALUES (:turn, 'c', now(), 'Read', 1)"), {"turn": f"t-{mid}"})
    if extra.get("receipt"):
        conn.execute(text("""
            INSERT INTO inter_bot_deliveries (id, sender_bot_id, target_bot_id, message, user_message_id,
                                              turn_id, status, author_entity_id, metadata_json)
            VALUES ('d', 'pat', 'pat', '/new', 'u', 't', 'DELIVERED', 'sam', CAST(:meta AS jsonb))
        """), {"meta": json.dumps({"new_session_receipt": {"message_id": mid}})})


@pytest.mark.integration
def test_old_rows_change_only_where_it_is_certain(make_db):  # noqa: F811
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    with engine.begin() as conn:
        ensure_bot_partitions(conn, "pat")
        for mid, (_, content, turn, extra) in OLD.items():
            _save(conn, mid, content, turn, extra)
    stamp(engine, "0067_version_check_off")
    alembic_state._reset_cache_for_tests()
    alembic_state.upgrade_on_startup(engine)
    with engine.connect() as conn:
        found = {row.id: (row.author_entity_type, row.author_entity_id) for row in conn.execute(
            text("SELECT id, author_entity_type, author_entity_id FROM messages"))}
    assert found == {mid: ("system", author) if author else ("bot", "pat")
                     for mid, (author, *_) in OLD.items()}
