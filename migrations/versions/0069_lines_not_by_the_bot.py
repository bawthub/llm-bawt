"""Lines a bot never wrote stop being stored as its own (TASK-4791).

New ones get their author when they are written. Of the old ones, only those
that can be told for certain change: a reply that also holds the bot's own
words, thoughts, tool calls or files stays the bot's.

Revision ID: 0069_lines_not_by_the_bot
Revises: 0068_usage_summary_switch
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import op

revision = "0069_lines_not_by_the_bot"
down_revision = "0068_usage_summary_switch"
branch_labels = None
depends_on = None

TABLES = ("messages", "forgotten_messages")

# What OpenAI's voice said on a call. ``lv-own-`` is the bot's own short version.
_NARRATOR = "m.id LIKE 'lv-%' AND m.id NOT LIKE 'lv-own-%'"

# The message a reset recorded as its receipt.
_RECORDED = """m.id IN (
    SELECT d.metadata_json -> 'new_session_receipt' ->> 'message_id' FROM inter_bot_deliveries d
    WHERE d.metadata_json -> 'new_session_receipt' ->> 'message_id' IS NOT NULL)"""

# A receipt with no such record: the whole reply to a bare /new. From before
# turns were kept, the exact old sentence directly after the user's bare /new,
# which no model ever answered. bool_and is NULL when there is no turn.
_RESET = r"""m.content ~ '^(New conversation started\.|Session reset\.)' AND COALESCE(
    (SELECT bool_and(btrim(COALESCE(t.user_prompt, '')) ~ '^/new(\s+\d+[mhdwk])?$')
     FROM turn_logs t WHERE t.assistant_message_id = m.id),
    m.content ~ '^Session reset\. (Ready for a new conversation\.$|Seeded \d+ [^\n]* tokens\)[^\n]*$)'
    AND (SELECT p.role = 'user' AND btrim(p.content) ~ '^/new(\s+\d+[mhdwk])?$' FROM {table} p
         WHERE p.bot_id = m.bot_id AND p.timestamp < m.timestamp ORDER BY p.timestamp DESC LIMIT 1))"""

# The bridge's line for a /compact it recorded doing, as the whole reply, and a
# failure note with nothing from the bot.
_COMPACT = (r"^\s*(🗜️ Compacting conversation to free up context…\s*)?"
            r"(✅ Compacted: \S+ → \S+ tokens( \(-?\d+% freed\))?\."
            r"|✅ Conversation compacted\.|ℹ️ Nothing to compact — [^\n]*)\s*$")
_TURN = r"""m.content ~ '^\s*(✅|ℹ️|🗜️|⚠️ \*\*)' AND m.id IN (
    SELECT t.assistant_message_id FROM turn_logs t
    WHERE t.assistant_message_id = m.id AND t.response_text = m.content
      AND COALESCE(m.reasoning, '') = '' AND COALESCE(t.reasoning, '') = ''
      AND COALESCE(NULLIF(m.attachments::text, 'null'), '[]') = '[]'
      AND COALESCE(NULLIF(btrim(t.tool_calls_json), ''), '[]') IN ('[]', 'null')
      AND NOT EXISTS (SELECT 1 FROM tool_call_records r WHERE r.turn_id = t.id)
      AND ((t.user_prompt ~ '^\s*/compact(\s|$)' AND m.content ~ '""" + _COMPACT + r"""'
            AND t.token_usage_json ~ '"context_action":\s*"compact"')
        OR (t.status = 'error' AND m.content ~ ('^⚠️ \*\*(Turn failed|Model not answering|Model too slow'
            '|Model temporarily unavailable|Model out of room)\*\* — ')))
)"""


def _credit(table: str, author: str, rule: str) -> None:
    op.execute(f"""
        UPDATE {table} m SET author_entity_type = 'system', author_entity_id = '{author}'
        WHERE m.role = 'assistant' AND COALESCE(m.author_entity_type, 'bot') = 'bot' AND {rule.replace("{table}", table)}
    """.replace(":", r"\:"))


def upgrade() -> None:
    for table in TABLES:
        _credit(table, "openai-narrator", _NARRATOR)
        _credit(table, "bawthub", _RECORDED)
        _credit(table, "bawthub", _RESET)
        _credit(table, "bawthub", _TURN)


def downgrade() -> None:
    for table in TABLES:
        op.execute(f"""
            UPDATE {table} m SET author_entity_type = 'bot', author_entity_id = s.bot_id
            FROM sessions s WHERE s.id = m.session_id AND m.role = 'assistant'
              AND m.author_entity_type = 'system' AND m.author_entity_id IN ('openai-narrator', 'bawthub')
        """)
