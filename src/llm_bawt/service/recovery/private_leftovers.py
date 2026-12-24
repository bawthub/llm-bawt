"""Remove private-conversation text that earlier versions saved (TASK-3968).

Before the fix, a private session's replies were written by the terminal
protocol and its prompts by the delivery queue. Private text must not be kept,
so startup deletes those messages and blanks the content of finished rows. It
only touches sessions created private, never an open turn or a waiting
delivery, and finds nothing once an install is clean.
"""
from __future__ import annotations

import asyncio
from typing import Any

from sqlalchemy import text as sa_text

from ...sessions.private_prompts import PLACEHOLDER, PROMPT_KEY
from .base import Plan, RecoveryStep, SweepScope

_MESSAGES = "messages m WHERE m.session_id = :sid"
_TURNS = """turn_logs t WHERE t.history_session_id = :sid AND t.bot_id = :bot
    AND t.ended_at IS NOT NULL
    AND (t.terminal_protocol_state IS NULL
         OR t.terminal_protocol_state IN ('published', 'publication_expired'))
    AND (COALESCE(t.user_prompt, '') <> '' OR COALESCE(t.response_text, '') <> ''
         OR COALESCE(t.reasoning, '') <> '' OR t.terminal_snapshot_json IS NOT NULL)"""
_DELIVERIES = f"""inter_bot_deliveries d WHERE d.target_bot_id = :bot
    AND d.payload_json->>'session_id' = :sid
    AND d.status IN ('DELIVERED', 'FAILED', 'CANCELLED')
    AND NOT (d.payload_json ? '{PROMPT_KEY}') AND d.message <> :placeholder"""


class PrivateLeftoversStep(RecoveryStep):
    name = "private_leftovers"

    async def detect(self, scope: SweepScope) -> list[dict[str, Any]]:
        def read() -> list[dict[str, Any]]:
            with scope.engine.connect() as conn:
                sessions = conn.execute(sa_text(
                    "SELECT id, bot_id FROM sessions WHERE is_private")).mappings().all()
                found = []
                for row in sessions:
                    if not scope.includes(row["bot_id"]):
                        continue
                    params = {"sid": row["id"], "bot": row["bot_id"], "placeholder": PLACEHOLDER}
                    if any(conn.execute(sa_text(f"SELECT 1 FROM {rows} LIMIT 1"), params).first()
                           for rows in (_MESSAGES, _TURNS, _DELIVERIES)):
                        found.append({"session_id": row["id"], "bot_id": row["bot_id"]})
                return found

        return await asyncio.to_thread(read)

    async def plan(self, scope: SweepScope, candidate: dict[str, Any]) -> Plan:
        return Plan("remove_private_text")

    async def apply(self, scope: SweepScope, candidate: dict[str, Any], plan: Plan) -> dict[str, Any] | None:
        def clean() -> dict[str, Any]:
            params = {"sid": candidate["session_id"], "bot": candidate["bot_id"], "placeholder": PLACEHOLDER}
            with scope.engine.begin() as conn:
                return {
                    "messages": conn.execute(sa_text(f"DELETE FROM {_MESSAGES}"), params).rowcount,
                    "turns": conn.execute(sa_text(f"""
                        UPDATE turn_logs SET user_prompt='', response_text='', reasoning=NULL,
                            error_text=CASE WHEN COALESCE(error_text, '') = '' THEN error_text ELSE '' END,
                            tool_calls_json=NULL, request_json='{{"messages": []}}',
                            terminal_snapshot_json=NULL
                        WHERE id IN (SELECT t.id FROM {_TURNS})
                    """), params).rowcount,
                    "deliveries": conn.execute(sa_text(f"""
                        UPDATE inter_bot_deliveries SET message=:placeholder,
                            payload_json=(payload_json - 'client_system_context')
                                || jsonb_build_object('messages', jsonb_build_array(
                                    jsonb_build_object('role', 'user', 'content', CAST(:placeholder AS text))))
                        WHERE id IN (SELECT d.id FROM {_DELIVERIES})
                    """), params).rowcount,
                }

        return await asyncio.to_thread(clean)
