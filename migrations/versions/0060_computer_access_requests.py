"""Bots waiting for computer access (TASK-4520).

A bot that asked for the computer waits here until a person decides, so Home
and the board can show it. What it asked for stays in the chat, never here.

Revision ID: 0060_computer_access_requests
Revises: 0059_one_claude_size
Create Date: 2026-12-26
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_relations

revision = "0060_computer_access_requests"
down_revision = "0059_one_claude_size"
branch_labels = None
depends_on = None

TABLES = {
    "computer_access_requests": """
        CREATE TABLE computer_access_requests (
            bot_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(100) NOT NULL,
            -- The card the bot was working on; '' for plain chat.
            task_ref VARCHAR(64) NOT NULL DEFAULT '',
            turn_id VARCHAR(128) NOT NULL,
            -- The user message whose turn asked: what a link opens.
            message_id VARCHAR(128),
            -- "Not now" on a card's request: off Home, still told when access comes on.
            dismissed_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (bot_id, user_id, task_ref)
        )
    """,
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0060_computer_access_requests inspects the live catalog; run it online, not with --sql")
    ensure_relations(op.get_bind(), TABLES)


def downgrade() -> None:
    # Preserve all rows.
    pass
