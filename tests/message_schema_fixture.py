"""Migrated tables for tests that build only a few tables by hand."""

from __future__ import annotations

from sqlalchemy import text

from llm_bawt.utils import alembic_state


def messages_revision():
    return alembic_state._script().get_revision("0022_messages").module


def install_message_search(conn) -> None:
    conn.execute(text("ALTER TABLE messages ADD COLUMN content_tsv TSVECTOR"))
    messages_revision().install_search(conn)


def create_companion_tables(conn) -> None:
    for ddl in alembic_state._script().get_revision("0023_companion_memory").module.TABLES.values():
        conn.execute(text(ddl))


def create_ownership_activations(conn) -> None:
    conn.execute(text(messages_revision().TABLES["memory_ownership_activations"]))
