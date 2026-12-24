"""Parts of revision 0022 for tests that build a small ``messages`` table by hand."""

from __future__ import annotations

from sqlalchemy import text

from llm_bawt.utils import alembic_state


def messages_revision():
    return alembic_state._script().get_revision("0022_messages").module


def install_message_search(conn) -> None:
    conn.execute(text("ALTER TABLE messages ADD COLUMN content_tsv TSVECTOR"))
    messages_revision().install_search(conn)


def create_ownership_activations(conn) -> None:
    conn.execute(text(messages_revision().TABLES["memory_ownership_activations"]))
