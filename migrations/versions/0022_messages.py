"""Messages, forgotten messages, stored message search and ownership markers.

Takes the tables over from the runtime bootstrap (TASK-3977). A fresh database
gets them complete. On an existing one only what is missing is added, so a
database the previous release ran on needs no DDL. Each bot's partitions are
still created by the app when the bot first writes.

An install that never ran the old by-hand search upgrade gets it here: every
message is indexed once, in this transaction.

Revision ID: 0022_messages
Revises: 0021_sessions
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0022_messages"
down_revision = "0021_sessions"
branch_labels = None
depends_on = None

TABLES = {
    # An existing install without fk_messages_session keeps running without it:
    # messages whose session is gone would make the constraint fail.
    "messages": """
        CREATE TABLE messages (
            bot_id VARCHAR(64) NOT NULL,
            id VARCHAR(36) NOT NULL,
            role VARCHAR(20) NOT NULL,
            content TEXT NOT NULL,
            timestamp DOUBLE PRECISION NOT NULL,
            session_id VARCHAR(36),
            summarized BOOLEAN DEFAULT FALSE,
            summary_metadata JSONB,
            recalled_history BOOLEAN DEFAULT FALSE,
            attachments JSONB NOT NULL DEFAULT '[]'::jsonb,
            reasoning TEXT,
            interrupt_source_message_id VARCHAR(36),
            interrupt_content_offset INTEGER,
            author_entity_type VARCHAR(16),
            author_entity_id VARCHAR(100),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            content_tsv TSVECTOR,
            PRIMARY KEY (bot_id, id),
            CONSTRAINT fk_messages_session FOREIGN KEY (session_id) REFERENCES sessions(id)
        ) PARTITION BY LIST (bot_id)
    """,
    "forgotten_messages": """
        CREATE TABLE forgotten_messages (
            bot_id VARCHAR(64) NOT NULL,
            id VARCHAR(36) NOT NULL,
            role VARCHAR(20) NOT NULL,
            content TEXT NOT NULL,
            timestamp DOUBLE PRECISION NOT NULL,
            session_id VARCHAR(36),
            summarized BOOLEAN DEFAULT FALSE,
            summary_metadata JSONB,
            recalled_history BOOLEAN DEFAULT FALSE,
            attachments JSONB NOT NULL DEFAULT '[]'::jsonb,
            reasoning TEXT,
            interrupt_source_message_id VARCHAR(36),
            interrupt_content_offset INTEGER,
            author_entity_type VARCHAR(16),
            author_entity_id VARCHAR(100),
            created_at TIMESTAMP,
            forgotten_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (bot_id, id)
        ) PARTITION BY LIST (bot_id)
    """,
    "memory_ownership_activations": """
        CREATE TABLE memory_ownership_activations (
            bot_id TEXT PRIMARY KEY,
            mode TEXT NOT NULL CHECK (mode IN ('new', 'inferred', 'attested', 'mark_only')),
            owner_user_id TEXT,
            actor_id TEXT NOT NULL,
            activated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
            counts JSONB NOT NULL DEFAULT '{}'::jsonb
        )
    """,
}

_AUTHOR_AND_INTERRUPT = {
    "author_entity_type": "VARCHAR(16)",
    "author_entity_id": "VARCHAR(100)",
    "interrupt_source_message_id": "VARCHAR(36)",
    "interrupt_content_offset": "INTEGER",
}
ADDED_COLUMNS = {
    "messages": {**_AUTHOR_AND_INTERRUPT, "content_tsv": "TSVECTOR"},
    "forgotten_messages": {
        **_AUTHOR_AND_INTERRUPT,
        "summarized": "BOOLEAN DEFAULT FALSE",
        "summary_metadata": "JSONB",
        "recalled_history": "BOOLEAN DEFAULT FALSE",
        "attachments": "JSONB NOT NULL DEFAULT '[]'::jsonb",
        "reasoning": "TEXT",
    },
}

INDEXES = {
    "idx_messages_timestamp": "messages (timestamp)",
    "idx_messages_session_ts": "messages (session_id, timestamp DESC)",
    "messages_content_trgm_idx": "messages USING gin (content gin_trgm_ops)",
}

SEARCH_INDEX = "messages_content_tsv_idx"
SEARCH_TRIGGER = "messages_content_tsv_fill"
# A tsvector is capped at 1 MB. Longer content is indexed from its first
# 100,000 characters instead of failing the write.
SEARCH_FUNCTIONS = {
    "messages_content_tsv": """
    CREATE OR REPLACE FUNCTION messages_content_tsv(content text) RETURNS tsvector
    LANGUAGE plpgsql IMMUTABLE STRICT PARALLEL SAFE AS $fn$
BEGIN
    RETURN to_tsvector('english'::regconfig, content);
EXCEPTION WHEN program_limit_exceeded THEN
    RETURN to_tsvector('english'::regconfig, left(content, 100000));
END
$fn$
    """,
    "messages_content_tsv_fill": """
    CREATE OR REPLACE FUNCTION messages_content_tsv_fill() RETURNS trigger
    LANGUAGE plpgsql AS $fn$
BEGIN
    NEW.content_tsv := messages_content_tsv(NEW.content);
    RETURN NEW;
END
$fn$
    """,
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0022_messages inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    # Indexing a long history can outlast the app's limit for one statement.
    timeout = conn.execute(text("SELECT current_setting('statement_timeout')")).scalar_one()
    conn.execute(text("SELECT set_config('statement_timeout', '0', true)"))
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
    created = ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        if table not in created:
            ensure_columns(conn, table, {name: (sql_type, None) for name, sql_type in columns.items()})
    ensure_relations(conn, {name: f"CREATE INDEX {name} ON {target}" for name, target in INDEXES.items()})
    install_search(conn)
    conn.execute(text("SELECT set_config('statement_timeout', :timeout, true)"), {"timeout": timeout})


def install_search(conn) -> None:
    """Make ``messages.content_tsv`` filled, kept up to date and indexed.

    Does nothing where the functions, and every partition's trigger and index,
    already work.
    """
    functions = all(
        conn.execute(text("SELECT prosrc FROM pg_proc WHERE oid = to_regproc(:name)"), {"name": name}).scalar()
        == ddl.split("$fn$")[1]
        for name, ddl in SEARCH_FUNCTIONS.items())
    # Each partition has its own copy of the trigger, which can be disabled alone.
    trigger = functions and conn.execute(text("""
        SELECT bool_and(EXISTS (
            SELECT 1 FROM pg_trigger
            WHERE tgrelid = t.relid AND tgname = :name
              AND tgenabled = 'O' AND tgfoid = to_regproc('messages_content_tsv_fill')
              AND strpos(pg_get_triggerdef(oid), ' BEFORE INSERT OR UPDATE OF content ON ') > 0
              AND strpos(pg_get_triggerdef(oid), ' FOR EACH ROW EXECUTE FUNCTION ') > 0))
        FROM pg_partition_tree(to_regclass('messages')) t
    """), {"name": SEARCH_TRIGGER}).scalar_one() is True
    index = conn.execute(text("""
        SELECT bool_and(x.indisvalid AND x.indisready)
               AND bool_or(x.indrelid = to_regclass('messages')
                           AND pg_get_indexdef(x.indexrelid) LIKE '% USING gin (content_tsv)')
        FROM pg_partition_tree(to_regclass(:name)) t JOIN pg_index x ON x.indexrelid = t.relid
    """), {"name": SEARCH_INDEX}).scalar_one() is True
    ready = trigger and index
    # Dropping a parent index drops its partitions' indexes; the others found
    # here are leftovers of an interrupted build. The to_tsvector() index is the
    # one search used before the stored column.
    for name in conn.execute(text("""
        SELECT x.indexrelid::regclass::text
        FROM pg_partition_tree(to_regclass('messages')) t
        JOIN pg_index x ON x.indrelid = t.relid
        JOIN pg_class i ON i.oid = x.indexrelid
        WHERE NOT i.relispartition
          AND (pg_get_indexdef(i.oid) LIKE '% USING gin (to_tsvector(''english''::regconfig, content))'
               OR (NOT :ready AND (i.relname = :name
                                   OR pg_get_indexdef(i.oid) LIKE '% USING gin (content_tsv)')))
    """), {"ready": ready, "name": SEARCH_INDEX}).scalars().all():
        conn.execute(text(f"DROP INDEX {name}"))
    if ready:
        return
    for function in SEARCH_FUNCTIONS.values():
        conn.execute(text(function))
    if not trigger:
        conn.execute(text(
            f"CREATE OR REPLACE TRIGGER {SEARCH_TRIGGER} BEFORE INSERT OR UPDATE OF content"
            " ON messages FOR EACH ROW EXECUTE FUNCTION messages_content_tsv_fill()"))
    # Without a working trigger an edited message kept its old words, so
    # compare rather than fill only the empty ones.
    conn.execute(text(
        "UPDATE messages SET content_tsv = messages_content_tsv(content)"
        " WHERE content_tsv IS DISTINCT FROM messages_content_tsv(content)"))
    conn.execute(text(f"CREATE INDEX {SEARCH_INDEX} ON messages USING gin (content_tsv)"))


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
