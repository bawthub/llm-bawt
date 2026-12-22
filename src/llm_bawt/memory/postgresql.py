"""PostgreSQL memory backend for llm-bawt with pgvector support.

This backend uses PostgreSQL with the pgvector extension for semantic similarity search.

Storage layout (TASK-571): two LIST-partitioned parent tables, one
partition per bot:

  - ``messages``            PARTITION BY LIST (bot_id) — permanent message storage
  - ``forgotten_messages``  PARTITION BY LIST (bot_id) — soft-deleted messages

Each bot's partition is named ``<parent>_p_<sanitized_bot_id>`` (e.g.
``messages_p_snark``) and the backend addresses its own bot's partition
DIRECTLY — a query against ``messages_p_snark`` physically cannot return
another bot's rows, preserving the hard per-bot isolation the legacy
``<bot>_messages`` shard tables provided. Cross-bot features (Spotlight
search, source listing) query the parent with ``bot_id`` in the select
list instead of UNION-ALL-ing shards.

Each partition carries ``ALTER COLUMN bot_id SET DEFAULT '<bot>'`` so the
existing INSERT statements (which don't mention bot_id) keep working
unchanged; the partition bound guarantees correctness.
"""

import logging
import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Column, DateTime, JSON, MetaData, String, Table, text

from .base import MemoryBackend
from .postgresql_messages import PostgreSQLMessageMixin
from .session_unique_index import ensure_fresh_sessions_index
from .message_store import (
    FORGOTTEN_PARENT,
    MESSAGES_PARENT,
    MessageRowStore,
    ensure_message_parent_tables,
    get_forgotten_message_table,
    get_message_table,
    message_parent_indexes,
)
from ..utils.schema import SchemaBootstrapGuard, ensure_columns, ensure_relations
# Compatibility export; policy and storage must use exactly the same mapping.
from ..utils.bot_partition import sanitize_table_name as _sanitize_table_name

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Partitioned parent tables (TASK-571)
# ---------------------------------------------------------------------------

# Parent table names. Message parents are owned by message_store and re-exported
# here for compatibility with existing migrations/routes.
PARENT_TABLES = (MESSAGES_PARENT, FORGOTTEN_PARENT)


def partition_name(base: str, bot_id: str) -> str:
    """Single authority for a bot's partition name: ``<base>_p_<sanitized>``.

    ``base`` is one of the parent table names (``messages`` /
    ``forgotten_messages``); ``bot_id`` may be raw — it is sanitized here.
    """
    return f"{base}_p_{_sanitize_table_name(bot_id)}"


def ensure_parent_tables(conn, embedding_dim: int = 384) -> None:
    """Create the LIST-partitioned message parent tables + parent indexes.

    Idempotent (CREATE ... IF NOT EXISTS throughout). Indexes created on the
    parent are templates: every partition gets its own physical index.
    """
    ensure_message_parent_tables(conn)
    from .ownership_migration import ensure_schema as ensure_ownership_schema
    ensure_ownership_schema(conn)

    # Each index runs under a SAVEPOINT (begin_nested) so a single failure
    # doesn't abort the enclosing transaction.
    # Only missing indexes: a no-op CREATE INDEX on the partitioned parent
    # still locks it and every partition (TASK-3320).
    present = {
        sql for sql in message_parent_indexes()
        if conn.execute(text("SELECT to_regclass(:n)"),
                        {"n": re.search(r"IF NOT EXISTS (\w+)", sql).group(1)}).scalar()
    }
    for idx_sql in message_parent_indexes():
        if idx_sql in present:
            continue
        try:
            with conn.begin_nested():
                conn.execute(text(idx_sql))
        except Exception as e:
            logger.debug(f"Parent index creation (may already exist): {e}")


def ensure_bot_partitions(conn, bot_id: str) -> None:
    """Create (idempotently) one partition per parent table for ``bot_id``.

    The partition NAME uses the sanitized identifier; the partition VALUE is
    the sanitized bot id too — deliberately: the sanitized form IS the bot's
    storage identity today (it's what the legacy shard-table prefix was), so
    every consumer (scheduler aggregates, global-search exclusion sets,
    Spotlight ``source`` attribution) keeps exactly the identity it already
    used. A per-partition column DEFAULT makes bot_id transparent to the
    existing INSERTs, which never mention it.

    No DEFAULT (catch-all) partition on purpose: an unprovisioned bot_id
    write fails loudly instead of silently pooling — and this function makes
    that unreachable in practice (it runs at every backend init).

    Concurrent init of the same new bot races CREATE TABLE — PG serializes on
    the table name; the loser's duplicate error is swallowed.
    """
    sanitized = _sanitize_table_name(bot_id)
    for base in PARENT_TABLES:
        part = f"{base}_p_{sanitized}"
        # This catalog probe is intentionally ahead of every DDL statement.
        # ``IF NOT EXISTS`` still takes heavyweight relation locks, so issuing
        # CREATE/ALTER on every cold process start made a read path capable of
        # blocking behind its own open SELECT transaction (TASK-739).
        exists = conn.execute(
            text("SELECT to_regclass(:partition_name)"),
            {"partition_name": part},
        ).scalar()
        if exists:
            continue
        try:
            # SAVEPOINT so a create race doesn't abort the enclosing txn
            # before the existence re-check below.
            #
            # Build the table standalone, then attach it. ``CREATE TABLE ...
            # PARTITION OF`` takes ACCESS EXCLUSIVE on the parent, so a running
            # pg_dump failed a new bot's first message, and the queued lock
            # stalled every other bot's reads. ATTACH takes only SHARE UPDATE
            # EXCLUSIVE; it adopts the copied indexes and adds the parent's
            # triggers and foreign keys (TASK-3769).
            with conn.begin_nested():
                conn.execute(text(
                    f"CREATE TABLE {part} (LIKE {base} INCLUDING ALL)"
                ))
                conn.execute(text(
                    f"ALTER TABLE {part} ALTER COLUMN bot_id SET DEFAULT '{sanitized}'"
                ))
                conn.execute(text(
                    f"ALTER TABLE {base} ATTACH PARTITION {part} "
                    f"FOR VALUES IN ('{sanitized}')"
                ))
        except Exception as e:
            # Duplicate-table race from a concurrent backend init, or the
            # partition already exists with the same bound. Idempotent-ish:
            # verify existence before treating as fatal.
            exists = conn.execute(
                text("SELECT to_regclass(:partition_name)"),
                {"partition_name": part},
            ).scalar()
            if not exists:
                raise
            logger.debug(f"Partition {part} creation race (already exists): {e}")


# Memory backends share the process-wide engine (TASK-202): see
# llm_bawt.utils.db.get_shared_engine. All bots talk to the same Postgres
# database — only table names differ — so they all share one pool.


# Shared metadata for table definitions
metadata = MetaData()

# Shared sessions table (not per-bot — sessions are first-class entities,
# scoped by bot_id column rather than a separate table per bot).
# Schema:
#   id          UUID primary key (matches messages.session_id)
#   bot_id      Which bot the session belongs to
#   started_at  When the session opened
#   ended_at    When the session was closed (NULL while active)
#   status      'active' | 'archived' | 'deleted' (TASK-250; legacy rows may
#               still read 'completed' — normalized to 'archived' on read)
#   archived_at When the session left the active state (NULL while active)
#   metadata    JSONB grab-bag for future extensibility
sessions_table = Table(
    "sessions",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("bot_id", String(64), nullable=False),
    # TASK-284: raw history is namespaced (bot_id, user_id), so the session —
    # the thread boundary — must carry the user dimension too. Nullable for
    # back-compat with legacy rows (migrated to a per-(bot,user) legacy session).
    Column("user_id", String(64), nullable=True),
    Column("started_at", DateTime, nullable=False, default=_utcnow),
    Column("ended_at", DateTime, nullable=True),
    Column("status", String(16), nullable=False, default="active"),
    # TASK-250: when the session left the active state (archive timestamp).
    Column("archived_at", DateTime, nullable=True),
    Column("session_metadata", JSON, nullable=True),
    extend_existing=True,
)


def get_message_table_pg(bot_id: str) -> Table:
    """Compatibility wrapper for one bot's canonical message partition."""
    return get_message_table(
        metadata,
        partition_name(MESSAGES_PARENT, bot_id),
        _utcnow,
    )


def get_forgotten_table_pg(bot_id: str) -> Table:
    """Compatibility wrapper for one bot's forgotten message partition."""
    return get_forgotten_message_table(
        metadata,
        partition_name(FORGOTTEN_PARENT, bot_id),
        _utcnow,
    )


class PostgreSQLMemoryBackend(
    PostgreSQLMessageMixin, MemoryBackend
):
    """PostgreSQL message-history backend (permanent, partitioned per bot).
    
    Configuration (via environment variables or .env):
        LLM_BAWT_POSTGRES_HOST: Database host (default: localhost)
        LLM_BAWT_POSTGRES_PORT: Database port (default: 5432)
        LLM_BAWT_POSTGRES_USER: Database user
        LLM_BAWT_POSTGRES_PASSWORD: Database password
        LLM_BAWT_POSTGRES_DATABASE: Database name (default: llm_bawt)
    """
    
    # Embedding dimension (matches sentence-transformers all-MiniLM-L6-v2)
    EMBEDDING_DIM = 384
    _schema_guard = SchemaBootstrapGuard()
    
    def __init__(
        self,
        config: Any,
        bot_id: str = "",
        embedding_dim: int | None = None,
        *,
        provision_schema: bool = True,
    ):
        super().__init__(config, bot_id=bot_id)
        
        # Get embedding settings from config
        self.embedding_model = getattr(config, 'MEMORY_EMBEDDING_MODEL', 'all-MiniLM-L6-v2')
        if embedding_dim is None:
            embedding_dim = getattr(config, 'MEMORY_EMBEDDING_DIM', 384)
        
        # Get PostgreSQL connection settings from config
        host = getattr(config, 'POSTGRES_HOST', 'localhost')
        port = int(getattr(config, 'POSTGRES_PORT', 5432))
        database = getattr(config, 'POSTGRES_DATABASE', 'llm_bawt')
        
        self.database = database
        self.bot_id_sanitized = _sanitize_table_name(bot_id)
        # Partition-direct access (TASK-571): all bot-scoped SQL targets the
        # bot's partition, so every interpolated query below (and in
        # summarization, which rides these attrs)
        # keeps its exact shape — only the name changed.
        self._messages_table_name = partition_name(MESSAGES_PARENT, bot_id)
        self._forgotten_table_name = partition_name(FORGOTTEN_PARENT, bot_id)
        self.embedding_dim = embedding_dim
        
        # Get table definitions
        self.messages_table = get_message_table_pg(bot_id)
        self.forgotten_table = get_forgotten_table_pg(bot_id)
        
        # Use the process-wide shared engine (TASK-202). Every Store +
        # every bot's memory backend share one connection pool.
        from ..utils.db import get_shared_engine
        self.engine = get_shared_engine(config)
        if self.engine is None:
            raise RuntimeError(
                "PostgreSQLMemoryBackend requires Postgres credentials"
            )
        self._message_rows = MessageRowStore(
            self.engine,
            self.messages_table,
            self._messages_table_name,
        )

        self._schema_ready = False
        if provision_schema:
            self.ensure_schema()
        logger.debug(f"Connected to PostgreSQL at {host}:{port}/{database} (bot: {bot_id})")

    def ensure_schema(self) -> None:
        """Provision shared schema and this bot's partitions before a write.

        Read-only callers construct the backend with ``provision_schema=False``
        so an HTTP GET can never acquire DDL locks.  A cached read backend can
        later be promoted safely when a mutation arrives.
        """
        if self._schema_ready:
            return
        self._ensure_tables_exist()
        self._schema_ready = True
    
    def _ensure_tables_exist(self) -> None:
        """Ensure the partitioned parents + this bot's partitions exist.

        Shared parents/extensions/sessions are guarded per engine and embedding
        dimension. Bot partitions are guarded separately by sanitized storage
        identity so distinct bots still provision independently.

        The parents are created with the full current schema; runtime
        bootstrap does not migrate legacy shard tables.
        """
        self.provision_shared_schema(self.engine, self.embedding_dim)

        def bootstrap_partitions(conn) -> None:
            ensure_bot_partitions(conn, self.bot_id_sanitized)

        self._schema_guard.run(
            self.engine,
            ("memory-partitions", self.bot_id_sanitized),
            bootstrap_partitions,
        )

    @classmethod
    def provision_shared_schema(cls, engine: Any, embedding_dim: int) -> None:
        """Provision bot-independent memory schema (parents, sessions).

        Needs no bot identity: app startup calls it so read-only paths on a
        fresh install find ``sessions`` and the parents before any bot has
        written (TASK-2449). Bot partitions stay lazy.
        """
        def bootstrap_shared(conn) -> None:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
            messages_was_new = (
                conn.dialect.name == "postgresql" and
                conn.execute(text("SELECT to_regclass('public.messages') IS NULL")).scalar_one()
            )
            ensure_parent_tables(conn, embedding_dim)
            sessions_was_new = (
                conn.dialect.name == "postgresql" and
                conn.execute(text("SELECT to_regclass('public.sessions') IS NULL")).scalar_one()
            )

            # Shared sessions table (TASK-183). One row per session across
            # all bots; promotes session_id from a bare UUID to a first-class
            # entity with start/end timestamps and a status.
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id VARCHAR(36) PRIMARY KEY,
                    bot_id VARCHAR(64) NOT NULL,
                    user_id VARCHAR(64),
                    started_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    ended_at TIMESTAMP,
                    archived_at TIMESTAMP,
                    status VARCHAR(16) NOT NULL DEFAULT 'active',
                    session_metadata JSONB
                )
            """))
            # Columns added after the table first shipped (TASK-284 user_id,
            # TASK-250 archived_at, TASK-3002 is_private). Catalog-checked:
            # even a no-op ADD COLUMN IF NOT EXISTS takes ACCESS EXCLUSIVE on
            # live sessions and deadlocked running turns after a restart
            # (TASK-3320).
            ensure_columns(conn, "sessions", {
                "user_id": ("VARCHAR(64)", None),
                "archived_at": ("TIMESTAMP", None),
                "is_private": ("BOOLEAN NOT NULL DEFAULT FALSE", None),
            })
            # Idempotent legacy-data migration: retire the pre-TASK-250
            # 'completed' status and stamp archived_at on any archived row
            # still missing it (backfilled from ended_at). Zero rows touched
            # on an already-migrated deployment.
            conn.execute(text("""
                UPDATE sessions
                SET status = 'archived',
                    archived_at = COALESCE(archived_at, ended_at)
                WHERE status = 'completed'
            """))
            conn.execute(text("""
                UPDATE sessions
                SET archived_at = ended_at
                WHERE status = 'archived'
                  AND archived_at IS NULL
                  AND ended_at IS NOT NULL
            """))
            # A no-op CREATE INDEX IF NOT EXISTS still takes SHARE on
            # sessions, so only missing indexes are created (TASK-3320).
            ensure_relations(conn, {
                "idx_sessions_bot_started":
                    "CREATE INDEX IF NOT EXISTS idx_sessions_bot_started ON sessions(bot_id, started_at)",
                "idx_sessions_status":
                    "CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status)",
                # TASK-284: the active-session lookup is keyed (bot_id, user_id)
                # and filtered to the live thread.
                "idx_sessions_bot_user_active":
                    "CREATE INDEX IF NOT EXISTS idx_sessions_bot_user_active "
                    "ON sessions(bot_id, user_id, status, started_at)",
            })
            # Enforce the cold-start race invariant on NEW databases. Existing
            # tables without it require the explicit concurrent upgrade path;
            # never build a potentially blocking index during app startup.
            if conn.dialect.name == "postgresql":
                ensure_fresh_sessions_index(conn, table_was_new=sessions_was_new)
                # The parent exists before sessions, so its outgoing FK can
                # only be installed after sessions. Never retrofit an existing
                # messages parent at startup; that belongs to an explicit plan.
                if messages_was_new:
                    conn.execute(text("""
                        ALTER TABLE public.messages ADD CONSTRAINT fk_messages_session
                        FOREIGN KEY (session_id) REFERENCES public.sessions(id)
                        ON DELETE NO ACTION NOT DEFERRABLE
                    """))

            from ..bot_session_state import BotSessionState
            BotSessionState.ensure_schema(conn)
            from . import companion_digests, companion_moments
            companion_digests.ensure_schema(conn)
            companion_moments.ensure_schema(conn)

        cls._schema_guard.run(
            engine,
            ("memory-shared", embedding_dim),
            bootstrap_shared,
        )

    @classmethod
    def get_short_term_manager(cls, config: Any, bot_id: str = "") -> "PostgreSQLShortTermManager":
        """Factory method to get a short-term memory manager."""
        return PostgreSQLShortTermManager(config, bot_id)


def provision_shared_memory_schema(config: Any) -> None:
    """App-startup entry: shared memory schema with no bot identity (TASK-2449)."""
    from ..utils.db import get_shared_engine

    engine = get_shared_engine(config)
    if engine is None:
        raise RuntimeError("shared memory schema requires Postgres credentials")
    PostgreSQLMemoryBackend.provision_shared_schema(
        engine, int(getattr(config, "MEMORY_EMBEDDING_DIM", 384))
    )


# Compatibility export: existing callers import this class from postgresql.py.
from .postgresql_short_term import PostgreSQLShortTermManager  # noqa: E402
