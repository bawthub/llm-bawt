"""Who owns the ops tables' DDL, and which version of them this source expects."""

from sqlalchemy import text

from ..utils.alembic_state import is_at_or_after, read_revision, repo_root
from .runtime_source import OPS_SCHEMA_VERSION_PATH

#: Alembic revision that owns the ops store family's DDL on stamped databases (TASK-631).
OPS_SCHEMA_REVISION = "0002_ops_store"
#: From this revision on, every migrated database records its ops schema version.
CONTRACT_REVISION = "0018_schema_contracts"

# Fixed, credential-free readiness reason; the fix is docs/OPERATIONS_RUNNER.md step 3.
SCHEMA_STALE_REASON = "the ops tables are newer than this reconciler image; rebuild and repin it"
SCHEMA_PROBE_TIMEOUT_MS = 2000


class OpsSchemaStale(RuntimeError):
    """This source must not touch the database's ops or gate tables."""

    code = "reconciler_stale"

    def __init__(self):
        super().__init__(SCHEMA_STALE_REASON)


def source_ops_schema_version() -> int:
    return int((repo_root() / OPS_SCHEMA_VERSION_PATH).read_text())


def database_ops_schema_version(conn) -> int | None:
    """The version the last migration recorded; None before ``0018_schema_contracts``."""
    if conn.execute(text("SELECT to_regclass('schema_contracts')")).scalar() is None:
        return None
    return conn.execute(text("SELECT version FROM schema_contracts WHERE name = 'ops'")).scalar()


def require_ops_schema(engine) -> None:
    """Raise unless this source may read and write the ops tables on ``engine``.

    The ops service calls this before it builds its stores, before every reconcile
    cycle and before every control request, since the app can migrate the database
    while it runs (TASK-3073, TASK-3977). A failed read raises too: an unknown
    version is not permission to write.
    """
    if engine is None or engine.dialect.name != "postgresql":
        return
    with engine.connect() as conn, conn.begin():
        # Bounded so a lock on the version tables (schema maintenance) can't
        # hold the job pump for the engine's long statement timeout.
        conn.execute(text(f"SET LOCAL lock_timeout = '{SCHEMA_PROBE_TIMEOUT_MS}ms'"))
        conn.execute(text(f"SET LOCAL statement_timeout = '{SCHEMA_PROBE_TIMEOUT_MS}ms'"))
        observed = database_ops_schema_version(conn)
        if observed is None:
            # Normal before CONTRACT_REVISION; after it, the record was lost.
            stale = is_at_or_after(read_revision(conn), CONTRACT_REVISION)
        else:
            stale = observed > source_ops_schema_version()
    if stale:
        raise OpsSchemaStale
