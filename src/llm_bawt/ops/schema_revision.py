"""Who owns the ops tables' DDL, and which version of them this source expects."""

from sqlalchemy import text

from ..utils.alembic_state import repo_root
from .runtime_source import OPS_SCHEMA_VERSION_PATH

#: Alembic revision that owns the ops store family's DDL on stamped databases (TASK-631).
OPS_SCHEMA_REVISION = "0002_ops_store"


def source_ops_schema_version() -> int:
    return int((repo_root() / OPS_SCHEMA_VERSION_PATH).read_text())


def database_ops_schema_version(conn) -> int | None:
    """The version the last migration recorded; None before ``0018_schema_contracts``."""
    if conn.execute(text("SELECT to_regclass('schema_contracts')")).scalar() is None:
        return None
    return conn.execute(text("SELECT version FROM schema_contracts WHERE name = 'ops'")).scalar()
