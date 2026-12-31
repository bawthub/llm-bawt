"""Concurrency-safe runtime schema bootstrap helpers.

Runtime DDL is still a compatibility bridge for deployments that predate a
given table or column.  This module keeps that bridge off steady-state request
paths by making each logical schema unit single-flight per SQLAlchemy engine.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from weakref import WeakKeyDictionary, WeakSet

from sqlalchemy import event, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import OperationalError

logger = logging.getLogger(__name__)

_ADVISORY_LOCK_NAME = "llm-bawt-runtime-schema"

# One process-local order for every runtime schema unit.  The PostgreSQL
# advisory lock below extends the same ordering across app processes.
_bootstrap_lock = threading.RLock()
_guards: WeakSet[SchemaBootstrapGuard] = WeakSet()


# A no-op ``ADD COLUMN IF NOT EXISTS`` still takes ACCESS EXCLUSIVE, and a
# no-op ``CREATE INDEX IF NOT EXISTS`` SHARE (on a partitioned parent, on every
# partition), before the existence check. Lazy bootstraps run on first use after
# a restart, with turns already running, so these deadlocked live traffic
# (TASK-3320). A no-op ``DROP CONSTRAINT IF EXISTS`` takes ACCESS EXCLUSIVE too,
# so even a running pg_dump blocked it and failed the bootstrap (TASK-3738);
# so does a no-op ``DROP COLUMN IF EXISTS``.
# Inside a guarded bootstrap or the startup migration, a single-clause statement
# of any of these kinds that would change nothing runs as ``SELECT 1`` instead.
_ADD_COLUMN = re.compile(
    r"^\s*ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?([\w.\"]+)\s+ADD\s+(?:COLUMN\s+)?IF\s+NOT\s+EXISTS\s+(\"?\w+\"?)[^,;]*;?\s*$",
    re.I | re.S,
)
_CREATE_INDEX = re.compile(
    r"^\s*CREATE\s+(?:UNIQUE\s+)?INDEX\s+IF\s+NOT\s+EXISTS\s+(\"?\w+\"?)\s+ON\s[^;]*;?\s*$", re.I | re.S,
)
_DROP_CONSTRAINT = re.compile(
    r"^\s*ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?([\w.\"]+)\s+DROP\s+CONSTRAINT\s+IF\s+EXISTS\s+(\"?\w+\"?)"
    r"(?:\s+(?:CASCADE|RESTRICT))?\s*;?\s*$",
    re.I,
)
_DROP_COLUMN = re.compile(
    r"^\s*ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?([\w.\"]+)\s+DROP\s+(?:COLUMN\s+)?IF\s+EXISTS\s+(\"?\w+\"?)"
    r"(?:\s+(?:CASCADE|RESTRICT))?\s*;?\s*$",
    re.I,
)


def _skip_noop_ddl(conn, cursor, statement, parameters, context, executemany):
    empty = {} if isinstance(parameters, dict) else ()
    column = _ADD_COLUMN.match(statement)
    if column:
        cursor.execute(
            "SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass(%(t)s)"
            " AND attname = %(c)s AND attnum > 0 AND NOT attisdropped",
            {"t": column.group(1), "c": column.group(2).strip('"')},
        )
        if cursor.fetchone():
            return "SELECT 1", empty
    index = _CREATE_INDEX.match(statement)
    if index:
        cursor.execute("SELECT to_regclass(%(n)s)", {"n": index.group(1)})
        row = cursor.fetchone()
        if row and row[0] is not None:
            return "SELECT 1", empty
    dropped = _DROP_CONSTRAINT.match(statement)
    if dropped:
        # A missing table still runs the statement, so it still raises.
        cursor.execute(
            "SELECT 1 WHERE to_regclass(%(t)s) IS NOT NULL AND NOT EXISTS ("
            "SELECT 1 FROM pg_constraint WHERE conrelid = to_regclass(%(t)s) AND conname = %(c)s)",
            {"t": dropped.group(1), "c": dropped.group(2).strip('"')},
        )
        if cursor.fetchone():
            return "SELECT 1", empty
    dropped = _DROP_COLUMN.match(statement)
    if dropped:
        cursor.execute(
            "SELECT 1 WHERE to_regclass(%(t)s) IS NOT NULL AND NOT EXISTS ("
            "SELECT 1 FROM pg_attribute WHERE attrelid = to_regclass(%(t)s)"
            " AND attname = %(c)s AND attnum > 0 AND NOT attisdropped)",
            {"t": dropped.group(1), "c": dropped.group(2).strip('"')},
        )
        if cursor.fetchone():
            return "SELECT 1", empty
    return statement, parameters


@contextmanager
def noop_ddl_skipped(conn: Connection) -> Iterator[None]:
    """Run ``conn``'s DDL without locking a table for a change it already has."""
    if conn.dialect.name != "postgresql":
        yield
        return
    event.listen(conn, "before_cursor_execute", _skip_noop_ddl, retval=True)
    try:
        yield
    finally:
        event.remove(conn, "before_cursor_execute", _skip_noop_ddl)


def wait_for_schema_lock(conn: Connection) -> None:
    """Take the lock that lets one process at a time set up the database.

    The app, the MCP server, the ops service and the installer can all reach a new
    database together. On a slow disk the first one's migrations outlast the
    session's lock and statement timeouts, which failed the others' start and with
    it the install (TASK-4058), so this one wait has no limit. It still ends: the
    holder's own statement and idle-transaction timeouts bound it, and a dead
    holder releases the lock. The timeouts are back before anything else runs.
    """
    lock = {"n": _ADVISORY_LOCK_NAME}
    if conn.execute(text("SELECT pg_try_advisory_xact_lock(hashtext(:n))"), lock).scalar_one():
        return
    logger.info("schema: another process is setting up the database; waiting for it")
    names = ("lock_timeout", "statement_timeout")
    previous = {name: conn.execute(text("SELECT current_setting(:s)"), {"s": name}).scalar_one() for name in names}
    set_local = text("SELECT set_config(:s, :v, true)")
    for name in names:
        conn.execute(set_local, {"s": name, "v": "0"})
    conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:n))"), lock)
    for name in names:
        conn.execute(set_local, {"s": name, "v": previous[name]})


class SchemaBootstrapGuard:
    """Run a transactional schema callback once per engine and logical scope."""

    def __init__(self) -> None:
        self._completed: WeakKeyDictionary[Engine, set[Hashable]] = WeakKeyDictionary()
        _guards.add(self)

    def run(
        self,
        engine: Engine,
        logical_scope: Hashable,
        bootstrap: Callable[[Connection], None],
    ) -> bool:
        """Run ``bootstrap`` once, returning whether this call performed it.

        Completion is recorded only after ``engine.begin()`` exits cleanly and
        commits.  Exceptions therefore leave the scope retryable.
        """

        # Already done needs no lock: another store's slow bootstrap holds it.
        if logical_scope in self._completed.get(engine, ()):
            return False
        with _bootstrap_lock:
            completed = self._completed.setdefault(engine, set())
            if logical_scope in completed:
                return False

            try:
                with engine.begin() as conn:
                    if conn.dialect.name == "postgresql":
                        wait_for_schema_lock(conn)
                    with noop_ddl_skipped(conn):
                        bootstrap(conn)
            except Exception:
                logger.exception(
                    "Runtime schema bootstrap failed for scope %r", logical_scope
                )
                raise

            # The transaction has committed successfully at this point.
            completed.add(logical_scope)
            logger.info("Runtime schema ready: %s", logical_scope)
            return True

    def reset_for_tests(self, engine: Engine | None = None) -> None:
        """Forget completion state. Intended only for isolated tests."""

        with _bootstrap_lock:
            if engine is None:
                self._completed.clear()
            else:
                self._completed.pop(engine, None)


def ensure_relations(conn: Connection, relations: Mapping[str, str]) -> list[str]:
    """Run each relation's CREATE only when the catalog lacks it; return the names created.

    ``relations`` maps a table or index name to its ``CREATE ... IF NOT EXISTS``
    statement, in creation order. One catalog read decides, because a no-op
    ``CREATE INDEX IF NOT EXISTS`` still takes SHARE on its table before the
    existence check and queues every writer behind any open transaction.
    """
    names = list(relations)
    present = {row[0] for row in conn.execute(text(
        "SELECT name FROM unnest(CAST(:names AS text[])) AS name WHERE to_regclass(name) IS NOT NULL"
    ), {"names": names})}
    created = [name for name in names if name not in present]
    for name in created:
        conn.execute(text(relations[name]))
    return created


def ensure_columns(conn: Connection, table: str, columns: Mapping[str, tuple[str, str | None]]) -> list[str]:
    """Add missing columns / set drifted defaults on ``table``; return the DDL run.

    ``columns`` maps name -> (SQL type, default expression or None), the default
    spelled exactly as ``pg_get_expr`` reports it (``now()``). One catalog read
    decides everything, so an already-migrated table gets no ALTER: even a
    no-op ``ADD COLUMN IF NOT EXISTS`` requests ACCESS EXCLUSIVE and queues
    every reader behind any open transaction on the table. A column added here
    starts NULL on existing rows; the default applies to new rows only.
    """
    present = dict(conn.execute(text("""
        SELECT a.attname, pg_get_expr(d.adbin, d.adrelid)
        FROM pg_attribute a LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
        WHERE a.attrelid = to_regclass(:table) AND a.attnum > 0 AND NOT a.attisdropped
    """), {"table": table}).all())
    ddl: list[str] = []
    for name, (sql_type, default) in columns.items():
        if name not in present:
            ddl.append(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {name} {sql_type}")
        if default is not None and present.get(name) != default:
            ddl.append(f"ALTER TABLE {table} ALTER COLUMN {name} SET DEFAULT {default}")
    for statement in ddl:
        conn.execute(text(statement))
    return ddl


def trigger_exists(conn: Connection, table: str, name: str) -> bool:
    """Whether ``table`` already has trigger ``name``.

    ``CREATE OR REPLACE TRIGGER`` takes SHARE ROW EXCLUSIVE on the table even
    when nothing changes, queueing every writer; check first (TASK-3320).
    """
    return conn.execute(text("""
        SELECT 1 FROM pg_trigger
        WHERE tgrelid = to_regclass(:table) AND tgname = :name AND NOT tgisinternal
    """), {"table": table, "name": name}).first() is not None


def ensure_check_constraint(conn: Connection, table: str, name: str, check_sql: str) -> bool:
    """(Re)create CHECK constraint ``name`` only when its definition changed.

    The DROP/ADD take ACCESS EXCLUSIVE, so they run only when the catalog's
    definition differs (TASK-3320). ``check_sql`` must be a ``column IN
    ('a','b',...)`` list; definitions compare by column and literal set, since
    PostgreSQL rewrites the text (``= ANY (ARRAY[...])`` with casts). Returns
    whether it ran DDL.
    """
    current = conn.execute(text("""
        SELECT pg_get_constraintdef(oid) FROM pg_constraint
        WHERE conrelid = to_regclass(:table) AND conname = :name AND contype = 'c'
    """), {"table": table, "name": name}).scalar()
    wanted = _check_signature(check_sql)
    if current is not None and wanted is not None and _check_signature(current) == wanted:
        return False
    conn.execute(text(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {name}"))
    conn.execute(text(f"ALTER TABLE {table} ADD CONSTRAINT {name} CHECK ({check_sql})"))
    return True


def _check_signature(sql: str) -> tuple[str | None, frozenset[str]] | None:
    """``(column, literals)`` of a positive IN-list CHECK, in source or catalog form.

    Any other form (NOT IN, <> ALL, OR, ...) returns None, which never matches,
    so the constraint is replaced rather than wrongly kept.
    """
    literals = frozenset(re.findall(r"'([^']*)'", sql))
    stripped = re.sub(r"'[^']*'(::[\w ]+)?", "", sql)
    if re.search(r"\b(NOT|ALL|OR|AND)\b|<>|!=|<|>", stripped, re.I):
        return None
    column = re.search(r"([a-z_][a-z0-9_]*)", re.sub(r"\b(CHECK|ANY|ARRAY|IN|text|character varying)\b", "", stripped, flags=re.I))
    return (column.group(1) if column else None, literals)


def column_flags(conn: Connection, table: str) -> dict[str, tuple[bool, str | None]]:
    """``{column: (not_null, default_expr)}`` for ``table`` in one catalog read."""
    return {
        row[0]: (bool(row[1]), row[2])
        for row in conn.execute(text("""
            SELECT a.attname, a.attnotnull, pg_get_expr(d.adbin, d.adrelid)
            FROM pg_attribute a LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
            WHERE a.attrelid = to_regclass(:table) AND a.attnum > 0 AND NOT a.attisdropped
        """), {"table": table})
    }


LOCK_NOT_AVAILABLE = "55P03"


def drop_columns(
    conn: Connection, table: str, names: Iterable[str], *, lock_timeout: str = "2s",
) -> list[str]:
    """Drop the retired columns ``table`` still has; return the DDL run.

    The contract half of an expand/contract migration. Like ``ensure_columns``,
    one catalog read decides, so a table already contracted gets no ALTER (a
    no-op ``DROP COLUMN IF EXISTS`` still requests ACCESS EXCLUSIVE). Every
    present column goes in one statement: one lock, one catalog change.

    The bootstrap can first run on a hot path, where an ALTER queued behind an
    open transaction would stall every reader of ``table`` queued behind it.
    So the ALTER waits at most ``lock_timeout`` inside a savepoint; on
    lock_not_available it is skipped (``[]``, a warning). Nothing reads the
    retired columns, so one left behind is harmless. A migration runs once: one
    that must not leave any has to check and fail, as ``0004_gates`` does.
    """
    wanted = list(names)
    present = {row[0] for row in conn.execute(text("""
        SELECT attname FROM pg_attribute
        WHERE attrelid = to_regclass(:table) AND attnum > 0 AND NOT attisdropped
          AND attname = ANY(CAST(:names AS text[]))
    """), {"table": table, "names": wanted})}
    drops = [name for name in wanted if name in present]
    if not drops:
        return []
    statement = f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN IF EXISTS {name}" for name in drops)
    return [statement] if _run_unless_locked(conn, statement, lock_timeout) else []


def drop_indexes(conn: Connection, names: Iterable[str], *, lock_timeout: str = "2s") -> list[str]:
    """Drop the retired indexes that still exist; return the DDL run.

    Waits for the table's lock like :func:`drop_columns`: a busy table keeps
    its unused index.
    """
    ddl: list[str] = []
    for name in names:
        if conn.execute(text("SELECT to_regclass(:name) IS NOT NULL"), {"name": name}).scalar_one():
            statement = f"DROP INDEX IF EXISTS {name}"
            if _run_unless_locked(conn, statement, lock_timeout):
                ddl.append(statement)
    return ddl


def _run_unless_locked(conn: Connection, statement: str, lock_timeout: str) -> bool:
    """Run ``statement`` in a savepoint; False when its lock is not free in time."""
    previous = conn.execute(text("SELECT current_setting('lock_timeout')")).scalar_one()
    savepoint = conn.begin_nested()
    try:
        conn.execute(text("SELECT set_config('lock_timeout', :v, true)"), {"v": lock_timeout})
        conn.execute(text(statement))
    except OperationalError as exc:
        savepoint.rollback()  # also restores lock_timeout
        if getattr(exc.orig, "pgcode", None) != LOCK_NOT_AVAILABLE:
            raise
        logger.warning("Skipped %r: lock not available within %s", statement, lock_timeout)
        return False
    savepoint.commit()
    conn.execute(text("SELECT set_config('lock_timeout', :v, true)"), {"v": previous})
    return True
