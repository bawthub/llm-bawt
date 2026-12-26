"""Alembic revision state for runtime schema ownership (TASK-631, TASK-3977).

The app and its MCP server bring the database to this source's head before they
use it, whichever starts first. The recorded revision is in one of these states:

* **none**: a fresh database, or one an older release's runtime code built. Every
  revision runs from the start; each is a no-op where its tables already exist.
* **known**: upgraded to head.
* **newer** (numbered past this source's head): a newer release migrated it and was
  then rolled back, or this is an older ops image. This source runs on it as it
  is, so a migration must leave the previous release working.
* **invalid** (empty table, unrecognizable revision, several rows): fail closed.

The startup upgrade uses one connection for the advisory lock, the state read and
every migration statement, so all three target the same database.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from weakref import WeakKeyDictionary

from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import OperationalError

from .schema import LOCK_NOT_AVAILABLE, noop_ddl_skipped, wait_for_schema_lock

logger = logging.getLogger(__name__)

#: Not Alembic's default name: releases up to v0.1.222 refuse to start on an
#: ``alembic_version`` revision they don't know, which would break rolling an
#: install back to them. Without that table they run as they always did.
VERSION_TABLE = "schema_revision"
_OLD_VERSION_TABLE = "alembic_version"

#: How long a start waits for a table something else is using, such as a pg_dump,
#: which locks every table until it ends. Shorter than the containers' 5-minute
#: health start period, so a longer lock fails the start with its reason.
LOCKED_TABLE_WAIT_SECONDS = 4 * 60
#: Between tries, so the queries queued behind the waiting ALTER get through.
LOCKED_TABLE_RETRY_SECONDS = 5

_cache_lock = threading.Lock()
# Filled only after a committed startup upgrade; a pre-upgrade read is never cached.
_upgraded: WeakKeyDictionary[Engine, str] = WeakKeyDictionary()


class AlembicStateError(RuntimeError):
    """The database's Alembic state is not one this source can safely run on."""


def repo_root() -> Path:
    # src/llm_bawt/utils/alembic_state.py -> repo root (or /app in images)
    return Path(__file__).resolve().parents[3]


def alembic_config(connection: Connection | None = None):
    from alembic.config import Config as AlembicConfig

    cfg = AlembicConfig(str(repo_root() / "alembic.ini"))
    if connection is not None:
        cfg.attributes["connection"] = connection
    return cfg


@lru_cache(maxsize=1)
def _script():
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(alembic_config())


def _known(rev: str) -> bool:
    from alembic.util import CommandError

    try:
        return _script().get_revision(rev) is not None
    except CommandError:
        return False


def _newer(rev: str) -> bool:
    """Whether ``rev`` is an unknown revision numbered past this source's head."""
    number = re.match(r"(\d{4})_", rev)
    return bool(number) and not _known(rev) and all(number[1] > head[:4] for head in _script().get_heads())


def read_revision(conn: Connection) -> str | None:
    """Return the recorded revision, None when there is none; raise when invalid."""
    if not inspect(conn).has_table(VERSION_TABLE):
        return None
    rows = [r[0] for r in conn.execute(text(f"SELECT version_num FROM {VERSION_TABLE}"))]
    if len(rows) != 1:
        raise AlembicStateError(
            f"{VERSION_TABLE} has {len(rows)} rows; expected exactly one. Refusing to guess."
        )
    rev = rows[0]
    if not _known(rev) and not _newer(rev):
        raise AlembicStateError(f"database is at unknown revision {rev!r}; this source does not know it")
    return rev


def is_at_or_after(current: str | None, target: str) -> bool:
    """True when ``current`` is ``target`` or descends from it in the revision graph."""
    if current is None:
        return False
    if not _known(target):
        raise AlembicStateError(f"unknown target revision {target!r}")
    if _newer(current):
        return True
    return any(r.revision == target for r in _script().iterate_revisions(current, "base"))


def upgrade_on_startup(engine: Engine | None) -> str | None:
    """Bring the database to this source's head; return the resulting revision.

    None only without PostgreSQL. Raises on an invalid state or a failed migration
    so the process does not serve on a half-applied schema; the transaction (and
    the lock) roll back together. A migration that can't lock its table is tried
    again from the start, so a running backup delays the start instead of failing
    it (TASK-4364).
    """
    if engine is None or engine.dialect.name != "postgresql":
        return None
    deadline = time.monotonic() + LOCKED_TABLE_WAIT_SECONDS
    while True:
        try:
            result = _upgrade(engine)
            break
        except OperationalError as exc:
            if getattr(exc.orig, "pgcode", None) != LOCK_NOT_AVAILABLE or time.monotonic() >= deadline:
                raise
            logger.warning("schema: something else (a running backup?) is using a table this upgrade changes; "
                           "the start waits and tries again in %ss: %s", LOCKED_TABLE_RETRY_SECONDS, exc.statement)
            time.sleep(LOCKED_TABLE_RETRY_SECONDS)
    with _cache_lock:
        _upgraded[engine] = result
    logger.info("schema: database at revision %s", result)
    return result


def _upgrade(engine: Engine) -> str | None:
    """One try at :func:`upgrade_on_startup`, in one transaction."""
    from alembic import command

    with engine.connect() as conn, conn.begin():
        wait_for_schema_lock(conn)
        tables = inspect(conn)
        if tables.has_table(_OLD_VERSION_TABLE) and not tables.has_table(VERSION_TABLE):
            conn.execute(text(f"ALTER TABLE {_OLD_VERSION_TABLE} RENAME TO {VERSION_TABLE}"))
        current = read_revision(conn)
        heads = _script().get_heads()
        if len(heads) != 1:
            raise AlembicStateError(f"source has {len(heads)} Alembic heads; expected one")
        if current is not None and _newer(current):
            logger.warning("schema: database is at %s, newer than this release (%s); running on it as it is",
                           current, heads[0])
        elif current != heads[0]:
            logger.info("schema: upgrading %s -> %s", current or "an unmarked database", heads[0])
            with noop_ddl_skipped(conn):  # a running pg_dump must not block a start
                command.upgrade(alembic_config(conn), "head")
        return read_revision(conn)


def upgrade_configured_database() -> None:
    """What the app and the MCP server do first: both start together, and the
    lock makes the second one find the work done."""
    from .config import Config, has_database_credentials
    from .db import get_shared_engine

    config = Config()
    if has_database_credentials(config):
        upgrade_on_startup(get_shared_engine(config))


def manual_url() -> str:
    """The database a hand-run Alembic command targets: LLM_BAWT_ALEMBIC_URL, or
    the configured one. The app and the MCP server never honor that override."""
    explicit = os.environ.get("LLM_BAWT_ALEMBIC_URL")
    if explicit:
        return explicit
    from .config import Config
    from .db import build_postgres_url

    url = build_postgres_url(Config())
    if not url:
        raise RuntimeError(
            "No PostgreSQL settings found (POSTGRES_USER/POSTGRES_DATABASE); "
            "set them or LLM_BAWT_ALEMBIC_URL."
        )
    return url


def upgrade_by_hand() -> None:
    """``make migrate``: the startup upgrade, on the database ``alembic current`` reads."""
    from sqlalchemy import create_engine, pool

    engine = create_engine(manual_url(), poolclass=pool.NullPool)
    try:
        upgrade_on_startup(engine)
    finally:
        engine.dispose()


def _reset_cache_for_tests() -> None:
    with _cache_lock:
        _upgraded.clear()
