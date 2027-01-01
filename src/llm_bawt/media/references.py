"""Which stored files this database, or a Playground page, names anywhere (``service/jobs/media_gc.py`` says why)."""
from __future__ import annotations

import re
import time
from collections.abc import Callable

from sqlalchemy import text

from ..utils.error_text import safe_error_text

ASSET_ID_PATTERN = r"ma_[0-9A-Z]{26}"
_ASSET_ID_BYTES = re.compile(ASSET_ID_PATTERN.encode())

#: An upload this recent may be waiting for its message, so nothing names it yet.
DEFAULT_GRACE_DAYS = 7

#: Per-statement limit for one column's sweep.
STATEMENT_TIMEOUT_MS = 120_000

# Every text-bearing column of a public base table. Partitions are covered by
# their parent; media_assets itself is the thing being collected.
_FIND_TEXT_COLUMNS_SQL = text(
    """
    SELECT c.table_name, c.column_name
    FROM information_schema.columns c
    JOIN information_schema.tables t
      ON t.table_schema = c.table_schema AND t.table_name = c.table_name
    WHERE c.table_schema = 'public'
      AND t.table_type = 'BASE TABLE'
      AND c.table_name NOT LIKE 'messages\\_p\\_%' ESCAPE '\\'
      AND c.table_name <> 'media_assets'
      AND NOT (c.table_name = 'media_generations' AND c.column_name = 'asset_id')
      AND (
        c.data_type IN ('text', 'character varying', 'character', 'json', 'jsonb')
        OR (c.data_type = 'ARRAY'
            AND c.udt_name IN ('_text', '_varchar', '_bpchar', '_json', '_jsonb'))
      )
    ORDER BY c.table_name, c.column_name
    """
)


# A page sent as a file keeps its text in the blob store, where no column sweep
# sees the uploads it shows. Earlier versions can still be opened.
_PAGE_BLOBS_SQL = " UNION ".join(
    f"SELECT blob_key FROM {table} WHERE blob_key IS NOT NULL AND kind IN ('html', 'markdown', 'text')"
    for table in ("playground_artifacts", "playground_versions")
)


class ReferenceScanIncomplete(RuntimeError):
    """A reference source could not be read in full; nothing may be deleted."""


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _discover_text_columns(conn) -> list[tuple[str, str]]:
    rows = conn.execute(_FIND_TEXT_COLUMNS_SQL).fetchall()
    return [(row.table_name, row.column_name) for row in rows]


def _column_ids_sql(table: str, column: str) -> str:
    """Every asset id in one column, all matches per value (``'g'``)."""
    t, c = _quote_ident(table), _quote_ident(column)
    return (
        f"SELECT DISTINCT m[1] AS asset_id "
        f"FROM {t} x, LATERAL regexp_matches(x.{c}::text, '({ASSET_ID_PATTERN})', 'g') AS m "
        f"WHERE strpos(x.{c}::text, 'ma_') > 0"
    )


def collect_local_references(
    conn,
    *,
    read_blob: Callable[[str], bytes],
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
    skip: frozenset[str] = frozenset(),
) -> tuple[set[str], int]:
    """Sweep every text-bearing column of this database, but the tables in ``skip``, and every
    stored Playground page (``read_blob`` is the media blob backend's ``get``) for asset ids.

    Runs inside one read-only transaction with a per-statement timeout. Any
    failure raises :class:`ReferenceScanIncomplete`.
    """
    try:
        conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        conn.exec_driver_sql(f"SET LOCAL statement_timeout = {int(STATEMENT_TIMEOUT_MS)}")
        columns = [found for found in _discover_text_columns(conn) if found[0] not in skip]
    except Exception as e:
        raise ReferenceScanIncomplete(f"column discovery failed: {safe_error_text(e)}") from e
    if not columns:
        raise ReferenceScanIncomplete("no text columns discovered")

    ids: set[str] = set()
    for table, column in columns:
        if clock() > deadline:
            raise ReferenceScanIncomplete(f"sweep budget exceeded before {table}.{column}")
        try:
            rows = conn.exec_driver_sql(_column_ids_sql(table, column)).fetchall()
        except Exception as e:
            raise ReferenceScanIncomplete(f"{table}.{column}: {safe_error_text(e)}") from e
        ids.update(row[0] for row in rows if row[0])
    if ("playground_artifacts", "blob_key") in columns:
        ids |= _page_references(conn, read_blob, deadline, clock)
    return ids, len(columns)


def _page_references(conn, read_blob: Callable[[str], bytes], deadline: float, clock: Callable[[], float]) -> set[str]:
    from .object_store import BlobNotFound

    try:
        keys = conn.exec_driver_sql(_PAGE_BLOBS_SQL).scalars().all()
    except Exception as e:
        raise ReferenceScanIncomplete(f"playground pages: {safe_error_text(e)}") from e
    ids: set[str] = set()
    for key in keys:
        if clock() > deadline:
            raise ReferenceScanIncomplete(f"sweep budget exceeded before {key}")
        try:
            page = read_blob(key)
        except BlobNotFound:
            continue  # the page itself is gone, so it shows nothing
        except Exception as e:
            raise ReferenceScanIncomplete(f"{key}: {safe_error_text(e)}") from e
        ids.update(found.decode() for found in _ASSET_ID_BYTES.findall(page))
    return ids
