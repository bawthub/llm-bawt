"""TASK-3977: new table changes go in ``migrations/``, not in code that runs with the app.

``schema_ddl_ratchet.json`` counts the schema-changing pieces left in each source
file. A count may only fall. If this test fails because you added one, write an
Alembic revision instead (``migrations/README.md``). If it fails because you
removed some, lower the number (or delete the line) so they can't come back.

``sessions/private_tools.py`` is counted for good: its tables are in a database
that exists only in memory, which no migration can reach (TASK-5131).
"""

from __future__ import annotations

import ast
import json
import re
from functools import cache
from pathlib import Path

import pytest

from tests.test_no_bot_slug_literals import SHARDS, partition

SRC = Path(__file__).resolve().parents[1] / "src"
RATCHET = Path(__file__).with_name("schema_ddl_ratchet.json")

_DDL = re.compile(
    r"\b(?:CREATE\s+(?:UNLOGGED\s+)?TABLE|ALTER\s+TABLE|DROP\s+TABLE|DROP\s+INDEX"
    r"|CREATE\s+(?:UNIQUE\s+)?INDEX|CREATE\s+(?:OR\s+REPLACE\s+)?(?:FUNCTION|TRIGGER|VIEW)|CREATE\s+(?:TYPE|SEQUENCE))\b")
# A column type on its own, as ``ensure_columns`` and the ADD COLUMN loops spell it.
_COLUMN_TYPE = re.compile(
    r"\s*(?:VARCHAR|TEXT|BOOLEAN|SMALLINT|INTEGER|BIGINT|NUMERIC|REAL|DOUBLE PRECISION|DATE|TIMESTAMPTZ|TIMESTAMP|JSONB?|UUID|BYTEA)"
    r"(?:\(\d+(?:,\s*\d+)?\))?(?:\s+(?:NOT\s+NULL|NULL|DEFAULT|WITH|REFERENCES|CHECK)\b.*)?\s*", re.S)


def count_ddl(source: str) -> int:
    total = 0
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            total += len(_DDL.findall(node.value)) or bool(_COLUMN_TYPE.fullmatch(node.value))
        elif isinstance(node, ast.Attribute) and node.attr == "create_all":
            total += 1
        elif isinstance(node, ast.ClassDef):  # a new SQLModel table reaches the database through create_all
            total += any(k.arg == "table" and getattr(k.value, "value", None) is True for k in node.keywords)
    return total


def test_every_kind_of_runtime_schema_change_is_counted():
    assert count_ddl('conn.execute(text(f"ALTER TABLE {t} ADD COLUMN x TEXT"))') == 1
    assert count_ddl('ensure_columns(conn, "t", {"a": ("VARCHAR(64)", None), "b": ("BOOLEAN NOT NULL DEFAULT FALSE", None)})') == 2
    assert count_ddl("SQLModel.metadata.create_all(conn)") == 1
    assert count_ddl("class Row(SQLModel, table=True):\n    id: int") == 1
    assert count_ddl('text("SELECT a FROM t"); note = "create table later"') == 0


@cache
def _src_shards() -> list[list[Path]]:
    return partition(SRC, SHARDS)


def test_the_ratchet_names_only_files_that_exist():
    gone = [name for name in json.loads(RATCHET.read_text()) if not (SRC / name).is_file()]
    assert not gone, f"delete these lines from {RATCHET.name}: {gone}"


@pytest.mark.parametrize("shard", range(SHARDS))
def test_no_new_schema_changes_outside_migrations(shard: int):
    counts = {path.relative_to(SRC).as_posix(): count_ddl(path.read_text()) for path in _src_shards()[shard]}
    found = {name: count for name, count in counts.items() if count}
    allowed = {name: n for name, n in json.loads(RATCHET.read_text()).items() if name in counts}
    grew = {name: (allowed.get(name, 0), n) for name, n in found.items() if n > allowed.get(name, 0)}
    assert not grew, f"schema changes belong in migrations/ (allowed, found): {grew}"
    shrank = {name: (n, found.get(name, 0)) for name, n in allowed.items() if found.get(name, 0) < n}
    assert not shrank, f"lower these numbers in {RATCHET.name} (allowed, found): {shrank}"
