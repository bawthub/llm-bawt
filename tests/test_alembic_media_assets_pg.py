"""TASK-3997: ``media_assets.last_used_at`` reaches old and new databases."""

# Imported pytest fixtures are intentionally shadowed by injected parameters.
# ruff: noqa: F811

from __future__ import annotations

import pytest
from sqlalchemy import inspect, text

from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db, stamp  # noqa: F401

pytest.importorskip("alembic")

from llm_bawt.media.assets import ALTER_TABLE_SQL, CREATE_TABLE_SQL, MediaAssetStore
from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]


def columns(engine):
    return {c["name"]: (str(c["type"]), c["nullable"]) for c in inspect(engine).get_columns("media_assets")}


def test_an_existing_table_gains_the_column_and_keeps_its_rows(make_db):
    engine = make_db()
    with engine.begin() as conn:
        conn.execute(text(CREATE_TABLE_SQL))
    created = columns(engine)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE media_assets DROP COLUMN last_used_at"))
        conn.execute(text(
            "INSERT INTO media_assets (id, sha256, mime_type, size_bytes, source) "
            "VALUES ('ma_sample', 'abc', 'image/png', 1, 'chat_upload')"))
    stamp(engine, "0018_schema_contracts")
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert columns(engine) == created
    with engine.connect() as conn:
        assert conn.execute(text("SELECT id, last_used_at FROM media_assets")).all() == [("ma_sample", None)]


def test_an_unmarked_install_takes_uploads_after_its_update(make_db):
    """Installs up to v0.1.222 have the table but no recorded revision."""
    engine = make_db()
    with engine.begin() as conn:
        for statement in (CREATE_TABLE_SQL, *ALTER_TABLE_SQL):
            conn.execute(text(statement))
        conn.execute(text("ALTER TABLE media_assets DROP COLUMN last_used_at"))
    assert alembic_state.upgrade_on_startup(engine) == HEAD

    store = MediaAssetStore.__new__(MediaAssetStore)  # its bootstrap must not be what adds the column
    store.engine = engine
    file = {"sha256": "abc", "mime_type": "image/png", "size_bytes": 1, "source": "chat_upload"}
    first = store.insert(**file)
    again = store.insert(**file)  # the same bytes: marks the first row as used
    assert again["id"] == first["id"] and again["last_used_at"] is not None


def test_a_database_without_the_table_is_left_alone(make_db):
    engine = make_db()
    stamp(engine, "0018_schema_contracts")
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert not inspect(engine).has_table("media_assets")
