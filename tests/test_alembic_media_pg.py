"""TASK-3977: revision 0025 owns the media and GPU handoff tables, on new and existing installs."""

from __future__ import annotations

import pytest

from llm_bawt.media.assets import MediaAssetStore
from llm_bawt.media.gpu_handoff_store import _metadata as gpu_tables
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

FILE = {"sha256": "abc", "mime_type": "image/png", "size_bytes": 1, "source": "chat_upload"}


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0025_media").module


@pytest.fixture
def expected(make_db, revision):  # noqa: F811
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD
    return owned(fresh, revision.TABLES)


@pytest.fixture
def existing(make_db, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    return engine


def _assets(engine) -> MediaAssetStore:
    store = MediaAssetStore.__new__(MediaAssetStore)
    store.engine = engine
    return store


def test_the_previous_release_ends_with_the_same_tables(existing, revision, expected):
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)


def test_the_gpu_ledger_the_code_queries_is_the_one_created(make_db, revision, expected):  # noqa: F811
    engine = make_db()
    gpu_tables.create_all(engine)
    assert set(gpu_tables.tables) == {name for name in revision.TABLES if name.startswith("gpu_")}
    ledger = {name: {row for row in rows if row[0] in gpu_tables.tables} for name, rows in expected.items()}
    assert_same(owned(engine, gpu_tables.tables), ledger)


def test_everything_added_since_the_first_release_reaches_old_tables_and_rows_stay(existing, revision, expected):
    with existing.begin() as conn:
        run = conn.exec_driver_sql
        run("DROP TABLE IF EXISTS response_audio")
        for index in revision.INDEXES:
            run(f"DROP INDEX IF EXISTS {index}")
        for table, columns in revision.ADDED_COLUMNS.items():
            run(f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN {name}" for name in columns))
        run("ALTER TABLE media_assets DROP COLUMN IF EXISTS last_used_at")
        run("ALTER TABLE media_assets ADD CONSTRAINT media_assets_sha256_key UNIQUE (sha256)")
        run("ALTER TABLE media_assets DROP CONSTRAINT media_assets_source_check, ADD CONSTRAINT"
            " media_assets_source_check CHECK (source IN ('chat_upload', 'tool_generated', 'agent_attachment'))")
        run("ALTER TABLE gpu_handoff_state ALTER COLUMN offer_target TYPE VARCHAR(16)")
        run("INSERT INTO media_assets (id, sha256, mime_type, size_bytes, source)"
            " VALUES ('ma_old', 'abc', 'image/png', 1, 'chat_upload')")
        run("INSERT INTO media_generations (id, prompt) VALUES ('old', 'a cat')")
        run("DELETE FROM gpu_handoff_state")
        run("INSERT INTO gpu_handoff_state (id, owner, phase, generation, next_action, offer_target)"
            " VALUES (1, 'voice', 'idle', 7, 0, 'video')")

    assert alembic_state.upgrade_on_startup(existing) == HEAD

    assert_same(owned(existing, revision.TABLES), expected)
    with existing.connect() as conn:
        run = conn.exec_driver_sql
        assert run("SELECT id, kind, caption_attempts, last_used_at FROM media_assets").all() == [
            ("ma_old", "image", 0, None)]
        assert run("SELECT id, prompt, original_prompt FROM media_generations").all() == [("old", "a cat", None)]
        assert run("SELECT owner, generation, offer_target, reconcile_key FROM gpu_handoff_state").all() == [
            ("voice", 7, "video", None)]


def test_an_updated_install_takes_uploads(existing):
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    store = _assets(existing)
    first = store.insert(**FILE)
    again = store.insert(**FILE)  # the same bytes: marks the first row as used
    assert again["id"] == first["id"] and again["last_used_at"] is not None


def test_a_library_item_is_its_own_row_and_the_cleanup_skips_it(existing):
    from llm_bawt.service.jobs.media_gc import _find_orphan_assets

    assert alembic_state.upgrade_on_startup(existing) == HEAD
    store = _assets(existing)
    chat = store.insert(**FILE, owner_user_id="someone-else")
    kept = [store.insert(**FILE, owner_user_id="operator", storage_key=f"library/{n}") for n in "ab"]
    assert len({chat["id"], *(row["id"] for row in kept)}) == 3
    assert {row["owner_user_id"] for row in kept} == {"operator"}
    # The same bytes in a chat still find the chat's row, never a library item.
    assert store.reuse(FILE["sha256"], None)["id"] == chat["id"]
    with existing.begin() as conn:
        conn.exec_driver_sql("UPDATE media_assets SET created_at = now() - interval '1 year', last_used_at = NULL")
        assert [row["id"] for row in _find_orphan_assets(conn, frozenset(), 7)] == [chat["id"]]
