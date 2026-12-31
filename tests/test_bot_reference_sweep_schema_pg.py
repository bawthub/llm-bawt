"""Every bot-looking column in the real store schema is swept or explicitly excluded (TASK-3401).

Runs on the disposable full-store database, never operational PostgreSQL. A new
table or column named like a bot reference fails here until
``bot_reference_sweep`` either sweeps it or lists it in ``NOT_BOT_REFERENCES``.
"""
from __future__ import annotations

import pytest

from tests.full_store_fixture import full_store_db  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration


def test_full_store_bot_columns_are_all_classified(full_store_db):
    from llm_bawt.bot_reference_sweep import reference_targets, schema_columns, unclassified_lookalikes
    from llm_bawt.schema_bootstrap import bootstrap_full_store

    config, engine = full_store_db
    bootstrap_full_store(config, engine)
    with engine.connect() as conn:
        columns = schema_columns(conn)
        assert unclassified_lookalikes(columns) == []
        swept = {f"{t}.{c}" for t, c, _ in reference_targets(conn)}
    # A purge preview names every store that can mention the bot (TASK-3999).
    from llm_bawt.bot_purge_inventory import DELETED, PROFILE_DELETED, RETAINED
    listed = {f"{s.table}.{c}" for s in (*DELETED, *RETAINED) for c in s.columns}
    assert sorted(c for c in swept - listed if c.split(".")[0] not in PROFILE_DELETED) == []
    # The tables the old delete left behind are all reached.
    assert {"inter_bot_deliveries.sender_bot_id", "inter_bot_deliveries.target_bot_id",
            "bot_profile_changes.bot_slug", "memory_ownership_activations.bot_id",
            "system_events.bot_id", "gate_members.bot_id", "gate_escalations.bot_id",
            "job_runs.bot_id"} <= swept


def test_a_throwaway_bots_sweep_keeps_the_history_of_another_bots_playground_item(full_store_db):
    from sqlalchemy import text

    from llm_bawt.bot_reference_sweep import count_references, sweep_bot_references
    from llm_bawt.schema_bootstrap import bootstrap_full_store

    config, engine = full_store_db
    bootstrap_full_store(config, engine)
    with engine.begin() as conn:
        for item, sender in (("kept", "other"), ("own", "throwaway")):
            conn.execute(text(
                "INSERT INTO playground_artifacts (id, user_id, sender_bot_id, revised_by_bot_id, title, kind, mime,"
                " size_bytes, created_at) VALUES (:i, 'u', :s, 'throwaway', 't', 'text', 'text/plain', 1, now())"),
                {"i": item, "s": sender})
            conn.execute(text(
                "INSERT INTO playground_versions (artifact_id, revision, author_bot_id, title, kind, mime,"
                " size_bytes, created_at) VALUES (:i, 1, 'throwaway', 't', 'text', 'text/plain', 1, now())"),
                {"i": item})
        sweep_bot_references(conn, "throwaway")
        assert count_references(conn, "throwaway") == {}
        assert conn.execute(text("SELECT id, revised_by_bot_id FROM playground_artifacts")).all() == [("kept", None)]
        assert conn.execute(text("SELECT artifact_id FROM playground_versions")).scalars().all() == ["kept"]


def test_a_throwaway_bots_items_take_their_saves_versions_and_files_with_them(full_store_db):
    from sqlalchemy import text

    from llm_bawt.bot_reference_sweep import sweep_bot_references
    from llm_bawt.schema_bootstrap import bootstrap_full_store

    config, engine = full_store_db
    bootstrap_full_store(config, engine)
    with engine.begin() as conn:
        for item, sender in (("kept", "other"), ("own", "throwaway")):
            conn.execute(text(
                "INSERT INTO playground_artifacts (id, user_id, sender_bot_id, title, kind, mime, size_bytes,"
                " blob_key, created_at) VALUES (:i, 'u', :s, 't', 'html', 'text/html', 1, :b, now())"),
                {"i": item, "s": sender, "b": f"playground/{item}-2"})
            conn.execute(text(
                "INSERT INTO playground_versions (artifact_id, revision, author_bot_id, title, kind, mime,"
                " size_bytes, blob_key, created_at) VALUES (:i, 1, 'other', 't', 'html', 'text/html', 1, :b, now())"),
                {"i": item, "b": f"playground/{item}-1"})
            conn.execute(text(
                "INSERT INTO playground_saves (artifact_id, version, data, writers, updated_at)"
                " VALUES (:i, 1, '{}', '[]', now())"), {"i": item})
        sweep_bot_references(conn, "throwaway")
        for table in ("playground_saves", "playground_versions"):
            assert conn.execute(text(f"SELECT artifact_id FROM {table}")).scalars().all() == ["kept"]
        # The Playground sweep deletes the files recorded here.
        assert conn.execute(text("SELECT blob_key FROM playground_retired_blobs ORDER BY 1")).scalars().all() == [
            "playground/own-1", "playground/own-2"]
