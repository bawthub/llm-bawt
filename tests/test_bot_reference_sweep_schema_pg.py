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
