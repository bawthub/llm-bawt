"""TASK-3977: the number that says when a pinned ops image is too old for the database."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

from sqlalchemy import text

from tests.private_postgres import private_module_db, private_pg  # noqa: F401  (fixtures)
from tests.test_alembic_ops_store_pg import HEAD, OWNED_TABLES, make_db, stamp  # noqa: F401

from llm_bawt.ops import health_runtime
from llm_bawt.ops.control_http import OpsControlServer
from llm_bawt.ops.schema_revision import (
    OpsSchemaStale, database_ops_schema_version, require_ops_schema, source_ops_schema_version,
)
from llm_bawt.utils import alembic_state

import pytest

pytestmark = [pytest.mark.integration]

TABLES = (*OWNED_TABLES, "system_gates", "gate_members", "gate_escalations", "ops_resume_notices")

#: Version -> fingerprint of the ops and gate tables. If this fails, you changed
#: one of them: follow "Changing an ops or gate table" in ``migrations/README.md``.
FINGERPRINTS = {
    1: "35d5b233f4b9372ca31945fcad96fe8e1cef7f1f08ad0653c5be597c82ec9279",
}


def fingerprint(engine) -> str:
    with engine.connect() as conn:
        columns = conn.execute(text(
            "SELECT table_name, column_name, data_type, character_maximum_length, is_nullable, column_default "
            "FROM information_schema.columns WHERE table_schema = 'public' AND table_name = ANY(:t) "
            "ORDER BY table_name, column_name"), {"t": list(TABLES)}).all()
        # Not-null constraints are left out: they are in the columns, and only PostgreSQL 18 lists them here.
        constraints = conn.execute(text(
            "SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE contype <> 'n' AND conrelid::regclass::text = ANY(:t) ORDER BY 1, 2"), {"t": list(TABLES)}).all()
    assert {row[0] for row in columns} == set(TABLES)
    return hashlib.sha256(repr([tuple(r) for r in (*columns, *constraints)]).encode()).hexdigest()


def test_changing_an_ops_table_raises_the_version(make_db):  # noqa: F811
    engine = make_db()
    stamp(engine, "0001_baseline")
    alembic_state.upgrade_on_startup(engine)
    assert max(FINGERPRINTS) == source_ops_schema_version()
    assert fingerprint(engine) == FINGERPRINTS[source_ops_schema_version()]


@pytest.mark.parametrize("start, version", [("0048_gate_stopped_user", 1), ("0057_unshown_stories", 2)])
def test_the_previous_release_can_come_back_after_a_failed_update(make_db, start, version):  # noqa: F811
    """From v0.1.225, and from unreleased source that had raised the version and dropped a table."""
    engine = make_db()
    stamp(engine, "0001_baseline")
    alembic_state.upgrade_on_startup(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE schema_contracts SET version = :v"), {"v": version})
        if version == 2:
            conn.execute(text("DROP TABLE companion_person_digests"))
    stamp(engine, start)
    alembic_state._reset_cache_for_tests()
    alembic_state.upgrade_on_startup(engine)
    with engine.connect() as conn:
        assert database_ops_schema_version(conn) == 1  # what v0.1.225's ops service accepts
        assert conn.execute(text("SELECT to_regclass('companion_person_digests')")).scalar()  # its memory update's
    require_ops_schema(engine)


def test_upgrade_records_the_version_and_never_lowers_it(make_db):  # noqa: F811
    engine = make_db()
    stamp(engine, "0017_ops_job_indexes")
    with engine.connect() as conn:
        assert database_ops_schema_version(conn) is None
    alembic_state.upgrade_on_startup(engine)
    with engine.begin() as conn:
        assert database_ops_schema_version(conn) == source_ops_schema_version()
        conn.execute(text("UPDATE schema_contracts SET version = 99"))
    stamp(engine, "0017_ops_job_indexes")
    alembic_state._reset_cache_for_tests()
    alembic_state.upgrade_on_startup(engine)
    with engine.connect() as conn:
        assert database_ops_schema_version(conn) == 99


def test_only_a_known_ops_schema_is_usable(make_db):  # noqa: F811
    engine = make_db()
    require_ops_schema(engine)  # not managed by Alembic yet
    stamp(engine, "0017_ops_job_indexes")
    require_ops_schema(engine)  # before the version was recorded
    alembic_state.upgrade_on_startup(engine)
    require_ops_schema(engine)

    def execute(sql):
        with engine.begin() as conn:
            conn.execute(text(sql))

    execute("UPDATE schema_revision SET version_num = '0999_other_tables'")
    require_ops_schema(engine)  # a newer migration of other tables
    execute("UPDATE schema_contracts SET version = version + 1")
    with pytest.raises(OpsSchemaStale):
        require_ops_schema(engine)
    for lost in ("DELETE FROM schema_contracts", "DROP TABLE schema_contracts"):
        execute(lost)
        with pytest.raises(OpsSchemaStale):
            require_ops_schema(engine)
    execute("UPDATE schema_revision SET version_num = '0018_schema_contracts'")
    with pytest.raises(OpsSchemaStale):
        require_ops_schema(engine)


def test_ops_service_neither_starts_nor_answers_on_newer_ops_tables(make_db, monkeypatch):  # noqa: F811
    engine = make_db()
    stamp(engine, "0001_baseline")
    alembic_state.upgrade_on_startup(engine)
    service = SimpleNamespace(store=SimpleNamespace(engine=engine))
    control = OpsControlServer(lambda: service, ("127.0.0.1", 0))
    try:
        assert control.service() is service
        with engine.begin() as conn:
            conn.execute(text("UPDATE schema_contracts SET version = version + 1"))
        with pytest.raises(OpsSchemaStale):  # migrated while the service was running
            control.service()
    finally:
        control.socket.close()

    from llm_bawt.ops import store
    from llm_bawt.utils import db

    build = Mock()
    monkeypatch.setattr(db, "get_shared_engine", lambda _config: engine)
    monkeypatch.setattr(store, "OpsStore", build)
    with pytest.raises(OpsSchemaStale):
        health_runtime.build_full_service()
    build.assert_not_called()


def test_the_ops_service_sets_up_a_new_database_before_it_builds_its_stores(make_db, monkeypatch):  # noqa: F811
    """It starts beside the app and can get there first."""
    from llm_bawt.ops import store
    from llm_bawt.utils import db

    class Built(Exception):
        pass

    def build(_config):
        with engine.connect() as conn:
            assert alembic_state.read_revision(conn) == HEAD
        raise Built

    engine = make_db()
    monkeypatch.setattr(db, "get_shared_engine", lambda _config: engine)
    monkeypatch.setattr(store, "OpsStore", build)
    with pytest.raises(Built):
        health_runtime.build_full_service()
