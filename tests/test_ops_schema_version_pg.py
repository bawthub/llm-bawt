"""TASK-3977: the number that says when a pinned ops image is too old for the database."""

from __future__ import annotations

import hashlib

from sqlalchemy import text

from tests.private_postgres import private_module_db, private_pg  # noqa: F401  (fixtures)
from tests.test_alembic_ops_store_pg import OWNED_TABLES, make_db, stamp  # noqa: F401

from llm_bawt.ops.schema_revision import database_ops_schema_version, source_ops_schema_version
from llm_bawt.utils import alembic_state

import pytest

pytestmark = [pytest.mark.integration]

TABLES = (*OWNED_TABLES, "system_gates", "gate_members", "gate_escalations", "ops_resume_notices")

#: Version -> fingerprint of the ops and gate tables. If this fails, you changed
#: one of them: raise ``migrations/ops_schema_version`` and ADD a line here.
#: Never edit an existing line; a pinned ops image relies on it.
FINGERPRINTS = {
    1: "81efbfed2f802056f381780beb056983c7baf009fc17c9bdd69999e2c521635b",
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
