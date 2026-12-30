"""The ops and gate tables come out the same on new and existing installs, and the startup
upgrade itself: revision states, concurrent starters and rollback. Disposable PostgreSQL."""

from __future__ import annotations

import io
import threading

import pytest
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.exc import OperationalError
from sqlmodel import Session

from tests.full_store_fixture import load_previous_release
from tests.ops_tables import MODELS
from tests.private_postgres import private_module_db, private_pg, private_url  # noqa: F401  (fixtures)

pytest.importorskip("alembic")

from llm_bawt.ops import store as ops_store
from llm_bawt.ops.models import OpsOperation
from llm_bawt.utils import alembic_state, schema

pytestmark = [pytest.mark.integration]

HEAD = "0073_playground_approvers"

OWNED_TABLES = ("ops_operations", "ops_jobs", "ops_operation_revisions", "ops_bell_outbox",
                "ops_release_runs", "ops_release_events", "quiesce_run_sightings", "ops_host_access")


@pytest.fixture
def make_db(private_pg, private_module_db):  # noqa: F811
    """Return the module's private *_test database, reset to an empty public schema.

    The PG test boundary admits only the env-selected *_test database, so each
    call wipes and reuses it rather than creating a second one. Callers capture
    what they need from one phase before starting the next.
    """
    url = private_url(private_pg, private_module_db)
    engines: list = []

    def _make():
        # A fresh engine per phase: what is known about a database is cached per engine.
        alembic_state._reset_cache_for_tests()
        for old in engines:
            old.dispose()
        engine = create_engine(url, pool_pre_ping=True)
        engines.append(engine)
        with engine.begin() as conn:
            conn.execute(text("DROP SCHEMA public CASCADE"))
            conn.execute(text("CREATE SCHEMA public"))
        return engine

    yield _make
    alembic_state._reset_cache_for_tests()
    for old in engines:
        old.dispose()


def new_process(engine):
    """A fresh engine, as a restarted process would have."""
    return create_engine(engine.url, pool_pre_ping=True)


def stamp(engine, revision: str) -> None:
    from alembic import command

    with engine.begin() as conn:
        command.stamp(alembic_state.alembic_config(conn), revision)


def revision_module(name: str):
    return alembic_state._script().get_revision(name).module


# --- what the revisions create ----------------------------------------------------

@pytest.mark.parametrize("name", ["0002_ops_store", "0004_gates", "0035_ops_catalog_proposals"])
def test_the_previous_release_and_an_early_install_end_with_the_same_tables(make_db, name):
    from tests.test_alembic_turn_logs_pg import assert_same, owned

    revision = revision_module(name)
    tables = getattr(revision, "TABLES", None) or revision.TABLE
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD
    expected = owned(fresh, tables)
    assert {row[0] for row in expected["columns"]} == set(tables)

    def existing_install():
        engine = make_db()
        load_previous_release(engine)
        with engine.begin() as conn:  # v0.1.222 still uses these two, so they stay until it is gone
            conn.exec_driver_sql("ALTER TABLE ops_jobs DROP COLUMN worker_slot_at")
            conn.exec_driver_sql("ALTER TABLE ops_operations DROP COLUMN execution_mode")
        return engine

    previous = existing_install()
    assert alembic_state.upgrade_on_startup(previous) == HEAD
    assert_same(owned(previous, tables), expected)

    early = existing_install()
    added = revision.ADDED_COLUMNS
    if name == "0035_ops_catalog_proposals":
        added = {"ops_catalog_proposals": added}
    with early.begin() as conn:
        run = conn.exec_driver_sql
        for index in revision.INDEXES:
            run(f"DROP INDEX IF EXISTS {index}")
        for table, columns in added.items():
            run(f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN {column}" for column in columns))
    assert alembic_state.upgrade_on_startup(early) == HEAD
    assert_same(owned(early, tables), expected)


#: Columns no model maps any more, kept (nullable) while the previous release may come
#: back and select them. See "Changing an ops or gate table" in ``migrations/README.md``.
LEAVING = {"ops_jobs": {"test_run_pin_json": True}}  # TASK-4205


def test_the_models_match_what_is_created(make_db):
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    found = inspect(engine)
    for model in MODELS:
        table = model.__table__
        columns = {column["name"]: column["nullable"] for column in found.get_columns(table.name)}
        mapped = {column.name: column.nullable for column in table.columns}
        assert columns == mapped | LEAVING.get(table.name, {}), table.name
        assert {index.name for index in table.indexes} <= {index["name"] for index in found.get_indexes(table.name)}


def test_an_early_install_keeps_its_rows_and_settings(make_db):
    engine = make_db()
    load_previous_release(engine)
    release = revision_module("0002_ops_store")
    with Session(engine) as session:
        for slug, approval in (("asks", True), ("free", False)):
            session.add(OpsOperation(id=slug, slug=slug, title=slug, version=3, approval_required=approval))
        session.commit()
    with engine.begin() as conn:
        run = conn.exec_driver_sql
        run("ALTER TABLE ops_operations DROP COLUMN notify_bell")
        for column in release.REMOVED_RELEASE_COLUMNS:
            run(f"ALTER TABLE ops_release_runs ADD COLUMN {column} TEXT")

    assert alembic_state.upgrade_on_startup(engine) == HEAD

    with engine.connect() as conn:
        assert conn.exec_driver_sql("SELECT slug, approval_required, notify_bell FROM ops_operations ORDER BY slug"
                                    ).all() == [("asks", True, False), ("free", False, False)]
    assert not release.REMOVED_RELEASE_COLUMNS & {c["name"] for c in inspect(engine).get_columns("ops_release_runs")}
    for _start in range(2):  # opening the store records each operation's current version, once
        store = ops_store.OpsStore(None, engine=new_process(engine))
        assert [store.list_revisions(slug)[1] for slug in ("asks", "free")] == [1, 1]


# --- revision state --------------------------------------------------------------

def test_a_database_without_a_revision_is_upgraded(make_db):
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD

    existing = make_db()
    with existing.begin() as conn:
        conn.execute(text("CREATE TABLE unrelated (id int)"))
        conn.execute(text("INSERT INTO unrelated VALUES (1)"))
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    with existing.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM unrelated")).scalar_one() == 1


def test_the_recorded_revision_moves_to_the_new_table(make_db):
    """Releases up to v0.1.222 only look at alembic_version, so none may be left."""
    engine = make_db()
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)"))
        conn.execute(text("INSERT INTO alembic_version VALUES ('0017_ops_job_indexes')"))
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    tables = inspect(engine).get_table_names()
    assert "schema_revision" in tables and "alembic_version" not in tables


def test_make_migrate_upgrades_the_database_it_then_reads(make_db, monkeypatch):
    """An explicit LLM_BAWT_ALEMBIC_URL wins over the configured install for both."""
    from alembic import command

    engine = make_db()
    monkeypatch.setenv("LLM_BAWT_POSTGRES_USER", "another_install")  # connecting with it fails
    monkeypatch.setenv("LLM_BAWT_ALEMBIC_URL", engine.url.render_as_string(hide_password=False))
    alembic_state.upgrade_by_hand()
    config = alembic_state.alembic_config()
    config.stdout = io.StringIO()
    command.current(config)
    assert HEAD in config.stdout.getvalue()
    with engine.connect() as conn:
        assert alembic_state.read_revision(conn) == HEAD


@pytest.mark.parametrize("rows", [[], ["nope_rev"], ["0001_baseline", "0002_ops_store"]])
def test_invalid_states_fail_closed(make_db, rows):
    engine = make_db()
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE schema_revision (version_num VARCHAR(32) NOT NULL)"))
        for rev in rows:
            conn.execute(text("INSERT INTO schema_revision VALUES (:r)"), {"r": rev})
    with pytest.raises(alembic_state.AlembicStateError):
        alembic_state.upgrade_on_startup(engine)


def test_older_source_runs_on_a_newer_database(make_db):
    """TASK-3977: neither the ops reconciler's older image nor an app rolled back
    to its previous release may be locked out by a migration."""
    engine = make_db()
    stamp(engine, "0001_baseline")
    alembic_state.upgrade_on_startup(engine)
    with engine.begin() as conn:
        conn.execute(text("UPDATE schema_revision SET version_num = '9999_from_a_newer_app'"))
    older = new_process(engine)
    assert ops_store.OpsStore(None, engine=older).list_jobs(limit=1) == []
    assert alembic_state.upgrade_on_startup(older) == "9999_from_a_newer_app"
    older.dispose()


def test_ancestry_not_string_order():
    assert alembic_state.is_at_or_after("0002_ops_store", "0001_baseline")
    assert alembic_state.is_at_or_after("0002_ops_store", "0002_ops_store")
    assert not alembic_state.is_at_or_after("0001_baseline", "0002_ops_store")
    assert not alembic_state.is_at_or_after(None, "0001_baseline")
    with pytest.raises(alembic_state.AlembicStateError):
        alembic_state.is_at_or_after("0002_ops_store", "9999_missing")


# --- concurrency and failure ----------------------------------------------------

def test_two_concurrent_starters_upgrade_once(make_db, private_pg):  # noqa: F811
    first = make_db()
    stamp(first, "0001_baseline")
    second = create_engine(first.url, pool_pre_ping=True)
    upgrades: list[int] = []
    orig = schema.ensure_relations
    barrier = threading.Barrier(2)

    def counting(conn, relations):
        if "ops_jobs" in relations:
            upgrades.append(1)
        return orig(conn, relations)

    results: list[object] = []

    def start(engine):
        barrier.wait()
        results.append(alembic_state.upgrade_on_startup(engine))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(schema, "ensure_relations", counting)
        threads = [threading.Thread(target=start, args=(e,)) for e in (first, second)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
    second.dispose()
    assert results == [HEAD, HEAD]
    assert len(upgrades) == 1


def test_failed_upgrade_rolls_back_and_releases_lock(make_db):
    engine = make_db()
    stamp(engine, "0001_baseline")

    def boom(conn, _relations):
        conn.execute(text("CREATE TABLE half_applied (id int)"))
        raise RuntimeError("simulated migration failure")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(schema, "ensure_relations", boom)
        with pytest.raises(RuntimeError, match="simulated"):
            alembic_state.upgrade_on_startup(engine)

    tables = set(inspect(engine).get_table_names())
    assert "half_applied" not in tables
    with engine.connect() as conn:
        assert alembic_state.read_revision(conn) == "0001_baseline"
        got = conn.execute(text("SELECT pg_try_advisory_lock(hashtext('llm-bawt-runtime-schema'))")).scalar()
        assert got is True
        conn.execute(text("SELECT pg_advisory_unlock(hashtext('llm-bawt-runtime-schema'))"))
    assert alembic_state.upgrade_on_startup(engine) == HEAD


def _needs_a_locked_table(engine):
    """An install whose next start really has to alter ``topic_watches``."""
    alembic_state.upgrade_on_startup(engine)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE topic_watches ALTER COLUMN topic TYPE VARCHAR(16)"))
    stamp(engine, "0054_memory_leftovers")
    return new_process(engine)


def test_a_running_backup_delays_both_starts_instead_of_failing_them(make_db, monkeypatch):
    """TASK-4364: pg_dump holds this lock on every table until it ends."""
    first = _needs_a_locked_table(make_db())
    second = create_engine(first.url)
    tries: list[float] = []
    monkeypatch.setattr(alembic_state.time, "sleep", tries.append)
    for engine in (first, second):
        event.listen(engine, "connect", lambda dbapi, _record: _session_lock_timeout(dbapi, "200ms"))
    first.dispose()
    results: list[object] = []
    threads = [threading.Thread(target=lambda e=e: results.append(alembic_state.upgrade_on_startup(e)))
               for e in (first, second)]
    backup = create_engine(first.url)
    with backup.connect() as dump, dump.begin():
        dump.execute(text("LOCK TABLE topic_watches IN ACCESS SHARE MODE"))
        for thread in threads:
            thread.start()
        while len(tries) < 4:
            threading.Event().wait(0.05)
        assert results == []
    for thread in threads:
        thread.join(60)
    assert results == [HEAD, HEAD]
    backup.dispose()
    second.dispose()


def test_a_table_locked_for_too_long_fails_the_start(make_db, monkeypatch):
    engine = _needs_a_locked_table(make_db())
    event.listen(engine, "connect", lambda dbapi, _record: _session_lock_timeout(dbapi, "200ms"))
    engine.dispose()
    monkeypatch.setattr(alembic_state, "LOCKED_TABLE_WAIT_SECONDS", 0)
    backup = create_engine(engine.url)
    with backup.connect() as dump, dump.begin():
        dump.execute(text("LOCK TABLE topic_watches IN ACCESS SHARE MODE"))
        with pytest.raises(OperationalError, match="lock timeout"):
            alembic_state.upgrade_on_startup(engine)
    backup.dispose()
    with engine.connect() as conn:
        assert alembic_state.read_revision(conn) == "0054_memory_leftovers"


def _session_lock_timeout(dbapi, value):
    with dbapi.cursor() as cursor:
        cursor.execute(f"SET lock_timeout = '{value}'")
    dbapi.commit()


@pytest.mark.parametrize(("stamped", "column"), [
    ("0007_playground_revisions", "test_run_pin_json"),  # TASK-2699, added by 0008
    ("0011_session_private", "progress_json"),  # TASK-3262, added by 0012
])
def test_a_later_job_column_reaches_a_database_past_0002(make_db, stamped, column):
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    with engine.begin() as conn:
        conn.execute(text(f"ALTER TABLE ops_jobs DROP COLUMN {column}"))
    stamp(engine, stamped)
    assert alembic_state.upgrade_on_startup(new_process(engine)) == HEAD
    assert ops_store.OpsStore(None, engine=new_process(engine)).list_jobs(limit=1) == []


def test_skipped_drops_are_retried_and_only_dead_fallbacks_cleared(make_db):
    from tests.test_alembic_bots_pg import INSERT_BOT

    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    revision = revision_module("0044_finish_drops")
    with engine.begin() as conn:
        run = conn.exec_driver_sql
        for index in revision.INDEXES:
            table = ("system_events" if "events" in index else
                     "turn_logs" if "turn_logs" in index else "tool_call_records")
            run(f"CREATE INDEX {index} ON {table} (id)")
        run("ALTER TABLE turn_changed_files ADD COLUMN overlapping BOOLEAN, ADD COLUMN manifest_truncated BOOLEAN")
        run("INSERT INTO models (key, vendor, display_name, default_context_window)"
            " VALUES ('fixture-model', 'fixture', 'Fixture', 1000)")
        run("INSERT INTO access_paths (key, vendor, protocol, auth_mechanism)"
            " VALUES ('fixture-path', 'anthropic', 'anthropic-messages', 'api-key')")
        endpoint = run("INSERT INTO model_endpoints (model_id, access_path_id) SELECT m.id, a.id"
                       " FROM models m, access_paths a WHERE m.key = 'fixture-model' AND a.key = 'fixture-path'"
                       " RETURNING id").scalar_one()
        for slug, fallback in (("live", endpoint), ("dead", endpoint + 1000)):
            run(INSERT_BOT.format(slug))
            run("UPDATE bot_profiles SET harness = 'claude-code', endpoint_id = %s, secondary_endpoint_id = %s"
                " WHERE slug = %s", (endpoint, fallback, slug))
    # A fallback saved after the migration read the dead one stays.
    with engine.connect() as conn:
        assert conn.execute(revision.CLEAR_FALLBACK, {"slug": "live", "dead": endpoint + 1000}).rowcount == 0

    def finish():
        stamp(engine, revision.down_revision)
        assert alembic_state.upgrade_on_startup(new_process(engine)) == HEAD
        with engine.connect() as conn:
            fallbacks = conn.exec_driver_sql("SELECT slug, secondary_endpoint_id FROM bot_profiles"
                                             " WHERE slug IN ('live', 'dead') ORDER BY slug").all()
            assert fallbacks == [("dead", None), ("live", endpoint)]
            assert not conn.execute(text("SELECT indexname FROM pg_indexes WHERE indexname = ANY(:n)"),
                                    {"n": list(revision.INDEXES)}).all()
            return conn.execute(text("SELECT count(*) FROM information_schema.columns"
                                     " WHERE table_name = 'turn_changed_files' AND column_name = ANY(:n)"),
                                {"n": list(revision.COLUMNS)}).scalar_one()

    with engine.connect() as busy:
        busy.exec_driver_sql("SELECT 1 FROM turn_changed_files")  # an open read holds the table
        assert finish() == 2  # still starts, with the unused columns left
    assert finish() == 0
