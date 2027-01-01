"""TASK-2045 guarded purge on a test-owned PostgreSQL schema, never a live bot."""
from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from llm_bawt import bot_purge_execute as ex
from llm_bawt import bot_purge_preview as preview
from llm_bawt.service.scheduled_prompts.management import PromptManagement
from llm_bawt.utils.prompt_timing import PromptTiming
from llm_bawt.service.routes.prompt_schedules import ScheduleInput
from tests.message_schema_fixture import create_ownership_activations
from tests.scheduler_tables import create_schedule, create_scheduler_tables
from tests.test_bot_data_purge_pg import purge_db, seed  # noqa: F401 (shared isolated fixture)

pytestmark = pytest.mark.integration


@pytest.fixture
def db(request):
    engine, _unused = request.getfixturevalue("purge_db")
    seed(engine, keep_profile=True)
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE bot_profile_tags (bot_slug TEXT, tag_slug TEXT)")
        conn.exec_driver_sql("""INSERT INTO bot_profile_tags VALUES
            ('source','private'),('source','coder'),('dash','private')""")
        for ddl in ("ADD COLUMN status TEXT DEFAULT 'ok'", "ADD COLUMN end_reason TEXT",
                    "ADD COLUMN ended_at TIMESTAMP DEFAULT now()",
                    "ADD COLUMN created_at TIMESTAMP DEFAULT now()",
                    # Columns turn_admission.classify_target reads.
                    "ADD COLUMN agent_session_key TEXT", "ADD COLUMN agent_request_id TEXT",
                    "ADD COLUMN agent_backend TEXT", "ADD COLUMN agent_steer_caps TEXT",
                    "ADD COLUMN user_id TEXT", "ADD COLUMN lane TEXT NOT NULL DEFAULT 'main'"):
            conn.exec_driver_sql(f"ALTER TABLE turn_logs {ddl}")
        conn.exec_driver_sql("CREATE TABLE bot_renames (old_slug TEXT, new_slug TEXT, status TEXT)")
    return engine


def count(engine, sql):
    with engine.connect() as conn:
        return conn.exec_driver_sql(sql).scalar_one()


def run(engine, *, delete_profile=True, digest=None, slug="source"):
    if digest is None:
        digest = preview.preview_bot_purge(engine, slug, delete_profile=delete_profile)["manifest_digest"]
    return ex.execute_bot_purge(engine, slug, manifest_digest=digest, delete_profile=delete_profile)


def assert_untouched(engine):
    assert count(engine, "SELECT count(*) FROM bot_profiles WHERE slug='source'") == 1
    assert count(engine, "SELECT count(*) FROM bot_profile_tags WHERE bot_slug='source'") == 2
    assert count(engine, "SELECT count(*) FROM messages WHERE bot_id='source'") == 1
    assert count(engine, "SELECT count(*) FROM sessions WHERE bot_id='source'") == 3


def test_delete_and_purge_removes_profile_tags_and_data_in_one_commit(db):
    manifest = preview.preview_bot_purge(db, "source", delete_profile=True)
    rows = {r["key"]: r for r in manifest["inventory"]}
    assert manifest["scope"] == "delete_profile_and_purge_data" and manifest["execution_enabled"] is True
    assert rows["bot_profiles"]["disposition"] == rows["bot_profile_tags"]["disposition"] == "deleted"
    assert rows["bot_profile_tags"]["count"] == 2

    result = run(db, digest=manifest["manifest_digest"])
    assert result["profile_deleted"] is True
    assert result["deleted_rows"]["bot_profiles"] == 1
    assert result["deleted_rows"]["bot_profile_tags"] == 2  # privacy tag included
    assert result["deleted_rows"]["messages"] == 1
    assert {r["key"] for r in result["retained"]} >= {"bot_profile_changes", "inter_bot_deliveries"}
    assert count(db, "SELECT count(*) FROM bot_profiles WHERE slug='source'") == 0
    assert count(db, "SELECT count(*) FROM bot_profile_tags WHERE bot_slug='source'") == 0
    assert count(db, "SELECT count(*) FROM sessions WHERE bot_id='source'") == 0
    # Other bots and retained audit are untouched.
    assert count(db, "SELECT count(*) FROM bot_profile_tags WHERE bot_slug='dash'") == 1
    assert count(db, "SELECT count(*) FROM messages WHERE bot_id='dash'") == 1
    assert count(db, "SELECT count(*) FROM bot_profile_changes WHERE bot_slug='source'") == 1


def test_purge_takes_private_facts_captured_requests_and_unshared_result_files(db, monkeypatch):
    from llm_bawt.sessions import tool_call_store

    files = {"only-source": 1, "shared": 1}
    monkeypatch.setattr(tool_call_store, "_get_tool_blob_backend",
                        lambda: type("Files", (), {"delete": staticmethod(files.pop)}))
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO entity_profile_attributes VALUES "
                             "('USER','person','source'),('USER','person','dash'),('USER','person',NULL)")
        conn.exec_driver_sql("INSERT INTO turn_egress_requests VALUES ('t-source','a'),('t-dash','b')")
        conn.exec_driver_sql("INSERT INTO tool_call_records(id,bot_id,result_blob_key) VALUES "
                             "(11,'source','only-source'),(12,'source','shared'),(13,'dash','shared')")
    preview_rows = {r["key"]: r for r in preview.preview_bot_purge(db, "source")["inventory"]}
    assert preview_rows["private_user_facts"]["count"] == preview_rows["turn_egress_requests"]["count"] == 1

    deleted = run(db, delete_profile=False)["deleted_rows"]

    assert deleted["private_user_facts"] == deleted["turn_egress_requests"] == deleted["tool_result_files"] == 1
    assert count(db, "SELECT count(*) FROM entity_profile_attributes WHERE entity_id='person'") == 2
    assert count(db, "SELECT turn_id FROM turn_egress_requests") == "t-dash"
    assert list(files) == ["shared"]


def test_purge_takes_digests_an_older_release_wrote_after_a_rollback(db):
    """Migration 0023 drops companion_digests once; v0.1.222 running again recreates it."""
    with db.begin() as conn:
        for table in ("companion_digests", "companion_person_digests"):
            conn.exec_driver_sql(f"CREATE TABLE {table} (bot_id TEXT)")
            conn.exec_driver_sql(f"INSERT INTO {table} VALUES ('source'),('dash')")
    deleted = run(db, delete_profile=False)["deleted_rows"]
    assert deleted["companion_digests"] == deleted["companion_person_digests"] == 1
    assert count(db, "SELECT bot_id FROM companion_digests") == "dash"


def test_standalone_purge_keeps_profile_and_tags(db):
    result = run(db, delete_profile=False)
    assert result["profile_deleted"] is False
    assert "bot_profiles" not in result["deleted_rows"]
    assert count(db, "SELECT count(*) FROM bot_profiles WHERE slug='source'") == 1
    assert count(db, "SELECT count(*) FROM bot_profile_tags WHERE bot_slug='source'") == 2
    assert count(db, "SELECT count(*) FROM messages WHERE bot_id='source'") == 0


@pytest.mark.parametrize("delete_profile", [False, True])
def test_memory_ownership_activation_is_retained_and_inventoried(db, delete_profile):
    with db.begin() as conn:
        create_ownership_activations(conn)
        conn.execute(text("""
            INSERT INTO memory_ownership_activations (bot_id, mode, actor_id)
            VALUES ('source', 'new', 'synthetic-create')
        """))
    manifest = preview.preview_bot_purge(db, "source", delete_profile=delete_profile)
    rows = {r["key"]: r for r in manifest["inventory"]}
    assert rows["memory_ownership_activations"]["count"] == 1
    assert rows["memory_ownership_activations"]["disposition"] == "retained"
    run(db, delete_profile=delete_profile, digest=manifest["manifest_digest"])
    assert count(db, "SELECT count(*) FROM memory_ownership_activations WHERE bot_id='source'") == 1


def test_digest_is_action_specific(db):
    standalone = preview.preview_bot_purge(db, "source")["manifest_digest"]
    with pytest.raises(ex.PurgeStale):
        run(db, digest=standalone)
    assert_untouched(db)


@pytest.mark.parametrize("digest", ["", None, "not-a-digest"])
def test_missing_or_malformed_digest_is_refused_before_any_query(db, digest):
    with pytest.raises(ex.PurgeStale) as refused:
        ex.execute_bot_purge(db, "source", manifest_digest=digest, delete_profile=True)
    assert refused.value.status == 409
    assert_untouched(db)


@pytest.mark.parametrize("change", [
    "UPDATE bot_profiles SET last_session_id=NULL WHERE slug='source'",
    "INSERT INTO bot_profile_tags VALUES ('source','reviewer')",
    "INSERT INTO messages VALUES ('m-new','source','s-active')",
])
def test_stale_preview_is_409_and_nothing_is_deleted(db, change):
    digest = preview.preview_bot_purge(db, "source", delete_profile=True)["manifest_digest"]
    with db.begin() as conn:
        conn.exec_driver_sql(change)
    with pytest.raises(ex.PurgeStale) as refused:
        run(db, digest=digest)
    assert refused.value.status == 409
    assert count(db, "SELECT count(*) FROM bot_profiles WHERE slug='source'") == 1
    assert count(db, "SELECT count(*) FROM sessions WHERE bot_id='source'") == 3


def test_running_turn_is_423(db):
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO turn_logs(id,bot_id,status,ended_at) VALUES ('t-live','source','streaming',NULL)")
    with pytest.raises(ex.PurgeLocked) as refused:
        run(db)
    assert refused.value.status == 423 and refused.value.code == "active"
    assert_untouched(db)


def test_running_side_chat_turn_blocks_too(db):
    with db.begin() as conn:
        conn.exec_driver_sql("""INSERT INTO turn_logs(id,bot_id,status,ended_at,lane)
            VALUES ('t-side','source','streaming',NULL,'side')""")
    with pytest.raises(ex.PurgeLocked) as refused:
        run(db)
    assert refused.value.code == "active"
    assert_untouched(db)


@pytest.mark.parametrize("status", ["streaming", "reserved"])
def test_old_open_turn_still_blocks(db, status):
    # Age is not termination evidence: an abandoned open row must be recovered first.
    with db.begin() as conn:
        conn.exec_driver_sql(f"""INSERT INTO turn_logs(id,bot_id,status,ended_at,created_at)
            VALUES ('t-old','source','{status}',NULL, now() - interval '7 hours')""")
    with pytest.raises(ex.PurgeLocked) as refused:
        run(db)
    assert refused.value.code == "active"
    assert_untouched(db)


def advisory_locks(engine):
    return count(engine, "SELECT count(*) FROM pg_locks WHERE locktype='advisory' "
                 "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())")  # timing-ok: post-hoc leaked-lock count after the purge settled, not a wait or poll


def test_turn_admitted_while_purge_waits_is_seen_and_refused(db):
    """Admission holds the bot's lock and commits an open turn while purge waits for it."""
    digest = preview.preview_bot_purge(db, "source", delete_profile=True)["manifest_digest"]
    admitter = db.connect()
    tx = admitter.begin()
    admitter.execute(text("SELECT pg_advisory_xact_lock(hashtext('source'))"))  # turn_admission.lock_target
    admitter.execute(text("INSERT INTO turn_logs(id,bot_id,status,ended_at) VALUES ('t-new','source','streaming',NULL)"))
    errors = []

    def purge():
        try:
            run(db, digest=digest)
        except Exception as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    worker = threading.Thread(target=purge)
    worker.start()
    worker.join(0.5)
    assert worker.is_alive()  # waiting on the admission fence, nothing deleted yet
    tx.commit()
    admitter.close()
    worker.join(10)
    # The new turn is visible to the snapshot: it changes the counted turn rows
    # (stale) and is an open turn (active). Either way nothing is deleted.
    assert len(errors) == 1 and isinstance(errors[0], ex.PurgeRefused)
    assert errors[0].code in {"stale_preview", "active"}
    assert_untouched(db)
    assert count(db, "SELECT count(*) FROM turn_logs WHERE id='t-new'") == 1
    assert advisory_locks(db) == 0


def test_admission_cannot_start_while_purge_runs(db, monkeypatch):
    """While the purge holds the fence, the admission lock is unavailable to others."""
    seen = []
    original = ex._check_active

    def probe(conn, slug, tables):
        with db.connect() as other:
            seen.append(other.execute(text("SELECT pg_try_advisory_xact_lock(hashtext('source'))")).scalar_one())
            other.rollback()
        return original(conn, slug, tables)

    monkeypatch.setattr(ex, "_check_active", probe)
    assert run(db)["profile_deleted"] is True
    assert seen == [False]
    assert advisory_locks(db) == 0


def test_admission_held_past_the_wait_is_busy_and_releases_nothing(db, monkeypatch):
    monkeypatch.setattr(ex, "FENCE_WAIT_SECONDS", 0.2)
    digest = preview.preview_bot_purge(db, "source", delete_profile=True)["manifest_digest"]
    admitter = db.connect()
    tx = admitter.begin()
    admitter.execute(text("SELECT pg_advisory_xact_lock(hashtext('source'))"))
    try:
        with pytest.raises(ex.PurgeLocked) as refused:
            run(db, digest=digest)
        assert refused.value.code == "busy"
    finally:
        tx.rollback()
        admitter.close()
    assert_untouched(db)
    assert advisory_locks(db) == 0
    assert run(db, digest=digest)["profile_deleted"] is True


def test_refusal_inside_the_snapshot_still_releases_the_fence(db):
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO turn_logs(id,bot_id,status,ended_at) VALUES ('t-live','source','streaming',NULL)")
    with pytest.raises(ex.PurgeLocked):
        run(db)
    assert advisory_locks(db) == 0


def test_undelivered_message_to_bot_is_423(db):
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO inter_bot_deliveries VALUES ('d-q','dash','source','QUEUED','{}',NULL)")
    with pytest.raises(ex.PurgeLocked):
        run(db)
    assert_untouched(db)


def test_reserved_identity_is_423(db):
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO bot_profiles VALUES ('system', NULL)")
    with pytest.raises(ex.PurgeLocked) as refused:
        run(db, slug="system")
    assert refused.value.code == "protected"
    assert count(db, "SELECT count(*) FROM bot_profiles WHERE slug='system'") == 1


@pytest.mark.parametrize("delete_profile", [True, False])
def test_shared_storage_refuses_both_actions(db, delete_profile):
    # A profile-less raw alias sharing the storage key makes partition rows unattributable.
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO sessions VALUES ('s-alias','Source!','owner','active')")
    with pytest.raises(ex.PurgeLocked) as refused:
        run(db, delete_profile=delete_profile)
    assert refused.value.code == "protected"
    assert_untouched(db)


def test_missing_profile_is_not_found(db):
    with db.begin() as conn:
        conn.exec_driver_sql("DELETE FROM bot_profiles WHERE slug='source'")
    with pytest.raises(ex.PurgeRefused) as refused:
        run(db)
    assert refused.value.code == "not_found"


def test_profile_deleted_first_then_purge_removes_its_leftovers(db):
    """TASK-3278: a bot deleted without its data can still be purged by id."""
    with db.begin() as conn:
        conn.exec_driver_sql("DELETE FROM bot_profile_tags WHERE bot_slug='source'")
        conn.exec_driver_sql("DELETE FROM bot_profiles WHERE slug='source'")
    result = run(db, delete_profile=False)
    assert result["deleted_rows"]["messages"] == 1
    assert count(db, "SELECT count(*) FROM messages WHERE bot_id='source'") == 0
    assert count(db, "SELECT count(*) FROM sessions WHERE bot_id='source'") == 0
    assert count(db, "SELECT count(*) FROM messages WHERE bot_id='dash'") == 1


def _provenance_and_partitions(engine):
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE agent_content_turns (id TEXT PRIMARY KEY, bot_id TEXT)")
        conn.exec_driver_sql("CREATE TABLE agent_content_lineage (source_id TEXT, target_id TEXT)")
        conn.exec_driver_sql("CREATE TABLE agent_content_write_decisions (id TEXT, bot_id TEXT)")
        conn.exec_driver_sql("INSERT INTO agent_content_turns VALUES ('t-src','source'),('t-dash','dash')")
        conn.exec_driver_sql("INSERT INTO agent_content_lineage VALUES ('m1','t-src'),('m2','t-dash')")
        conn.exec_driver_sql("INSERT INTO agent_content_write_decisions VALUES ('w1','source'),('w2','dash')")
        conn.exec_driver_sql("CREATE TABLE chat_pending_questions (id TEXT, bot_id TEXT)")
        conn.exec_driver_sql("INSERT INTO chat_pending_questions VALUES ('q1','source'),('q2','source'),('q3','dash')")
        for bot in ("source", "dash"):
            for parent in ("messages", "forgotten_messages"):
                conn.exec_driver_sql(f"CREATE TABLE {parent}_p_{bot} (id TEXT)")


def regclass(engine, name):
    with engine.connect() as conn:
        return conn.exec_driver_sql(f"SELECT to_regclass('{name}')").scalar()


def test_delete_and_purge_removes_provenance_and_drops_empty_partitions(db):
    """TASK-3307: nothing of a deleted bot is left, not even empty partitions."""
    _provenance_and_partitions(db)
    result = run(db)
    assert result["deleted_rows"]["agent_content_turns"] == 1
    assert result["deleted_rows"]["agent_content_lineage"] == 1
    assert result["deleted_rows"]["agent_content_write_decisions"] == 1
    assert result["deleted_rows"]["chat_pending_questions"] == 2
    assert count(db, "SELECT count(*) FROM chat_pending_questions WHERE bot_id='dash'") == 1
    assert sorted(result["dropped_partitions"]) == ["forgotten_messages_p_source", "messages_p_source"]
    assert regclass(db, "messages_p_source") is None
    # Another bot keeps its provenance and partitions.
    assert count(db, "SELECT count(*) FROM agent_content_turns WHERE bot_id='dash'") == 1
    assert count(db, "SELECT count(*) FROM agent_content_lineage") == 1
    assert regclass(db, "messages_p_dash") is not None


@pytest.mark.parametrize("released", [True, False])
def test_partition_drop_retries_a_busy_table_in_short_waits(db, monkeypatch, released):
    """TASK-4185: every bot queues behind this wait, so it gives way between tries."""
    _provenance_and_partitions(db)
    run_drop = ex.drop_empty_partitions
    monkeypatch.setattr(ex, "drop_empty_partitions", lambda engine, slug: [])
    run(db)
    reader = db.connect()
    tx = reader.begin()
    reader.exec_driver_sql("SELECT * FROM messages_p_source")
    monkeypatch.setattr(ex, "DROP_LOCK_TIMEOUT", "20ms")
    waits = []

    def give_way(seconds):
        waits.append(seconds)
        if released and tx.is_active:
            tx.rollback()

    monkeypatch.setattr(ex.time, "sleep", give_way)
    try:
        dropped = run_drop(db, "source")
    finally:
        if tx.is_active:
            tx.rollback()
        reader.close()
    assert len(waits) == (1 if released else ex.DROP_ATTEMPTS - 1)
    assert sorted(dropped) == (["forgotten_messages_p_source", "messages_p_source"] if released else [])
    assert (regclass(db, "messages_p_source") is None) is released


def test_purge_keeps_partitions_of_a_bot_that_still_has_a_profile(db):
    _provenance_and_partitions(db)
    result = run(db, delete_profile=False)
    assert result["dropped_partitions"] == []
    assert regclass(db, "messages_p_source") is not None


def test_partitions_with_rows_are_never_dropped(db):
    _provenance_and_partitions(db)
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO forgotten_messages_p_source VALUES ('x')")
    assert run(db)["dropped_partitions"] == []
    assert regclass(db, "messages_p_source") is not None


def test_profileless_alias_still_refuses_purge(db):
    with db.begin() as conn:
        conn.exec_driver_sql("DELETE FROM bot_profiles WHERE slug='source'")
        conn.exec_driver_sql("INSERT INTO sessions VALUES ('s-alias','Source!','owner','active')")
    with pytest.raises(ex.PurgeLocked) as refused:
        run(db, delete_profile=False)
    assert refused.value.code == "protected"


def test_cross_bot_reference_rolls_back_everything(db):
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO messages VALUES ('foreign','dash','s-active')")
    with pytest.raises(ex.PurgeRefused) as refused:
        run(db)
    assert refused.value.code == "dependent"
    assert_untouched(db)


@pytest.mark.parametrize("lock", [
    "hashtext('bot-storage'), hashtext('source')",  # lock_bot_storage
    "hashtext('bot-tags'), hashtext('source')",  # bot_tags.catalog.lock_bot
])
def test_creation_and_tag_writers_fence_the_purge(db, monkeypatch, lock):
    monkeypatch.setattr(ex, "FENCE_WAIT_SECONDS", 0.2)
    digest = preview.preview_bot_purge(db, "source", delete_profile=True)["manifest_digest"]
    with db.begin() as writer:
        writer.exec_driver_sql(f"SELECT pg_advisory_xact_lock({lock})")
        with pytest.raises(ex.PurgeLocked) as refused:
            run(db, digest=digest)
    assert refused.value.code == "busy"
    assert_untouched(db)
    assert advisory_locks(db) == 0


def test_other_bots_keep_writing_while_a_purge_is_open(db, monkeypatch):
    """TASK-4185: a purge locks its own bot's rows, never a table every bot writes."""
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO scheduled_jobs VALUES ('j-other','dash')")
        conn.exec_driver_sql("INSERT INTO inter_bot_deliveries VALUES ('d-old','x','dash','QUEUED','{}',NULL)")
    wrote = []
    original = ex.delete_scoped_rows

    def write_after_deletes(conn, slug, tables):
        deleted = original(conn, slug, tables)
        with db.begin() as other:
            other.exec_driver_sql("SET LOCAL lock_timeout = '1s'")
            for sql in ("UPDATE bot_profiles SET last_session_id=NULL WHERE slug='dash'",
                        "INSERT INTO bot_profile_tags VALUES ('dash','coder')",
                        "INSERT INTO inter_bot_deliveries VALUES ('d-new','x','dash','QUEUED','{}',NULL)",
                        "UPDATE inter_bot_deliveries SET status='DISPATCHING' WHERE id='d-old'",
                        "UPDATE scheduled_jobs SET bot_id='dash' WHERE id='j-other'",
                        "INSERT INTO job_runs VALUES ('r-other','j-other','dash','PENDING')"):
                wrote.append(other.exec_driver_sql(sql).rowcount)
        return deleted

    monkeypatch.setattr(ex, "delete_scoped_rows", write_after_deletes)
    assert run(db)["profile_deleted"] is True
    assert wrote == [1] * 6
    assert count(db, "SELECT count(*) FROM bot_profiles WHERE slug='source'") == 0


def _change_after_snapshot(db, monkeypatch, sql, *, times):
    """Commit ``sql`` from another connection once the purge's snapshot is fixed."""
    calls = []
    original = ex.collect_preview

    def changed(conn, slug, **kwargs):
        result = original(conn, slug, **kwargs)
        calls.append(slug)
        if len(calls) <= times:
            with db.begin() as other:
                other.exec_driver_sql(sql)
        return result

    monkeypatch.setattr(ex, "collect_preview", changed)
    return calls


def test_row_changed_after_the_snapshot_restarts_the_purge(db, monkeypatch):
    digest = preview.preview_bot_purge(db, "source", delete_profile=True)["manifest_digest"]
    calls = _change_after_snapshot(
        db, monkeypatch, "UPDATE sessions SET status=status WHERE bot_id='source'", times=1)
    assert run(db, digest=digest)["profile_deleted"] is True
    assert len(calls) == 2
    assert advisory_locks(db) == 0


def test_rows_that_never_stop_changing_are_busy_not_partial(db, monkeypatch):
    digest = preview.preview_bot_purge(db, "source", delete_profile=True)["manifest_digest"]
    calls = _change_after_snapshot(
        db, monkeypatch, "UPDATE sessions SET status=status WHERE bot_id='source'", times=99)
    with pytest.raises(ex.PurgeLocked) as refused:
        run(db, digest=digest)
    assert refused.value.code == "busy" and len(calls) == ex.SNAPSHOT_ATTEMPTS
    assert_untouched(db)
    assert advisory_locks(db) == 0


@pytest.mark.parametrize("retarget", [False, True])
def test_schedule_saved_during_a_purge_waits_and_is_refused(db, monkeypatch, retarget):
    """No foreign key ties a job to its bot, so a late save would outlive the bot."""
    now = datetime.now(timezone.utc)
    timing = PromptTiming(kind="once", once_at=now + timedelta(days=1))
    with db.begin() as conn:
        conn.exec_driver_sql("DROP TABLE job_runs, scheduled_jobs")
    create_scheduler_tables(db)
    kept = create_schedule(db, timing=timing, now=now, bot_id="dash")
    errors, original = [], ex.delete_scoped_rows

    def save():
        try:
            if retarget:
                PromptManagement(db).update("owner", kept, {"expected_revision": 1, "bot_id": "source"}, ScheduleInput)
            else:
                create_schedule(db, timing=timing, now=now, bot_id="source")
        except Exception as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    worker = threading.Thread(target=save)

    def save_midway(conn, slug, tables):
        worker.start()
        worker.join(0.5)
        assert worker.is_alive()  # waiting for the purge, nothing saved
        return original(conn, slug, tables)

    monkeypatch.setattr(ex, "delete_scoped_rows", save_midway)
    assert run(db)["profile_deleted"] is True
    worker.join(10)
    assert [getattr(e, "status_code", e) for e in errors] == [422]
    with db.connect() as conn:
        assert conn.exec_driver_sql("SELECT bot_id FROM scheduled_jobs").scalars().all() == ["dash"]


def test_schedule_moves_to_a_live_bot_however_its_name_is_typed(db):
    now = datetime.now(timezone.utc)
    with db.begin() as conn:
        conn.exec_driver_sql("DROP TABLE job_runs, scheduled_jobs")
    create_scheduler_tables(db)
    moved = create_schedule(db, timing=PromptTiming(kind="once", once_at=now + timedelta(days=1)),
                            now=now, bot_id="dash")
    view = PromptManagement(db).update("owner", moved, {"expected_revision": 1, "bot_id": " SOURCE "}, ScheduleInput)
    assert view["bot_id"] == "source"


def test_run_recorded_after_the_snapshot_refuses_the_purge(db, monkeypatch):
    """A run that slipped in before the job row was locked is seen by its foreign key."""
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO scheduled_jobs VALUES ('j-late','source')")
    digest = preview.preview_bot_purge(db, "source", delete_profile=True)["manifest_digest"]

    class LateRun:
        """Fix the snapshot and commit a run before the guard locks the job row."""

        def __init__(self, conn, tables):
            self.conn, self.tables = conn, tables

        def guard(self, bots):
            with db.begin() as other:
                other.exec_driver_sql("INSERT INTO job_runs VALUES ('r-late','j-late','source','PENDING')")
            real(self.conn, self.tables).guard(bots)

    from llm_bawt.prompts import purge as prompt_purge
    real = prompt_purge.PromptPurgeGuard
    monkeypatch.setattr(prompt_purge, "PromptPurgeGuard", LateRun)
    with pytest.raises(ex.PurgeRefused):
        run(db, digest=digest)
    assert_untouched(db)
    assert count(db, "SELECT count(*) FROM job_runs WHERE id='r-late'") == 1


def test_concurrent_profile_writer_is_fenced_423_not_partial(db, monkeypatch):
    monkeypatch.setattr(ex, "LOCK_TIMEOUT", "200ms")
    digest = preview.preview_bot_purge(db, "source", delete_profile=True)["manifest_digest"]
    holder = db.connect()
    tx = holder.begin()
    holder.execute(text("UPDATE bot_profiles SET last_session_id=last_session_id WHERE slug='source'"))
    try:
        with pytest.raises(ex.PurgeLocked) as refused:
            run(db, digest=digest)
        assert refused.value.code == "busy"
    finally:
        tx.rollback()
        holder.close()
    assert_untouched(db)
    assert run(db, digest=digest)["profile_deleted"] is True


def test_snapshot_is_taken_after_locks(db):
    """A writer that commits while purge waits on the fence is seen, so the digest is stale."""
    digest = preview.preview_bot_purge(db, "source", delete_profile=True)["manifest_digest"]
    holder = db.connect()
    tx = holder.begin()
    holder.execute(text("SELECT pg_advisory_xact_lock(hashtext('bot-tags'), hashtext('source'))"))  # lock_bot
    holder.execute(text("INSERT INTO bot_profile_tags VALUES ('source','reviewer')"))
    errors = []

    def purge():
        try:
            run(db, digest=digest)
        except Exception as exc:  # noqa: BLE001 - asserted below
            errors.append(exc)

    worker = threading.Thread(target=purge)
    worker.start()
    worker.join(0.5)
    tx.commit()
    holder.close()
    worker.join(10)
    assert len(errors) == 1 and isinstance(errors[0], ex.PurgeStale)
    assert count(db, "SELECT count(*) FROM bot_profile_tags WHERE bot_slug='source'") == 3


def _throwaway_fixture(engine, *, age_hours: int, created_via: str | None = "test"):
    """TASK-3321: how the profile was made, its age, a spoken reply and a pending question."""
    with engine.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE bot_profiles ADD COLUMN created_at TIMESTAMPTZ NOT NULL DEFAULT now()")
        conn.exec_driver_sql("ALTER TABLE bot_profiles ADD COLUMN created_via VARCHAR(16)")
        conn.execute(text("UPDATE bot_profiles SET created_at = now() - make_interval(hours => :h), "
                          "created_via = :via"), {"h": age_hours, "via": created_via})
        conn.exec_driver_sql("CREATE TABLE response_audio (id TEXT PRIMARY KEY, bot_id TEXT NOT NULL)")
        conn.exec_driver_sql("INSERT INTO response_audio VALUES ('a1','source'),('a2','dash')")
        conn.exec_driver_sql("CREATE TABLE chat_pending_questions (id TEXT, bot_id TEXT)")
        conn.exec_driver_sql("INSERT INTO chat_pending_questions VALUES ('q1','source'),('q2','dash')")


@pytest.mark.parametrize("age_hours", [1, 5000])
def test_throwaway_delete_needs_no_preview_and_leaves_nothing(db, age_hours):
    """TASK-5144: a test bot of any age."""
    _throwaway_fixture(db, age_hours=age_hours)
    result = ex.execute_bot_purge(db, "source", manifest_digest=None, delete_profile=True, throwaway=True)
    assert result["throwaway"] is True and result["profile_deleted"] is True
    assert result["deleted_rows"]["response_audio"] == 1
    assert result["deleted_rows"]["chat_pending_questions"] == 1
    for table, column in (("bot_profiles", "slug"), ("messages", "bot_id"), ("sessions", "bot_id"),
                          ("response_audio", "bot_id"), ("chat_pending_questions", "bot_id")):
        assert count(db, f"SELECT count(*) FROM {table} WHERE {column}='source'") == 0
    # Another bot keeps everything.
    assert count(db, "SELECT count(*) FROM response_audio WHERE bot_id='dash'") == 1
    assert count(db, "SELECT count(*) FROM chat_pending_questions WHERE bot_id='dash'") == 1
    assert count(db, "SELECT count(*) FROM messages WHERE bot_id='dash'") == 1
    # TASK-3401: receipts and audit rows a previewed purge keeps go too.
    from llm_bawt.bot_reference_sweep import count_references
    with db.connect() as conn:
        assert count_references(conn, "source") == {}


def test_throwaway_sweep_reaches_a_new_bot_keyed_table_and_follows_foreign_keys(db):
    """A table nobody listed, a parent/child pair and typed actor columns (TASK-3401)."""
    _throwaway_fixture(db, age_hours=1)
    with db.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE zz_parent (id TEXT PRIMARY KEY, bot_id TEXT)")
        conn.exec_driver_sql("CREATE TABLE zz_child (id TEXT, parent_id TEXT REFERENCES zz_parent(id), "
                             "caller_bot_id TEXT)")
        conn.exec_driver_sql("CREATE TABLE zz_events (actor_type TEXT, actor_id TEXT)")
        conn.exec_driver_sql("CREATE TABLE zz_sched (id TEXT, bot_id TEXT, task_owner_bot_id TEXT)")
        conn.exec_driver_sql("INSERT INTO zz_sched VALUES ('s1','dash','source')")
        conn.exec_driver_sql("INSERT INTO zz_parent VALUES ('p1','source'),('p2','dash')")
        conn.exec_driver_sql("INSERT INTO zz_child VALUES ('c1','p1','source'),('c2','p2','dash')")
        conn.exec_driver_sql("INSERT INTO zz_events VALUES ('bot','source'),('user','source'),('bot','dash')")
    ex.execute_bot_purge(db, "source", manifest_digest=None, delete_profile=True, throwaway=True)
    assert count(db, "SELECT count(*) FROM zz_parent") == 1
    assert count(db, "SELECT count(*) FROM zz_child") == 1
    # A user who happens to share the slug keeps their rows.
    assert count(db, "SELECT count(*) FROM zz_events WHERE actor_id='source'") == 1
    # Another bot's schedule only forgets the deleted task owner.
    assert count(db, "SELECT count(*) FROM zz_sched WHERE bot_id='dash' AND task_owner_bot_id IS NULL") == 1


def test_throwaway_rolls_back_when_another_bot_row_holds_the_bot(db):
    _throwaway_fixture(db, age_hours=1)
    with db.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE zz_parent (id TEXT PRIMARY KEY, bot_id TEXT)")
        conn.exec_driver_sql("CREATE TABLE zz_child (id TEXT, parent_id TEXT REFERENCES zz_parent(id), bot_id TEXT)")
        conn.exec_driver_sql("INSERT INTO zz_parent VALUES ('p1','source')")
        conn.exec_driver_sql("INSERT INTO zz_child VALUES ('c1','p1','dash')")
    with pytest.raises(ex.PurgeRefused):
        ex.execute_bot_purge(db, "source", manifest_digest=None, delete_profile=True, throwaway=True)
    assert count(db, "SELECT count(*) FROM bot_profiles WHERE slug='source'") == 1
    assert count(db, "SELECT count(*) FROM zz_parent") == 1


def test_digest_purge_still_keeps_receipts(db):
    _throwaway_fixture(db, age_hours=500)
    run(db)
    assert count(db, "SELECT count(*) FROM inter_bot_deliveries WHERE target_bot_id='source'") == 1


def test_digest_purge_also_takes_response_audio(db):
    _throwaway_fixture(db, age_hours=500)
    result = run(db)
    assert result["deleted_rows"]["response_audio"] == 1
    assert count(db, "SELECT count(*) FROM response_audio WHERE bot_id='dash'") == 1


@pytest.mark.parametrize("age_hours", [1, 5000])
@pytest.mark.parametrize("created_via", ["bot", "user", "api", None])
def test_throwaway_refuses_a_bot_not_made_as_a_test_bot(db, created_via, age_hours):
    """TASK-5144: 'bot' is a real bot an agent made for a person. Refused before any lock, even while busy."""
    _throwaway_fixture(db, age_hours=age_hours, created_via=created_via)
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO turn_logs (id, bot_id, status) VALUES ('t-busy','source','running')")
    with pytest.raises(ex.NotThrowaway):
        ex.execute_bot_purge(db, "source", manifest_digest=None, delete_profile=True, throwaway=True)
    assert_untouched(db)
    assert count(db, "SELECT count(*) FROM response_audio WHERE bot_id='source'") == 1


def test_a_slug_taken_by_a_real_bot_while_waiting_is_refused_under_lock(db, monkeypatch):
    """The early check saw a test bot; by the time the locks are held the slug is someone's bot."""
    _throwaway_fixture(db, age_hours=1)
    check, seen = ex.made_as_test_bot, []

    def then_replaced(conn, slug):
        seen.append(check(conn, slug))
        if len(seen) == 1:
            with db.begin() as other:
                other.exec_driver_sql("UPDATE bot_profiles SET created_via = 'user' WHERE slug='source'")
        return seen[-1]

    monkeypatch.setattr(ex, "made_as_test_bot", then_replaced)
    with pytest.raises(ex.NotThrowaway):
        ex.execute_bot_purge(db, "source", manifest_digest=None, delete_profile=True, throwaway=True)
    assert seen == [True, False]
    assert_untouched(db)


def test_throwaway_of_a_missing_bot_is_not_found(db):
    _throwaway_fixture(db, age_hours=1)
    with pytest.raises(ex.PurgeRefused) as refused:
        ex.execute_bot_purge(db, "no-such-bot", manifest_digest=None, delete_profile=True, throwaway=True)
    assert refused.value.code == "not_found"


def test_profileless_bot_with_empty_storage_purges_and_drops_partitions(db):
    """TASK-3327: a deleted test bot that never got a message is not 'protected'."""
    _provenance_and_partitions(db)
    with db.begin() as conn:
        conn.exec_driver_sql("DELETE FROM messages WHERE bot_id='source'")
        conn.exec_driver_sql("DELETE FROM forgotten_messages WHERE bot_id='source'")
        conn.exec_driver_sql("DELETE FROM bot_profiles WHERE slug='source'")
        # No owner evidence left (as for a deleted test bot that never ran).
        for table, column in (("sessions", "bot_id"), ("runtime_settings", "scope_id"),
                              ("bot_profile_tags", "bot_slug"),
                              ("entity_profiles", "entity_id")):
            conn.exec_driver_sql(f"DELETE FROM {table} WHERE {column}='source'")
    manifest = preview.preview_bot_purge(db, "source", delete_profile=False)
    # Ownership of the (empty) storage is unproven: this used to refuse as "protected".
    assert {r["key"]: r["disposition"] for r in manifest["inventory"]}["messages"] == "unknown"
    result = run(db, delete_profile=False, digest=manifest["manifest_digest"])
    assert set(result["dropped_partitions"]) == {"messages_p_source", "forgotten_messages_p_source"}
    assert regclass(db, "messages_p_source") is None
    assert count(db, "SELECT count(*) FROM messages WHERE bot_id='dash'") == 1


def test_empty_storage_shared_with_a_live_bot_is_never_dropped(db):
    """TASK-3327: 'a-b' and live 'ab' share storage 'ab'; purging absent 'a-b' keeps it."""
    with db.begin() as conn:
        conn.exec_driver_sql("INSERT INTO bot_profiles VALUES ('ab', NULL)")
        for parent in ("messages", "forgotten_messages"):
            conn.exec_driver_sql(f"CREATE TABLE {parent}_p_ab (id TEXT)")
    assert ex.drop_empty_partitions(db, "a-b") == []
    assert regclass(db, "messages_p_ab") is not None
    with pytest.raises(ex.PurgeLocked) as refused:
        run(db, delete_profile=False, slug="a-b")
    assert refused.value.code == "protected"
    assert regclass(db, "messages_p_ab") is not None
