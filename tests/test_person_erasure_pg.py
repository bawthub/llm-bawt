"""Deleting a person, on the real schema in a disposable database (TASK-4766)."""
from __future__ import annotations

import pytest
from sqlalchemy import text

from tests.full_store_fixture import full_store_db  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration

ALEX, SAM = "alex", "sam"
KEY = {ALEX: "1", SAM: "2"}  # ids of records that stay
SECRET = "words a person typed"


class Media:
    """The media store's contract: the file first, then its row."""

    def __init__(self, engine, fail=False):
        self.engine, self.fail, self.deleted = engine, fail, []

    def delete(self, asset_id):
        if self.fail:
            raise OSError("storage is down")
        self.deleted.append(asset_id)
        with self.engine.begin() as conn:
            conn.execute(text("DELETE FROM media_assets WHERE id = :i"), {"i": asset_id})


@pytest.fixture
def store(full_store_db):  # noqa: F811
    from llm_bawt.schema_bootstrap import bootstrap_full_store

    config, engine = full_store_db
    bootstrap_full_store(config, engine)
    return engine


def add(conn, table, **given):
    """Insert a row, filling every other required column with a value of its type."""
    columns = conn.execute(text(
        "SELECT column_name, data_type, udt_name, column_default, is_identity FROM information_schema.columns "
        "WHERE table_schema = current_schema() AND table_name = :t AND is_nullable = 'NO'"), {"t": table}).all()
    row = dict(given)
    for name, kind, udt, default, identity in columns:
        if name in row or default is not None or identity == "YES":
            continue
        if kind in ("integer", "bigint", "smallint", "numeric", "double precision", "real"):
            row[name] = 1
        elif kind == "boolean":
            row[name] = False
        elif kind.startswith("timestamp"):
            row[name] = "2026-01-01T00:00:00"
        elif kind in ("json", "jsonb"):
            row[name] = "{}"
        elif kind == "USER-DEFINED":
            row[name] = conn.execute(text(f"SELECT (enum_range(NULL::{udt}))[1]::text")).scalar_one()
        else:
            row[name] = f"{name}-{sum(map(ord, str(sorted(given.items()))))}"[:20]
    names = ", ".join(f'"{n}"' for n in row)
    conn.execute(text(f'INSERT INTO "{table}" ({names}) VALUES ({", ".join(":" + n for n in row)})'), row)


def seed(engine):
    from llm_bawt.memory.postgresql import partition_name

    with engine.begin() as conn:
        for parent in ("messages", "forgotten_messages"):
            conn.execute(text(f'CREATE TABLE IF NOT EXISTS "{partition_name(parent, "nova")}" PARTITION OF {parent} '
                              "FOR VALUES IN ('nova')"))
        user_type = conn.execute(text(
            "SELECT e FROM unnest(enum_range(NULL::entitytype)::text[]) e WHERE lower(e) = 'user' LIMIT 1")).scalar_one()
        for who in (ALEX, SAM):
            add(conn, "sessions", id=f"s-{who}", bot_id="nova", user_id=who, status="active")
            add(conn, "messages", bot_id="nova", id=f"m-{who}", role="assistant", content=SECRET, timestamp=1,
                session_id=f"s-{who}")
            add(conn, "messages", bot_id="nova", id=f"u-{who}", role="user", content=SECRET, timestamp=1,
                author_entity_type="user", author_entity_id=who)
            add(conn, "turn_logs", id=f"t-{who}", bot_id="nova", user_id=who, status="ok", ended_at="2026-01-01")
            add(conn, "turn_egress_requests", turn_id=f"t-{who}", request_id=f"r-{who}")
            add(conn, "tool_call_records", turn_id=f"t-{who}", tool_name="x")  # no user_id of its own
            add(conn, "entity_profiles", entity_type=user_type, entity_id=who)
            add(conn, "runtime_settings", scope_type="user", scope_id=who, key="k", value_json="1")
            add(conn, "companion_moments", id=f"c-{who}", user_id=who, bot_id="nova")
            add(conn, "scheduled_jobs", id=f"j-{who}", bot_id="nova")
            add(conn, "prompt_schedules", job_id=f"j-{who}", owner_user_id=who, lifecycle="active",
                missed_policy="skip", misfire_grace_seconds=60)
            add(conn, "job_runs", id=f"jr-{who}", job_id=f"j-{who}", bot_id="nova")
            add(conn, "prompt_occurrences", run_id=f"jr-{who}", job_id=f"j-{who}", kind="manual",
                state="succeeded")
            add(conn, "media_assets", id=f"a-{who}", source="chat_upload", sha256=f"sha-{who}", owner_user_id=who)
            add(conn, "playground_artifacts", id=f"p-{who}", user_id=who, sender_bot_id="nova",
                blob_key=f"playground/{who}")
            add(conn, "tool_approval_requests", id=f"ar-{KEY[who]}", user_id=who, resolved_by=who, status="approved",
                tool_arguments_json=SECRET, subject=SECRET, prompt=SECRET, resolution_message=SECRET,
                session_key=f"nova:{who}", grant_key=SECRET, result_json=SECRET, caller_context_json=SECRET)
            add(conn, "ops_jobs", id=f"o-{KEY[who]}", caller_user_id=who, caller_actor=f"user:{who}", state="succeeded",
                args_json=SECRET, display_args_json=SECRET, output_tail=SECRET, idempotency_key=f"k-{who}")
            add(conn, "system_events", event_key=f"e-{who}", actor_type="user", actor_id=who, summary=SECRET,
                visibility="audit_only", tone="info")


def ids(engine, table, column="id"):
    with engine.connect() as conn:
        return sorted(conn.execute(text(f'SELECT "{column}" FROM "{table}"')).scalars())


def test_every_column_that_can_name_a_person_has_a_rule(store):
    from llm_bawt.bot_reference_sweep import schema_columns
    from llm_bawt.person_erasure.rules import KEPT, LINKED, unclassified

    with store.connect() as conn:
        schema = schema_columns(conn)
    missing = unclassified(schema)
    assert not missing, " ".join(missing)
    # A misspelt table or column would silently keep the person's data.
    assert [r.table for r in (*KEPT, *LINKED) if r.table not in schema] == []
    assert [f"{r.table}.{c}" for r in KEPT for c in r.changes if c not in schema[r.table]] == []


def test_deletes_one_persons_data_and_nobody_elses(store):
    from llm_bawt.person_erasure import erase_person
    from llm_bawt.person_erasure.erase import remaining

    seed(store)
    media = Media(store)
    erase_person(store, ALEX, media=media)

    assert remaining(store, ALEX) == {}
    assert media.deleted == ["a-alex"]
    assert ids(store, "messages") == ["m-sam", "u-sam"]
    for table, column, left in (
        ("sessions", "id", "s-sam"), ("turn_logs", "id", "t-sam"), ("turn_egress_requests", "turn_id", "t-sam"),
        ("tool_call_records", "turn_id", "t-sam"),
        ("runtime_settings", "scope_id", SAM), ("companion_moments", "id", "c-sam"),
        ("scheduled_jobs", "id", "j-sam"), ("prompt_schedules", "job_id", "j-sam"), ("job_runs", "id", "jr-sam"),
        ("prompt_occurrences", "run_id", "jr-sam"), ("media_assets", "id", "a-sam"),
        ("playground_artifacts", "id", "p-sam"),
    ):
        assert ids(store, table, column) == [left], table
    profiles = ids(store, "entity_profiles", "entity_id")
    assert ALEX not in profiles and SAM in profiles
    assert ids(store, "playground_retired_blobs", "blob_key") == ["playground/alex"]


def test_kept_records_lose_the_name_and_everything_typed(store):
    from llm_bawt.person_erasure import erase_person

    seed(store)
    erase_person(store, ALEX, media=Media(store))
    with store.connect() as conn:
        for table in ("tool_approval_requests", "ops_jobs", "system_events"):
            rows = conn.execute(text(f"SELECT to_jsonb(x)::text FROM {table} x")).scalars().all()
            gone = [r for r in rows if "deleted-user" in r]
            other = [r for r in rows if SAM in r and SECRET in r]
            assert len(gone) == len(other) == 1, table
            assert ALEX not in "".join(rows) and SECRET not in gone[0], table


@pytest.mark.parametrize(("stored", "left"), [
    ("alex", "deleted-user"), ("user:alex", "deleted-user"), ("alex:outside:fix", "deleted-user"),
    ("alex (asked in chat)", "deleted-user"), ("bot:alex", "bot:alex"), ("alexa", "alexa"), ("al", "al"),
    ("sam-alex", "sam-alex"), (None, None),
])
def test_an_audit_name_goes_in_every_form_it_is_stored(store, stored, left):
    from llm_bawt.person_erasure import erase_person

    with store.begin() as conn:
        add(conn, "ops_operation_revisions", actor=stored or "", snapshot_json='{"updated_by": "alex", "x": "alexa"}')
        add(conn, "skill_assignments", updated_by=stored, scope_type="bot", scope_id="nova", skill_ref="x", mode="injected")
    erase_person(store, ALEX, media=Media(store))
    with store.connect() as conn:
        assert conn.execute(text("SELECT updated_by FROM skill_assignments WHERE updated_by IS NOT DISTINCT FROM :l"),
                            {"l": left}).first() == (left,)
        assert conn.execute(text("SELECT actor, snapshot_json FROM ops_operation_revisions WHERE snapshot_json LIKE "
                                 "'%alexa%'")).one() == (left or "", '{"updated_by": "deleted-user", "x": "alexa"}')


@pytest.mark.parametrize("busy", ["turn", "job"])
def test_refuses_with_nothing_deleted_while_something_runs_for_them(store, busy):
    from llm_bawt.person_erasure import ErasureRefused, erase_person

    seed(store)
    with store.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET ended_at = NULL, status = 'streaming' WHERE id = 't-alex'"
                          if busy == "turn" else "UPDATE ops_jobs SET state = 'running' WHERE id = 'o-1'"))
    with pytest.raises(ErasureRefused):
        erase_person(store, ALEX, media=Media(store))
    assert ids(store, "messages") == ["m-alex", "m-sam", "u-alex", "u-sam"]


def test_a_storage_failure_is_reported_and_the_next_try_finishes(store):
    from llm_bawt.person_erasure import ErasureIncomplete, erase_person
    from llm_bawt.person_erasure.erase import remaining

    seed(store)
    with pytest.raises(ErasureIncomplete):
        erase_person(store, ALEX, media=Media(store, fail=True))
    assert remaining(store, ALEX) == {"media_assets": 1}
    erase_person(store, ALEX, media=Media(store))
    assert remaining(store, ALEX) == {}


def test_an_open_approval_is_cancelled_so_it_can_never_run(store):
    from llm_bawt.person_erasure import erase_person

    seed(store)
    with store.begin() as conn:
        conn.execute(text("UPDATE tool_approval_requests SET status = 'pending'"))
    erase_person(store, ALEX, media=Media(store))
    with store.connect() as conn:
        assert conn.execute(text("SELECT id, status FROM tool_approval_requests ORDER BY id")).all() == [
            ("ar-1", "cancelled"), ("ar-2", "pending")]
