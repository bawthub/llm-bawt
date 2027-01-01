"""Deleting a person, on the real schema in a disposable database (TASK-4766)."""
from __future__ import annotations

import json

import fakeredis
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

    def delete_unless_shared(self, asset_id, *, days):
        if self.fail:
            raise OSError("storage is down")
        self.deleted.append(asset_id)
        with self.engine.begin() as conn:
            conn.execute(text("DELETE FROM media_assets WHERE id = :i"), {"i": asset_id})


class Studio:
    def __init__(self):
        self.deleted = []

    def delete(self, path):
        self.deleted.append(path)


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
            add(conn, "sessions", id=f"s-{who}", bot_id="nova", user_id=who, status="active", session_metadata=json.dumps(
                {"agent_session_keys": {"claude_code": chat_id(who, 1), "codex": chat_id(who, 2)},
                 "agent_session_released": {"key": chat_id(who, 3)},
                 "agent_session_keys_before": [chat_id(who, 4)]}))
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


def chat_id(who, number):
    return f"{number:08d}-0000-4000-8000-{KEY[who]:>012}"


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
    erase_person(store, ALEX, studio=Studio(), media=media)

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
    erase_person(store, ALEX, studio=Studio(), media=Media(store))
    with store.connect() as conn:
        for table in ("tool_approval_requests", "ops_jobs", "system_events"):
            rows = conn.execute(text(f"SELECT to_jsonb(x)::text FROM {table} x")).scalars().all()
            gone = [r for r in rows if "deleted-user" in r]
            other = [r for r in rows if SAM in r and SECRET in r]
            assert len(gone) == len(other) == 1, table
            assert ALEX not in "".join(rows) and SECRET not in gone[0], table


@pytest.mark.parametrize(("stored", "left"), [
    ("alex", "deleted-user"), ("user:alex", "deleted-user"), ("alex:outside:fix", "deleted-user"),
    ("alex (asked in chat)", "deleted-user"), ("nova:alex-request", "deleted-user"),
    ("nova:cutover (Alex authorized it)", "deleted-user"), ("nova, for alex.", "deleted-user"),
    ("bot:alex", "bot:alex"), ("alexa", "alexa"), ("al", "al"), ("sam-alex", "sam-alex"), ("alex-b", "alex-b"),
    ("alex@example.com", "alex@example.com"), ("alex.b", "alex.b"), (None, None),
])
def test_an_audit_name_goes_in_every_form_it_is_stored(store, stored, left):
    from llm_bawt.person_erasure import erase_person

    with store.begin() as conn:
        add(conn, "ops_operation_revisions", operation_slug="theirs", actor=stored or "", snapshot_json='{"updated_by": "alex", "x": "alexa"}')
        add(conn, "skill_assignments", updated_by=stored, scope_type="bot", scope_id="nova", skill_ref="x", mode="injected")
    erase_person(store, ALEX, studio=Studio(), media=Media(store))
    with store.connect() as conn:
        assert conn.execute(text("SELECT updated_by FROM skill_assignments WHERE updated_by IS NOT DISTINCT FROM :l"),
                            {"l": left}).first() == (left,)
        # Somebody else's change only loses the name; their own goes blank.
        kept = "{}" if left == "deleted-user" else '{"updated_by": "deleted-user", "x": "alexa"}'
        assert conn.execute(text("SELECT actor, snapshot_json FROM ops_operation_revisions WHERE operation_slug = 'theirs'"
                                 )).one() == (left or "", kept)


def test_an_id_with_punctuation_is_matched_as_written(store):
    from llm_bawt.person_erasure import erase_person

    with store.begin() as conn:
        for number, name in enumerate(("user:a.b+c", "user:aXb+c")):
            add(conn, "skill_assignments", updated_by=name, scope_type="bot", scope_id=f"n{number}", skill_ref="x",
                mode="injected")
    erase_person(store, "a.b+c", studio=Studio(), media=Media(store))
    assert {"deleted-user", "user:aXb+c"} <= set(ids(store, "skill_assignments", "updated_by"))


def test_what_they_typed_goes_from_the_history_but_not_what_is_in_use(store):
    from llm_bawt.person_erasure import erase_person

    with store.begin() as conn:
        for who in (ALEX, SAM):
            add(conn, "prompt_templates", key=f"k.{who}", body=f"in use, {who}'s", updated_by=who)
            add(conn, "prompt_template_versions", key=f"k.{who}", body=SECRET, created_by=who, change_note=SECRET)
            add(conn, "bot_profile_changes", changed_by=who, changes=json.dumps({"system_prompt": SECRET}),
                change_note=SECRET)
            add(conn, "ops_host_access", label=f"{who}'s laptop", created_by=who, host=f"host-{KEY[who]}")
            # What a bot learned about them, kept like a prompt and written by the bot.
            for table in ("prompt_templates", "prompt_template_versions"):
                add(conn, table, key=f"guidance.preferences.{who}", body=SECRET)
    erase_person(store, ALEX, studio=Studio(), media=Media(store))
    with store.connect() as conn:
        def rows(sql):
            return conn.execute(text(sql)).all()

        assert rows("SELECT body, updated_by FROM prompt_templates WHERE key = 'k.alex'") == [
            ("in use, alex's", "deleted-user")]
        assert rows("SELECT body, change_note FROM prompt_template_versions WHERE key LIKE 'k.%' ORDER BY key") == [
            ("", None), (SECRET, SECRET)]
        assert rows("SELECT changes::text, change_note FROM bot_profile_changes WHERE changed_by = 'deleted-user'") == [
            ("{}", None)]
        assert rows("SELECT count(*) FROM bot_profile_changes WHERE changes::text LIKE '%typed%'") == [(1,)]
        assert [label.split()[0] for (label,) in rows("SELECT label FROM ops_host_access ORDER BY host")] == [
            "deleted-user", "sam's"]
        for table in ("prompt_templates", "prompt_template_versions"):
            assert rows(f"SELECT DISTINCT key FROM {table} WHERE key LIKE 'guidance.preferences.%'") == [
                ("guidance.preferences.sam",)]


@pytest.mark.parametrize("busy", ["turn", "job"])
def test_refuses_with_nothing_deleted_while_something_runs_for_them(store, busy):
    from llm_bawt.person_erasure import ErasureRefused, erase_person

    seed(store)
    with store.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET ended_at = NULL, status = 'streaming' WHERE id = 't-alex'"
                          if busy == "turn" else "UPDATE ops_jobs SET state = 'running' WHERE id = 'o-1'"))
    with pytest.raises(ErasureRefused):
        erase_person(store, ALEX, studio=Studio(), media=Media(store))
    assert ids(store, "messages") == ["m-alex", "m-sam", "u-alex", "u-sam"]


def test_a_storage_failure_is_reported_and_the_next_try_finishes(store):
    from llm_bawt.person_erasure import ErasureIncomplete, erase_person
    from llm_bawt.person_erasure.erase import remaining

    seed(store)
    with pytest.raises(ErasureIncomplete):
        erase_person(store, ALEX, studio=Studio(), media=Media(store, fail=True))
    assert remaining(store, ALEX) == {"media_assets": 1}
    erase_person(store, ALEX, studio=Studio(), media=Media(store))
    assert remaining(store, ALEX) == {}


def test_an_open_approval_is_cancelled_so_it_can_never_run(store):
    from llm_bawt.person_erasure import erase_person

    seed(store)
    with store.begin() as conn:
        conn.execute(text("UPDATE tool_approval_requests SET status = 'pending'"))
    erase_person(store, ALEX, studio=Studio(), media=Media(store))
    with store.connect() as conn:
        assert conn.execute(text("SELECT id, status FROM tool_approval_requests ORDER BY id")).all() == [
            ("ar-1", "cancelled"), ("ar-2", "pending")]


class Results:
    """The stored tool results."""

    def __init__(self, fail=False):
        self.fail, self.deleted = fail, []

    def delete(self, key):
        if self.fail:
            raise OSError("storage is down")
        self.deleted.append(key)


def test_a_stored_tool_result_is_found_again_until_its_file_is_gone(store, monkeypatch):
    from llm_bawt.person_erasure import ErasureIncomplete, erase_person
    from llm_bawt.person_erasure.erase import remaining
    from llm_bawt.sessions import tool_call_store

    seed(store)
    with store.begin() as conn:
        for turn, key in (("t-alex", "only-alex"), ("t-alex", "both"), ("t-sam", "both")):
            add(conn, "tool_call_records", turn_id=turn, tool_name="x", result_blob_key=key)  # no user_id
    for backend in (Results(fail=True), None):
        monkeypatch.setattr(tool_call_store, "_get_tool_blob_backend", lambda backend=backend: backend)
        with pytest.raises(ErasureIncomplete):
            erase_person(store, ALEX, studio=Studio(), media=Media(store))
        assert remaining(store, ALEX)["tool_call_records"] >= 1
    results = Results()
    monkeypatch.setattr(tool_call_store, "_get_tool_blob_backend", lambda: results)
    erase_person(store, ALEX, studio=Studio(), media=Media(store))
    assert results.deleted == ["only-alex"]  # Sam's call needs the other
    assert remaining(store, ALEX) == {}
    assert set(ids(store, "tool_call_records", "turn_id")) == {"t-sam"}


MARK = "person:salt:hash"


def deleted_by_bridges(redis, *harnesses):
    for harness in harnesses:
        redis.sadd(f"agent:chats:deleted:{harness}", MARK, *(chat_id(ALEX, n) for n in (1, 2, 3, 4)))


@pytest.fixture(autouse=True)
def same_mark(monkeypatch):
    monkeypatch.setattr("llm_bawt.person_erasure.traces.person_mark", lambda person: MARK)


def live_redis(answered=("claude-code", "codex")):
    redis = fakeredis.FakeRedis(decode_responses=True)
    for harness in ("claude-code", "codex", "local"):
        redis.set(f"agent:mansion:versions:{harness}", "{}")
    deleted_by_bridges(redis, *answered)
    for who in (ALEX, SAM):
        for stream in (f"events:nova:{who}", f"events:system:{who}"):
            redis.xadd(stream, {"payload": SECRET})
    redis.set("agent:house:elm:lease:claude-code", "1")
    return redis


def test_bridges_are_told_which_transcripts_to_delete_and_live_streams_go(store):
    from agent_bridge.houses import commands_stream
    from llm_bawt.person_erasure import erase_person

    seed(store)
    redis = live_redis()
    erase_person(store, ALEX, studio=Studio(), media=Media(store), redis=redis)
    assert redis.smembers("agent:chats:gone") == {MARK, *(chat_id(ALEX, n) for n in (1, 2, 3, 4))}
    assert [fields["action"] for _, fields in redis.xrange(commands_stream(""))] == ["chats.gone"]
    assert not [key for key in redis.keys() if ALEX in key]
    assert redis.exists("events:nova:sam")


@pytest.mark.parametrize(("off", "named"), [("claude-code", "Claude Code"), ("codex", "Codex")])
def test_it_is_not_finished_until_the_bridge_says_the_transcripts_are_gone(store, monkeypatch, off, named):
    from llm_bawt.person_erasure import ErasureIncomplete, erase_person, traces

    monkeypatch.setattr(traces, "WAIT_SECONDS", 0)
    seed(store)
    redis = live_redis({"claude-code", "codex"} - {off})
    for _ in range(2):  # the second try finds no rows, only the parked ids
        with pytest.raises(ErasureIncomplete, match=f"The {named} bridge"):
            erase_person(store, ALEX, studio=Studio(), media=Media(store), redis=redis)
    deleted_by_bridges(redis, off)
    erase_person(store, ALEX, studio=Studio(), media=Media(store), redis=redis)
    assert not [key for key in redis.keys() if ALEX in key]


@pytest.mark.parametrize("saved", [{"agent_session_keys": {"codex": chat_id(ALEX, 1)}}, {}], ids=["only Codex chats", "no saved chat"])
def test_the_workspace_is_always_asked_for_their_homes(store, monkeypatch, saved):
    from llm_bawt.person_erasure import ErasureIncomplete, erase_person, traces

    monkeypatch.setattr(traces, "WAIT_SECONDS", 0)
    seed(store)
    with store.begin() as conn:
        conn.execute(text("UPDATE sessions SET session_metadata = :m WHERE user_id = :u"),
                     {"m": json.dumps(saved), "u": ALEX})
    redis = live_redis(["codex"])
    with pytest.raises(ErasureIncomplete, match="The Claude Code bridge"):
        erase_person(store, ALEX, studio=Studio(), media=Media(store), redis=redis)
    assert MARK in redis.smembers("agent:chats:gone")
    deleted_by_bridges(redis, "claude-code")
    erase_person(store, ALEX, studio=Studio(), media=Media(store), redis=redis)
    assert not [key for key in redis.keys() if ALEX in key]


def test_no_mark_is_left_for_a_workspace_that_was_never_there(store):
    from llm_bawt.person_erasure import erase_person

    seed(store)
    with store.begin() as conn:
        conn.execute(text("UPDATE sessions SET session_metadata = '{}' WHERE user_id = :u"), {"u": ALEX})
    redis = live_redis([])
    redis.delete("agent:mansion:versions:claude-code")
    erase_person(store, ALEX, studio=Studio(), media=Media(store), redis=redis)
    assert not redis.exists("agent:chats:gone")


def test_their_words_go_from_the_streams_to_and_from_the_bridges(store):
    from agent_bridge.houses import commands_stream
    from llm_bawt.person_erasure import erase_person

    seed(store)
    redis = live_redis()
    with store.begin() as conn:
        for who in (ALEX, SAM):
            conn.execute(text("UPDATE turn_logs SET agent_request_id = :r, created_at = now() WHERE user_id = :u"),
                         {"r": f"run-{KEY[who]}", "u": who})
            redis.xadd(f"agent:run:run-{KEY[who]}", {"payload": SECRET})
            for stream in (commands_stream(""), commands_stream("elm")):
                redis.xadd(stream, {"action": "send", "session_key": f"nova:{who}", "message": f"{SECRET} {who}"})
                redis.xadd(stream, {"action": "send", "session_key": "nova", "user_id": who, "message": who})
                redis.xadd(stream, {"action": "rpc", "params": json.dumps({"sessionKey": f"nova:{who}", "text": who})})
    erase_person(store, ALEX, studio=Studio(), media=Media(store), redis=redis)
    assert not redis.exists("agent:run:run-1") and redis.exists("agent:run:run-2")
    for stream in (commands_stream(""), commands_stream("elm")):
        left = [fields for _, fields in redis.xrange(stream) if fields["action"] != "chats.gone"]
        assert len(left) == 3 and ALEX not in json.dumps(left), stream


def test_transcripts_are_still_found_when_the_first_try_stops_after_the_rows_are_gone(store):
    from llm_bawt.person_erasure import ErasureIncomplete, erase_person

    seed(store)
    redis = live_redis()
    with pytest.raises(ErasureIncomplete):
        erase_person(store, ALEX, studio=Studio(), media=Media(store, fail=True), redis=redis)
    assert not redis.exists("agent:chats:gone")
    erase_person(store, ALEX, studio=Studio(), media=Media(store), redis=redis)
    assert redis.scard("agent:chats:gone") == 5


def test_nothing_is_deleted_when_redis_cannot_take_the_list(store, monkeypatch):
    from redis.exceptions import ConnectionError as RedisDown

    from llm_bawt.person_erasure import ErasureRefused, erase_person, traces

    def down(*_):
        raise RedisDown

    seed(store)
    monkeypatch.setattr(traces, "park", down)
    with pytest.raises(ErasureRefused):
        erase_person(store, ALEX, studio=Studio(), media=Media(store), redis=live_redis())
    assert ids(store, "sessions") == ["s-alex", "s-sam"]


def test_a_file_somebody_else_or_a_task_shows_stays_without_the_name(store):
    """Identical uploads are one file, owned by whoever sent it first."""
    from llm_bawt.person_erasure import erase_person

    seed(store)
    shown = {n: f"ma_{n:026d}" for n in range(1, 7)}
    with store.begin() as conn:
        for asset in shown.values():
            add(conn, "media_assets", id=asset, sha256=asset, owner_user_id=ALEX, source="chat_upload")
        for who, asset in ((SAM, shown[1]), (ALEX, shown[3])):
            conn.execute(text("UPDATE messages SET attachments = CAST(:a AS jsonb) WHERE id = :i"),
                         {"a": json.dumps([{"asset_id": asset}]), "i": f"m-{who}"})
        # Anything else that is left counts too, but not a log nobody is shown.
        add(conn, "runtime_settings", scope_type="user", scope_id=SAM, key="wall", value_json=f'"/v1/media/{shown[5]}"')
        conn.execute(text("UPDATE turn_egress_requests SET model = :a WHERE turn_id = 't-sam'"), {"a": shown[6]})
        # Sam's Studio entry goes with its asset, so the asset has to stay.
        add(conn, "media_generations", id="g-sam", owner_user_id=SAM, asset_id=shown[2], status="completed")
        add(conn, "media_generations", id="g-old", owner_user_id=SAM, file_path="both.mp4", status="completed")
        add(conn, "media_generations", id="g-alex", owner_user_id=ALEX, file_path="both.mp4",
            thumbnail_path="only-alex.jpg", status="completed")
    media, studio = Media(store), Studio()
    erase_person(store, ALEX, keep=frozenset({shown[4]}), media=media, studio=studio)
    assert sorted(media.deleted) == sorted(["a-alex", shown[3], shown[6]])
    assert studio.deleted == ["only-alex.jpg"]
    assert ids(store, "media_generations") == ["g-old", "g-sam"]
    with store.connect() as conn:
        assert conn.execute(text("SELECT id, owner_user_id FROM media_assets WHERE id LIKE 'ma_0%' ORDER BY id")).all() == [
            (shown[n], "deleted-user") for n in (1, 2, 4, 5)]


@pytest.fixture
def files(store, full_store_db, tmp_path):  # noqa: F811
    """The real media store, holding one file of Alex's."""
    from llm_bawt.media.assets import MediaAssetStore
    from llm_bawt.media.object_store import FsBlobBackend
    from llm_bawt.media.store import MediaStore

    seed(store)
    with store.begin() as conn:
        conn.execute(text("DELETE FROM media_assets WHERE id = 'a-alex'"))
    return MediaStore(tmp_path, db=MediaAssetStore(full_store_db[0]), backend=FsBlobBackend(tmp_path))


def send(files, who):
    return files.upload(b"the same bytes", "application/pdf", "chat_upload", who)


@pytest.mark.parametrize("when", ["before the scan", "after the scan", "after the names are off"])
def test_a_file_somebody_else_just_uploaded_again_stays(store, files, monkeypatch, when):
    """Their message isn't sent yet, so nothing names the file."""
    from llm_bawt.media import references
    from llm_bawt.person_erasure import erase, erase_person

    theirs = send(files, ALEX).id
    sent = []

    def after(real):
        def wrapped(*args, **kwargs):
            found = real(*args, **kwargs)
            if not sent:
                sent.append(send(files, SAM).id)
            return found
        return wrapped

    if when == "before the scan":
        sent.append(send(files, SAM).id)
    elif when == "after the scan":
        monkeypatch.setattr(references, "collect_local_references", after(references.collect_local_references))
    else:
        monkeypatch.setattr(erase, "_files_to_delete", after(erase._files_to_delete))
    erase_person(store, ALEX, media=files, studio=Studio())
    assert sent == [theirs]
    assert files.read_variant(theirs, "original")[0] == b"the same bytes"
    assert files.stat(theirs).owner_user_id == "deleted-user"


@pytest.mark.parametrize("table, kind, stays", [
    ("playground_artifacts", "html", True), ("playground_versions", "markdown", True), ("playground_artifacts", "image", False)])
def test_a_file_shown_by_a_page_in_somebody_elses_playground_stays(store, files, table, kind, stays):
    """A page sent as a file keeps its text in the blob store, not in a column."""
    from llm_bawt.person_erasure import erase_person

    asset = send(files, ALEX).id
    files.backend.put("playground/page", f'<img src="/api/chat/uploads/{asset}">'.encode(), "text/html")
    row = {"playground_artifacts": {"id": "p-page", "user_id": SAM, "sender_bot_id": "nova"},
           "playground_versions": {"artifact_id": "p-sam", "revision": 1}}[table]
    with store.begin() as conn:
        add(conn, table, **row, kind=kind, blob_key="playground/page")
    erase_person(store, ALEX, media=files, studio=Studio())
    assert (files.stat(asset) is not None) is stays


def test_no_file_goes_while_a_page_cannot_be_read(store, files, monkeypatch):
    from llm_bawt.person_erasure import ErasureIncomplete, erase_person

    asset = send(files, ALEX).id
    with store.begin() as conn:
        conn.execute(text("UPDATE playground_artifacts SET kind = 'html' WHERE id = 'p-sam'"))

    def down(key):
        raise OSError("storage is down")

    with monkeypatch.context() as broken:
        broken.setattr(files.backend, "get", down)
        with pytest.raises(ErasureIncomplete):
            erase_person(store, ALEX, media=files, studio=Studio())
    assert files.stat(asset) is not None
    erase_person(store, ALEX, media=files, studio=Studio())  # the page's own file is missing: it shows nothing
    assert files.stat(asset) is None


def test_a_file_only_they_sent_goes_however_often_they_sent_it(store, files):
    from llm_bawt.person_erasure import erase_person

    theirs = send(files, ALEX).id
    assert send(files, ALEX).id == theirs
    erase_person(store, ALEX, media=files, studio=Studio())
    assert files.stat(theirs) is None
    assert not [p for p in files.backend.root.rglob("*") if p.is_file()]


def test_a_file_two_people_sent_goes_with_the_second(store, files):
    from llm_bawt.person_erasure import erase_person

    theirs = send(files, ALEX).id
    send(files, SAM)
    send(files, ALEX)
    erase_person(store, ALEX, media=files, studio=Studio())
    assert files.stat(theirs).owner_user_id == "deleted-user"
    erase_person(store, SAM, media=files, studio=Studio())
    assert files.stat(theirs) is None


def test_a_shared_file_loses_the_name_of_whoever_leaves(store, files):
    from llm_bawt.person_erasure import erase_person

    theirs = send(files, ALEX).id
    send(files, SAM)
    erase_person(store, SAM, media=files, studio=Studio())
    row = files.db.get_by_id(theirs)
    assert (row["owner_user_id"], row["shared_by"]) == (ALEX, None)


def test_a_file_three_people_sent_stays_until_the_last_of_them_leaves(store, files):
    """The first and the latest to send it leave while the one between still has it in an unsent message."""
    from llm_bawt.person_erasure import erase_person

    theirs = send(files, ALEX).id
    send(files, SAM)
    send(files, "robin")
    for leaving in (ALEX, "robin"):
        erase_person(store, leaving, media=files, studio=Studio())
        assert files.read_variant(theirs, "original")[0] == b"the same bytes"
    row = files.db.get_by_id(theirs)
    assert (row["owner_user_id"], list(row["shared_by"])) == ("deleted-user", [SAM])
    erase_person(store, SAM, media=files, studio=Studio())
    assert files.stat(theirs) is None


def test_the_same_bytes_arriving_while_their_file_is_deleted_are_stored_afresh(store, files, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor, wait

    from llm_bawt.person_erasure import erase_person

    theirs = send(files, ALEX).id
    remove = files.backend.delete
    with ThreadPoolExecutor(1) as pool:
        uploads = []

        def delete(key):
            remove(key)
            uploads.append(pool.submit(send, files, SAM))
            assert wait(uploads, timeout=1).not_done, "the upload has to wait for the row"

        monkeypatch.setattr(files.backend, "delete", delete)
        erase_person(store, ALEX, media=files, studio=Studio())
        new, = [upload.result(timeout=10) for upload in uploads]
    assert new.id != theirs and new.owner_user_id == SAM and files.stat(theirs) is None
    assert files.read_variant(new.id, "original")[0] == b"the same bytes"


def test_a_file_stays_known_until_storage_has_deleted_it(store, files, monkeypatch):
    from llm_bawt.person_erasure import ErasureIncomplete, erase_person

    theirs = send(files, ALEX).id

    def down(key):
        raise OSError("storage is down")

    with monkeypatch.context() as broken:
        broken.setattr(files.backend, "delete", down)
        with pytest.raises(ErasureIncomplete):
            erase_person(store, ALEX, media=files, studio=Studio())
    assert files.stat(theirs).owner_user_id == ALEX
    erase_person(store, ALEX, media=files, studio=Studio())
    assert files.stat(theirs) is None


def test_what_a_bot_said_on_their_speakers_goes(store):
    from llm_bawt.person_erasure import erase_person

    with store.begin() as conn:
        for who in (ALEX, SAM):
            add(conn, "home_audio_jobs", id=who, request_key=who, payload=json.dumps({"user_id": who, "text": SECRET}))
    erase_person(store, ALEX, studio=Studio(), media=Media(store))
    assert ids(store, "home_audio_jobs") == [SAM]


def test_only_bawthubs_server_can_ask(store, monkeypatch):
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_bawt import bot_admin_access
    from llm_bawt.bawthub_auth import TokenCheck
    from llm_bawt.service.routes import person_erasure as route
    from llm_bawt.service.routes import service_auth

    monkeypatch.setattr(service_auth, "service_token_source", lambda: SimpleNamespace(
        check=lambda h: TokenCheck.OK if h == "Bearer ok" else TokenCheck.INVALID))
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(route, "get_shared_engine", lambda config: store)
    monkeypatch.setattr(route, "app_redis", lambda config: None)
    asked = []
    monkeypatch.setattr(route, "erase_person", lambda engine, user, **given: asked.append((user, given["keep"])))
    app = FastAPI()
    app.include_router(route.router)
    client = TestClient(app)
    url = "/v1/people/alex/erase"
    assert client.post(url, json={}).status_code == 401
    assert bot_admin_access.find_rule("POST", url) is None  # so no bot's turn is let in either
    assert asked == []
    answer = client.post(url, json={"keep_assets": ["ma_1"]}, headers={"Authorization": "Bearer ok"})
    assert answer.json() == {"erased": True} and asked == [("alex", frozenset({"ma_1"}))]


def test_shared_settings_keep_working_without_the_name(store):
    from llm_bawt.person_erasure import erase_person

    settings = {"tool": {"meta": {"owner": ALEX}, "default_bot": ALEX}, "probe": {"user_id": ALEX},
                "install_owner_user_id": ALEX}
    with store.begin() as conn:
        for key, value in settings.items():
            add(conn, "runtime_settings", scope_type="global", scope_id="*", key=key, value_json=json.dumps(value))
    erase_person(store, ALEX, studio=Studio(), media=Media(store))
    with store.connect() as conn:
        left = dict(conn.execute(text("SELECT key, value_json FROM runtime_settings WHERE key IN "
                                      "('tool', 'probe', 'install_owner_user_id')")).all())
    assert {k: json.loads(v) for k, v in left.items()} == {
        "tool": {"meta": {"owner": "deleted-user"}, "default_bot": ALEX}, "probe": {"user_id": "deleted-user"}}
