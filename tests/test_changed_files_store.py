"""Tests for per-turn changed-file persistence (TASK-661).

Exercises the store's save/read roundtrip against both the object-store blob
path (a temp FS backend) and the bounded Postgres fallback, plus the canonical
serializer shape used by both the live event and the read API.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlmodel import SQLModel, create_engine

from llm_bawt.service.changed_files.summary import build_turn_summary, serialize_changed_file, trigger_summaries, turn_summary, uncommitted_summaries
from llm_bawt.service.changed_files import store as cfs
from llm_bawt.service.changed_files.store import (
    MAX_BYTES_PER_SIDE,
    MAX_FILES_PER_TURN,
    ChangedFileInput,
    ChangedFilesStore,
    TurnChangedFile,
    TurnDiffPayloadRecord,
    reset_diff_blob_backend,
)


@pytest.fixture
def store(tmp_path, monkeypatch):
    # Point the diff blob backend at a temp FS dir and clear the cache so the
    # store writes/reads content-addressed blobs on disk (the prod path).
    monkeypatch.setenv("LLM_BAWT_DIFFBLOBS_FS_ROOT", str(tmp_path / "diffs"))
    monkeypatch.setenv("LLM_BAWT_STORAGE_BACKEND", "fs")
    reset_diff_blob_backend()
    from sqlalchemy.pool import StaticPool
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(
        engine,
        tables=[
            TurnChangedFile.__table__,
            TurnDiffPayloadRecord.__table__,
        ],
    )
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE sessions (
                id VARCHAR PRIMARY KEY,
                bot_id VARCHAR NOT NULL,
                user_id VARCHAR,
                status VARCHAR NOT NULL,
                started_at DATETIME NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE messages (
                bot_id VARCHAR NOT NULL,
                id VARCHAR NOT NULL,
                session_id VARCHAR,
                PRIMARY KEY (bot_id, id)
            )
        """))
    from llm_bawt.service.changed_files import summary as changed_file_summary
    monkeypatch.setattr(changed_file_summary, "reconcile_files", lambda files: None)
    s = ChangedFilesStore(engine)
    yield s
    reset_diff_blob_backend()


def _mod(path, before, after, **kw):
    return ChangedFileInput(
        repo_key="repoA", repo_label="llm-bawt", path=path,
        change_kind="modified",
        before=before.encode() if before is not None else None,
        after=after.encode() if after is not None else None,
        **kw,
    )


def test_save_and_read_roundtrip(store):
    n = store.save_turn_files(
        turn_id="turn-1", bot_id="snark", user_id="operator",
        trigger_message_id="msg-1",
        files=[_mod("a.py", "old\n", "new\n", additions=1, deletions=1)],
    )
    assert n == 1
    resolved = store.get_file_content(turn_id="turn-1", repo_key="repoA", path="a.py")
    assert resolved is not None
    before, after = resolved
    assert before.text == "old\n"
    assert after.text == "new\n"
    assert not before.binary and not after.binary


def test_summary_shape_and_totals(store):
    store.save_turn_files(
        turn_id="turn-2", bot_id="snark", user_id="operator", trigger_message_id="msg-2",
        files=[
            _mod("a.py", "x", "y", additions=3, deletions=2),
            ChangedFileInput(repo_key="repoA", repo_label="llm-bawt", path="new.py",
                             change_kind="added", before=None, after=b"hi", additions=1, deletions=0),
        ],
    )
    summary = turn_summary(store, "turn-2")
    assert summary["total_files"] == 2
    assert summary["total_additions"] == 4
    assert summary["total_deletions"] == 2
    files = {f["path"]: f for f in summary["files"]}
    assert files["a.py"]["turn_id"] == "turn-2"
    assert files["a.py"]["has_content"] is True
    assert files["new.py"]["change_kind"] == "added"
    # Added file: before side absent, after present -> still has content.
    assert files["new.py"]["has_content"] is True


def test_added_and_deleted_have_empty_absent_side(store):
    store.save_turn_files(
        turn_id="turn-3", bot_id="b", user_id="u", trigger_message_id="m",
        files=[
            ChangedFileInput(repo_key="r", path="added.py", change_kind="added",
                             before=None, after=b"content"),
            ChangedFileInput(repo_key="r", path="gone.py", change_kind="deleted",
                             before=b"was here", after=None),
        ],
    )
    add = store.get_file_content(turn_id="turn-3", repo_key="r", path="added.py")
    assert add[0].text == "" and add[1].text == "content"
    delete = store.get_file_content(turn_id="turn-3", repo_key="r", path="gone.py")
    assert delete[0].text == "was here" and delete[1].text == ""


def test_binary_stores_no_content(store):
    store.save_turn_files(
        turn_id="turn-4", bot_id="b", user_id="u", trigger_message_id="m",
        files=[ChangedFileInput(repo_key="r", path="img.png", change_kind="modified",
                                binary=True, before=b"\x00\x01", after=b"\x00\x02")],
    )
    summary = turn_summary(store, "turn-4")
    f = summary["files"][0]
    assert f["binary"] is True
    assert f["has_content"] is False
    before, after = store.get_file_content(turn_id="turn-4", repo_key="r", path="img.png")
    assert before.binary and after.binary
    assert before.text == "" and after.text == ""


def test_metadata_only_secret_row_is_marked_sensitive(store):
    store.save_turn_files(
        turn_id="turn-s", bot_id="b", user_id="u", trigger_message_id="m",
        files=[
            ChangedFileInput(repo_key="r", path=".env", change_kind="modified",
                             truncated=True, before=None, after=None),
            ChangedFileInput(repo_key="r", path="app.py", change_kind="modified",
                             before=b"a", after=b"b"),
            ChangedFileInput(repo_key="r", path="docs/secrets.md", change_kind="modified",
                             before=b"a", after=b"b"),
        ],
    )
    files = {f["path"]: f for f in turn_summary(store, "turn-s")["files"]}
    assert files[".env"]["sensitive"] is True
    assert files["app.py"]["sensitive"] is False
    # A secret-looking name whose content was captured is ordinary content.
    assert files["docs/secrets.md"]["sensitive"] is False


def test_sensitive_declared_alias_wins_over_ordinary_resolved_path():
    from llm_bawt.service.changed_files.store import TurnChangedFile

    # .env symlink resolving to config/settings.txt: capture withheld content
    # because the declared name is sensitive; identity filled the target path.
    row = TurnChangedFile(
        turn_id="t", bot_id="b", user_id="u", repo_key="r", path="/repo/.env",
        repo_relative_path="config/settings.txt", change_kind="modified", truncated=True,
    )
    assert serialize_changed_file(row)["sensitive"] is True
    row.path, row.repo_relative_path = "/repo/config/settings.txt", ".env"
    assert serialize_changed_file(row)["sensitive"] is True


def test_upsert_is_idempotent(store):
    for after in ("v1", "v2"):
        store.save_turn_files(
            turn_id="turn-5", bot_id="b", user_id="u", trigger_message_id="m",
            files=[_mod("a.py", "base", after)],
        )
    summary = turn_summary(store, "turn-5")
    assert summary["total_files"] == 1  # not duplicated
    _, after = store.get_file_content(turn_id="turn-5", repo_key="repoA", path="a.py")
    assert after.text == "v2"  # last write wins


def test_truncation_flag_and_cap(store):
    big = "a" * (MAX_BYTES_PER_SIDE + 100)
    store.save_turn_files(
        turn_id="turn-6", bot_id="b", user_id="u", trigger_message_id="m",
        files=[_mod("big.txt", "", big)],
    )
    f = turn_summary(store, "turn-6")["files"][0]
    assert f["truncated"] is True
    _, after = store.get_file_content(turn_id="turn-6", repo_key="repoA", path="big.txt")
    assert len(after.text) == MAX_BYTES_PER_SIDE


def test_file_count_cap(store):
    files = [_mod(f"f{i}.py", "a", "b") for i in range(MAX_FILES_PER_TURN + 20)]
    n = store.save_turn_files(
        turn_id="turn-7", bot_id="b", user_id="u", trigger_message_id="m", files=files,
    )
    assert n == MAX_FILES_PER_TURN

    def save(name, after):  # the live caller saves one file per call
        return store.save_turn_files(turn_id="turn-7", bot_id="b", user_id="u",
                                     trigger_message_id="m", files=[_mod(name, "a", after)])
    assert save("one-more.py", "b") == 0
    assert save("f0.py", "c") == 1  # a file the turn already has still updates
    assert turn_summary(store, "turn-7")["total_files"] == MAX_FILES_PER_TURN


def test_repeated_file_upsert_keeps_first_before_latest_after(store):
    store.save_turn_files(
        turn_id="turn-repeat", bot_id="b", user_id="u", trigger_message_id="m",
        files=[_mod("a.py", "v1", "v2", source_tool_call_ids=["tool-1"])],
    )
    store.save_turn_files(
        turn_id="turn-repeat", bot_id="b", user_id="u", trigger_message_id="m",
        files=[_mod("a.py", "v1", "v3", source_tool_call_ids=["tool-2"])],
    )
    before, after = store.get_file_content(
        turn_id="turn-repeat", repo_key="repoA", path="a.py"
    )
    assert before.text == "v1"
    assert after.text == "v3"


def test_repeated_file_upsert_keeps_created_at_and_advances_updated_at(store):
    def stamps():
        with store.engine.begin() as conn:
            return conn.execute(text(
                "SELECT created_at, updated_at FROM turn_changed_files "
                "WHERE turn_id = 'turn-stamp'"
            )).one()

    store.save_turn_files(turn_id="turn-stamp", bot_id="b", user_id="u",
                          trigger_message_id="m", files=[_mod("a.py", "v1", "v2")])
    created, first_update = stamps()
    time.sleep(0.01)
    store.save_turn_files(turn_id="turn-stamp", bot_id="b", user_id="u",
                          trigger_message_id="m", files=[_mod("a.py", "v1", "v3")])
    created_again, second_update = stamps()

    assert first_update is not None and created_again == created
    assert second_update > first_update


def test_summaries_for_triggers_keys_by_message(store):
    store.save_turn_files(
        turn_id="turn-8", bot_id="b", user_id="u", trigger_message_id="msg-8",
        files=[_mod("a.py", "x", "y")],
    )
    out = trigger_summaries(store, ["msg-8", "nope"])
    assert set(out.keys()) == {"msg-8"}
    assert out["msg-8"]["turn_id"] == "turn-8"


def _conversation(store, *, session_id, bot_id="b", user_id="u", status="active", started_at="2026-08-04 10:00:00"):
    with store.engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO sessions (id, bot_id, user_id, status, started_at) "
            "VALUES (:id, :bot_id, :user_id, :status, :started_at)"
        ), {
            "id": session_id,
            "bot_id": bot_id,
            "user_id": user_id,
            "status": status,
            "started_at": started_at,
        })


def _trigger(store, *, message_id, session_id, bot_id="b"):
    with store.engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO messages (bot_id, id, session_id) "
            "VALUES (:bot_id, :id, :session_id)"
        ), {"bot_id": bot_id, "id": message_id, "session_id": session_id})


def test_uncommitted_summary_is_session_scoped_and_deduplicates_paths(store):
    _conversation(store, session_id="session-a")
    _conversation(store, session_id="session-b", status="completed", started_at="2026-08-03 10:00:00")
    _trigger(store, message_id="msg-a1", session_id="session-a")
    _trigger(store, message_id="msg-a2", session_id="session-a")
    _trigger(store, message_id="msg-b1", session_id="session-b")
    store.save_turn_files(
        turn_id="turn-a1", bot_id="b", user_id="u", trigger_message_id="msg-a1",
        files=[_mod("same.py", "v1", "v2", additions=2, deletions=1)],
    )
    store.save_turn_files(
        turn_id="turn-a2", bot_id="b", user_id="u", trigger_message_id="msg-a2",
        files=[_mod("same.py", "v2", "v3", additions=3, deletions=2), _mod("new.py", "", "x", additions=1, deletions=0)],
    )
    store.save_turn_files(
        turn_id="turn-b1", bot_id="b", user_id="u", trigger_message_id="msg-b1",
        files=[_mod("other.py", "x", "y", additions=9, deletions=9)],
    )

    resolved, summary, _ = uncommitted_summaries(store,
        session_id="session-a", bot_id="b", user_id="u"
    )

    assert resolved == "session-a"
    assert summary["turn_ids"] == ["turn-a1", "turn-a2"]
    assert summary["total_files"] == 2
    same = next(file for file in summary["files"] if file["path"] == "same.py")
    assert same["turn_id"] == "turn-a2"
    assert same["additions"] == 5
    assert same["deletions"] == 3


def test_uncommitted_summaries_partition_current_from_other_turns(store):
    _conversation(store, session_id="session-a")
    _trigger(store, message_id="msg-a1", session_id="session-a")
    _trigger(store, message_id="msg-a2", session_id="session-a")
    store.save_turn_files(
        turn_id="turn-a1", bot_id="b", user_id="u", trigger_message_id="msg-a1",
        files=[
            _mod("shared.py", "v1", "v2", additions=2, deletions=1),
            _mod("other-only.py", "", "x", additions=1, deletions=0),
        ],
    )
    store.save_turn_files(
        turn_id="turn-a2", bot_id="b", user_id="u", trigger_message_id="msg-a2",
        files=[
            _mod("shared.py", "v2", "v3", additions=3, deletions=2),
            _mod("current-only.py", "", "x", additions=4, deletions=0),
        ],
    )

    resolved, summary, other_summary = uncommitted_summaries(store,
        session_id="session-a", anchor_turn_id="turn-a2", bot_id="b", user_id="u"
    )

    assert resolved == "session-a"
    assert summary["turn_ids"] == ["turn-a1", "turn-a2"]
    assert {file["path"] for file in summary["files"]} == {
        "shared.py", "other-only.py", "current-only.py",
    }
    assert other_summary["turn_ids"] == ["turn-a1"]
    assert {file["path"] for file in other_summary["files"]} == {
        "shared.py", "other-only.py",
    }
    shared = next(file for file in other_summary["files"] if file["path"] == "shared.py")
    assert shared["turn_id"] == "turn-a1"
    assert shared["additions"] == 2
    assert shared["deletions"] == 1


def test_uncommitted_summary_anchor_survives_active_session_rotation(store):
    _conversation(store, session_id="session-old", status="completed", started_at="2026-08-04 10:00:00")
    _conversation(store, session_id="session-new", status="active", started_at="2026-08-05 10:00:00")
    _trigger(store, message_id="msg-old", session_id="session-old")
    store.save_turn_files(
        turn_id="turn-old", bot_id="b", user_id="u", trigger_message_id="msg-old",
        files=[_mod("old.py", "a", "b")],
    )

    resolved, summary, _ = uncommitted_summaries(store,
        session_id=None, anchor_turn_id="turn-old", bot_id="b", user_id="u"
    )

    assert resolved == "session-old"
    assert summary["turn_ids"] == ["turn-old"]
    assert [file["path"] for file in summary["files"]] == ["old.py"]


def test_commit_requested_advances_only_selected_turns_in_active_session(store):
    _conversation(store, session_id="session-active")
    _trigger(store, message_id="msg-1", session_id="session-active")
    _trigger(store, message_id="msg-2", session_id="session-active")
    store.save_turn_files(
        turn_id="turn-1", bot_id="b", user_id="u", trigger_message_id="msg-1",
        files=[_mod("one.py", "a", "b")],
    )
    store.save_turn_files(
        turn_id="turn-2", bot_id="b", user_id="u", trigger_message_id="msg-2",
        files=[_mod("two.py", "a", "b")],
    )

    resolved, marked = store.mark_commit_requested(
        session_id=None, bot_id="b", user_id="u", turn_ids=["turn-1"]
    )
    _, remaining, _ = uncommitted_summaries(store,
        session_id=None, bot_id="b", user_id="u"
    )
    committed = turn_summary(store, "turn-1")

    assert resolved == "session-active"
    assert marked == 1
    # A request is not a successful commit; failed/requested scope stays visible.
    assert remaining["turn_ids"] == ["turn-1", "turn-2"]
    assert [file["path"] for file in remaining["files"]] == ["one.py", "two.py"]
    assert committed["commit_requested"] is True


def test_commit_requested_uses_selected_turn_after_active_session_rotation(store):
    _conversation(store, session_id="session-old", status="completed", started_at="2026-08-04 10:00:00")
    _conversation(store, session_id="session-new", status="active", started_at="2026-08-05 10:00:00")
    _trigger(store, message_id="msg-old", session_id="session-old")
    store.save_turn_files(
        turn_id="turn-old", bot_id="b", user_id="u", trigger_message_id="msg-old",
        files=[_mod("old.py", "a", "b")],
    )

    resolved, marked = store.mark_commit_requested(
        session_id=None, bot_id="b", user_id="u", turn_ids=["turn-old"]
    )

    assert resolved == "session-old"
    assert marked == 1
    assert turn_summary(store, "turn-old")["commit_requested"] is True


def test_commit_requested_rejects_turn_from_other_session(store):
    _conversation(store, session_id="session-a")
    _conversation(store, session_id="session-b", status="completed")
    _trigger(store, message_id="msg-b", session_id="session-b")
    store.save_turn_files(
        turn_id="turn-b", bot_id="b", user_id="u", trigger_message_id="msg-b",
        files=[_mod("other.py", "a", "b")],
    )

    _, marked = store.mark_commit_requested(
        session_id="session-a", bot_id="b", user_id="u", turn_ids=["turn-b"]
    )

    assert marked == 0
    assert "commit_requested" not in turn_summary(store, "turn-b")


def test_commit_evidence_reconciles_two_repositories_across_turns(store, monkeypatch):
    from llm_bawt.service.changed_files import summary as changed_file_summary

    _conversation(store, session_id="incident")
    for turn, repo, count in (("older-ui", "bawthub", 5), ("current-backend", "llm-bawt", 6)):
        _trigger(store, message_id=turn, session_id="incident")
        store.save_turn_files(
            turn_id=turn, bot_id="b", user_id="u", trigger_message_id=turn,
            files=[ChangedFileInput(repo_key="workspace", repo_label=repo,
                   path=f"~/dev/{repo}/{index}.py", before=b"old", after=b"new")
                   for index in range(count)],
        )

    def proof(files):
        for file in files:
            file["commit_state"] = "committed"
            file["commit_evidence"] = {"commit_hash": "4ded2da" if file["repo_label"] == "bawthub" else "e507a58"}

    monkeypatch.setattr(changed_file_summary, "reconcile_files", proof)
    _, scope, other = uncommitted_summaries(store,
        session_id="incident", anchor_turn_id="current-backend", bot_id="b", user_id="u",
    )
    assert scope["total_files"] == other["total_files"] == 0
    assert len(scope["history_files"]) == 11
    assert len(other["history_files"]) == 5
    assert {f["commit_evidence"]["commit_hash"] for f in scope["history_files"]} == {"4ded2da", "e507a58"}
    before, after = store.get_file_content(turn_id="older-ui", repo_key="workspace", path="~/dev/bawthub/0.py")
    assert (before.text, after.text) == ("old", "new")
    history = trigger_summaries(store, ["older-ui", "current-backend"])
    assert all(f["commit_state"] == "committed" for s in history.values() for f in s["files"])


def test_latest_snapshot_controls_action_scope_not_older_unverified_bytes(store, monkeypatch):
    from llm_bawt.service.changed_files import summary as changed_file_summary

    _conversation(store, session_id="s")
    for turn, after in (("old", "v1"), ("new", "v2")):
        _trigger(store, message_id=turn, session_id="s")
        store.save_turn_files(turn_id=turn, bot_id="b", user_id="u", trigger_message_id=turn,
                              files=[_mod("same.py", "base", after)])

    def proof(files):
        for file in files:
            file["commit_state"] = "committed" if file["turn_id"] == "new" else "unknown"

    monkeypatch.setattr(changed_file_summary, "reconcile_files", proof)
    _, scope, _ = uncommitted_summaries(store, session_id="s", bot_id="b", user_id="u")
    assert scope["total_files"] == 0
    assert len(scope["history_files"]) == 2
    assert scope["history_files"][0]["commit_state"] == "unknown"


def test_postgres_fallback_when_no_object_store(store, monkeypatch):
    # Force "no object store": content must round-trip via turn_diff_payloads.
    monkeypatch.setattr(cfs, "_get_diff_blob_backend", lambda: None)
    store.save_turn_files(
        turn_id="turn-9", bot_id="b", user_id="u", trigger_message_id="m",
        files=[_mod("a.py", "before-text", "after-text")],
    )
    before, after = store.get_file_content(turn_id="turn-9", repo_key="repoA", path="a.py")
    assert before.text == "before-text"
    assert after.text == "after-text"


def test_content_for_rows_deduplicates_blob_reads_but_keeps_row_flags(store, monkeypatch):
    calls = []

    class Backend:
        def get(self, key):
            calls.append(key)
            return {"old": b"before", "new": b"after"}[key]

    monkeypatch.setattr(cfs, "_get_diff_blob_backend", lambda: Backend())
    rows = [TurnChangedFile(id=index, before_blob_key="old", before_sha256="old",
                            after_blob_key="new", after_sha256="new",
                            binary=False, truncated=index == 2) for index in (1, 2, 3)]
    content = store.content_for_rows(rows)

    assert [side.text for side in content[1]] == ["before", "after"]
    assert content[2][0].truncated is True and content[1][0].truncated is False
    assert content[3][0].truncated is False
    assert calls.count("old") == calls.count("new") == 2  # one per distinct flag


def test_recent_rows_path_filter_runs_before_the_limit(store):
    def save(turn, *paths):
        store.save_turn_files(
            turn_id=turn, bot_id="snark", user_id="operator", trigger_message_id=turn,
            files=[_mod(path, "x", "y") for path in paths],
        )

    save("old", "src/a_b.py", "/work/copies/one/src/A_b.py", "src\\a_b.py")
    save("new", *(f"noise/{index}.txt" for index in range(5)), "src/aXb.py")

    def recent(paths, limit=3):
        rows, truncated = store.recent_rows(
            user_id="operator", since_hours=1, limit=limit, paths=paths)
        return {row.path for row in rows}, truncated

    # Newer edits to other files neither hide nor truncate the older ones, and
    # "_" is a character, not a wildcard.
    assert recent(["src/a_b.py"]) == (
        {"src/a_b.py", "/work/copies/one/src/A_b.py", "src\\a_b.py"}, False)
    assert recent(["src/a_b.py"], limit=2)[1] is True
    assert recent([]) == (set(), False)
    assert recent(None)[1] is True


def test_content_whose_stored_copy_is_gone_is_missing_not_empty(store, tmp_path, monkeypatch):
    from fastapi import HTTPException

    from llm_bawt.service.routes import turn_logs

    store.save_turn_files(
        turn_id="turn-gone", bot_id="b", user_id="u", trigger_message_id="m",
        files=[_mod("a.py", "before-text", "after-text"), _mod("new.py", None, "after-text")],
    )

    class Empty:
        def get(self, key):
            return None

    monkeypatch.setattr(cfs, "_get_diff_blob_backend", lambda: Empty())
    before, after = store.get_file_content(turn_id="turn-gone", repo_key="repoA", path="a.py")
    assert before.missing and after.missing
    before, after = store.get_file_content(turn_id="turn-gone", repo_key="repoA", path="new.py")
    assert not before.missing and after.missing  # an added file never had a before

    logs = SimpleNamespace(engine=store.engine, changed_file_content=store.get_file_content)
    monkeypatch.setattr(turn_logs, "get_service", lambda: SimpleNamespace(_turn_log_store=logs))
    with pytest.raises(HTTPException) as refused:
        turn_logs.get_turn_changed_file_content("turn-gone", repo_key="repoA", path="a.py")
    assert refused.value.status_code == 404 and "no longer available" in refused.value.detail


def test_missing_file_returns_none(store):
    assert store.get_file_content(turn_id="nope", repo_key="r", path="x") is None


def test_empty_summary_shape():
    summary = build_turn_summary("turn-x", [])
    assert summary == {
        "turn_id": "turn-x", "files": [],
        "total_files": 0, "total_additions": 0, "total_deletions": 0,
    }


def test_a_failed_save_reports_nothing_saved(store, monkeypatch):
    def refuse(self):
        raise RuntimeError("commit failed")

    monkeypatch.setattr("sqlmodel.Session.commit", refuse)
    assert store.save_turn_files(turn_id="turn-9", bot_id="b", user_id="u", trigger_message_id="m",
                                 files=[_mod("a.py", "a", "b")]) == 0
