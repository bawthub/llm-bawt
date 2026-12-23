"""TASK-3805: message rows are stored under the sanitized bot id.

``messages`` and ``forgotten_messages`` hold "testbot" for the bot "test-bot",
while turns, sessions, deliveries and changed files keep the slug as written.
Every lookup that crosses the two must translate, or it finds nothing for a bot
with a hyphen in its name.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

import llm_bawt
from llm_bawt.service.changed_file_decisions import ChangedFileDecisionsStore
from tests.test_changed_files_store import _conversation, _mod, _trigger, store  # noqa: F401

SLUG, STORED = "test-bot", "testbot"
OTHER = "te-stbot"  # shares the storage id, but is a different bot


@pytest.fixture
def rows():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    with engine.begin() as conn:
        for ddl in (
            "CREATE TABLE messages (bot_id TEXT, id TEXT, role TEXT, content TEXT, session_id TEXT, "
            "attachments TEXT, author_entity_type TEXT, author_entity_id TEXT, interrupt_source_message_id TEXT)",
            "CREATE TABLE sessions (id TEXT, bot_id TEXT, user_id TEXT, status TEXT)",
        ):
            conn.execute(text(ddl))
        conn.execute(text("INSERT INTO sessions VALUES ('s', :b, 'u', 'active')"), {"b": SLUG})
        for mid in ("m1", "m2"):
            conn.execute(text("INSERT INTO messages VALUES (:b, :m, 'user', 'hi', 's', NULL, 'user', 'u', NULL)"),
                         {"b": STORED, "m": mid})
    yield engine
    engine.dispose()


def _edit(store):  # noqa: F811
    _conversation(store, session_id="s", bot_id=SLUG)
    _trigger(store, message_id="m", session_id="s", bot_id=STORED)
    store.save_turn_files(turn_id="t", bot_id=SLUG, user_id="u", trigger_message_id="m",
                          files=[_mod("a.py", "v1", "v2")])
    # Same storage id, same conversation, different bot: never shown or changed.
    store.save_turn_files(turn_id="t-other", bot_id=OTHER, user_id="u", trigger_message_id="m",
                          files=[_mod("b.py", "v1", "v2")])


@pytest.mark.parametrize("where", [{"session_id": "s"}, {"session_id": None, "anchor_turn_id": "t"},
                                   {"session_id": None}])
def test_changed_files_bar_lists_the_edit(store, where):  # noqa: F811
    _edit(store)
    resolved, summary = store.uncommitted_summary_for_session(bot_id=SLUG, user_id="u", **where)
    assert resolved == "s"
    assert [f["path"] for f in summary["files"]] == ["a.py"]


def test_commit_request_and_ignore_reach_the_edit(store):  # noqa: F811
    _edit(store)
    file = store.summary_for_turn("t")["files"][0]
    decisions = ChangedFileDecisionsStore(store.engine)
    assert decisions.set_decision(session_id="s", bot_id=SLUG, user_id="u",
                                  files=[file], ignored=True) == ("s", 1)
    assert store.mark_commit_requested(session_id="s", bot_id=SLUG, user_id="u",
                                       turn_ids=["t", "t-other"]) == ("s", 1)


def test_hidden_trigger_is_flagged_under_the_turns_own_bot_id():
    from llm_bawt.service.routes.turn_logs import _hidden_trigger_ids

    # ANY(array) is PostgreSQL-only; the stub keeps the id translation under test.
    seen = {}

    class Conn:
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def execute(self, _sql, params):
            seen.update(params)
            return SimpleNamespace(all=lambda: [(STORED, "m1")])

    turns = [SimpleNamespace(bot_id=SLUG, trigger_message_id=m) for m in ("m1", "m2")]
    hidden = _hidden_trigger_ids(SimpleNamespace(engine=SimpleNamespace(connect=Conn)), turns)
    assert seen["bots"] == [STORED]
    assert hidden == {(SLUG, "m1")}


def test_trigger_author_is_found_under_the_turns_own_bot_id():
    from sqlalchemy import create_engine, text

    from llm_bawt.service.trigger_authors import trigger_authors

    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE messages (bot_id TEXT, id TEXT, author_entity_type TEXT, author_entity_id TEXT)"))
        conn.execute(text("INSERT INTO messages VALUES (:b, 'm1', 'bot', 'nova'), (:b, 'm2', 'system', 'setup-orientation'),"
                          " (:b, 'm3', NULL, NULL), ('elsewhere', 'm4', 'user', 'pat')"), {"b": STORED})
        found = trigger_authors(conn, [(SLUG, m) for m in ("m1", "m2", "m3", "m4", None)])
    assert found == {
        (SLUG, "m1"): {"entity_type": "bot", "entity_id": "nova"},
        (SLUG, "m2"): {"entity_type": "system", "entity_id": "setup-orientation"},
    }


def test_stopped_turn_snapshot_names_its_conversation(rows, monkeypatch):
    from llm_bawt.service import turn_abort, turn_terminal_protocol
    from llm_bawt.service.usage import balance

    monkeypatch.setattr(balance, "balance_update_for_turn", lambda *_: None)
    monkeypatch.setattr(turn_terminal_protocol, "_turn_log_summary", lambda *_: None)
    turn = SimpleNamespace(id="t", bot_id=SLUG, trigger_message_id="m1", token_usage_json=None)
    snapshot = turn_abort._abort_snapshot_reads(
        SimpleNamespace(engine=rows, changed_files_summary=lambda _id: None), turn)
    assert snapshot[0] == "s"


def test_stop_swept_message_is_recovered_from_history(rows):
    from llm_bawt.service.stop_swept_steer import _readmit_fields

    fields = _readmit_fields(rows, {}, bot_id=SLUG, message_id="m1")
    assert (fields["content"], fields["session_id"]) == ("hi", "s")


def test_voice_steer_reply_finds_its_bound_conversation(rows):
    from llm_bawt.service.delivery_reply import _voice_steer_reply

    turn = SimpleNamespace(id="t", bot_id=SLUG, user_id="u", trigger_message_id="m1", ended_at=1,
                           status="ok", error_text=None, response_text="answer", agent_request_id="r")
    record = SimpleNamespace(id="d", target_turn_id="t", user_message_id="m2", transport_accepted_at=1,
                             metadata={})
    receipt = _voice_steer_reply(SimpleNamespace(engine=rows), record,
                                 SimpleNamespace(get_turn=lambda _id: turn),
                                 bot_id=SLUG, user_id="u", include_binding=False)
    assert (receipt["status"], receipt["response_text"]) == ("DELIVERED", "answer")


def test_persona_marker_is_written_to_the_bots_stored_history():
    from llm_bawt.persona_markers import append_persona_markers
    from tests.test_persona_markers import PERSONAS, _conn, _templates

    conn, inserts = _conn(PERSONAS, ["s"])
    assert append_persona_markers(conn, bot_id=SLUG, before_id=None, after_id=155, template_for=_templates) == 1
    assert [p["bot"] for p in inserts] == [STORED]


# A column compared straight to a message row's bot_id. Sides that already hold
# a storage id are named for it (``p.partition``) or come from ``messages``.
_COLUMN_PAIR = re.compile(r"\b(\w+)\.bot_id\s*=\s*(\w+)\.(bot_id|slug|target_bot_id|sender_bot_id|source_bot)\b")
_MESSAGES_ALIAS = re.compile(r"\b(?:FROM|JOIN|UPDATE)\s+(?:forgotten_)?messages\s+(?:AS\s+)?(\w+)", re.IGNORECASE)
# One-off scripts that have already run (the second compares message rows only).
_FINISHED = {"message_author_backfill.py", "migrations_summary_provenance.py"}


def test_no_query_joins_message_rows_to_a_raw_bot_id():
    root = Path(llm_bawt.__file__).parent
    found = []
    for path in sorted(root.rglob("*.py")):
        if path.name in _FINISHED:
            continue
        source = path.read_text()
        # Aliases are per query: read each one from the statement around the join.
        for pair in _COLUMN_PAIR.finditer(source):
            start = max(source.rfind(q, 0, pair.start()) for q in ('"""', "text("))
            ends = [e for e in (source.find('"""', pair.end()), source.find("\n\n", pair.end())) if e != -1]
            statement = source[max(start, 0):min(ends, default=len(source))]
            aliases = set(_MESSAGES_ALIAS.findall(statement))
            if len({pair[1], pair[2]} & aliases) == 1:
                line = source.count("\n", 0, pair.start()) + 1
                found.append(f"{path.relative_to(root)}:{line} {pair[0]}")
    assert found == [], "compare through sanitize_table_name() or storage_id_sql()"
