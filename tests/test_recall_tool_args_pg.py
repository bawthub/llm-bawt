"""``tool_args`` recall and drill-down authority on real PostgreSQL (TASK-1557).

Run: make test-target NODES=tests/test_recall_tool_args_pg.py
"""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.recall.contracts import RecallScope
from llm_bawt.recall.drilldown import EvidenceDrilldown
from llm_bawt.recall.ledger import PostgresLedger
from llm_bawt.recall.postgres import RecallDatabase
from llm_bawt.recall.task_source import TaskSource
from llm_bawt.recall import tool_args
from llm_bawt.recall.tool_args import SEARCH_SQL, ToolArgSource
from llm_bawt.sessions.tool_call_store import SEARCH_INDEX
from llm_bawt.utils import db
from tests.pg_isolation import require_test_db_config
from tests.test_isolated_recall_pg import USER, Rig

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

SECRET = "fixture-pass-7"
SHOWN = ("attempted command:\ncd /tmp && git clone -q https://github.com/example/gizmo-widget gw "
         "&& curl -u a:[redacted] x")


@pytest.fixture(scope="module")
def engine(private_app_pg):
    engine = create_engine(db.build_postgres_url(require_test_db_config()))
    try:
        yield engine
    finally:
        engine.dispose()


def add_call(rig, *, bot, trigger, command=None, user=USER, tool="Bash", arguments=None):
    turn = f"turn-{uuid.uuid4().hex}"
    with rig.engine.begin() as conn:
        conn.execute(text("""INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status,
                                 user_prompt, response_text, trigger_message_id)
            VALUES (:id, now(), '/test', false, :bot, :user, 'ok', '', '', :message)"""),
                     {"id": turn, "bot": bot, "user": user, "message": trigger})
        return str(conn.execute(text("""INSERT INTO tool_call_records
                (turn_id, bot_id, user_id, tool_name, iteration, created_at, arguments_json, result_text)
            VALUES (:turn, :bot, :user, :tool, 1, now(), :arguments, 'RESULT BODY') RETURNING id"""),
                                {"turn": turn, "bot": bot, "user": user, "tool": tool,
                                 "arguments": arguments if arguments is not None
                                 else json.dumps({"command": command})}).scalar_one())


def peer_trigger(rig, peer, *, user=USER):
    # Archived: a bot/user pair may hold only one active session, and the
    # test adds several triggers per pair.
    session = rig.add_session(str(uuid.uuid4()), bot=peer, user=user, status="archived")
    return rig.add("clone the gizmo widget fork", at=rig.now - 60, partition=peer, session=session,
                   author=peer, author_type="bot")


def search(engine, query, scope):
    return asyncio.run(ToolArgSource(RecallDatabase(engine)).search(query, scope, ()))


def test_tool_args_reads_searchable_bots_only_and_scrubs_commands(engine):
    rig = Rig(engine)
    peer, protected = f"peer{uuid.uuid4().hex[:10]}", f"prot{uuid.uuid4().hex[:10]}"
    command = f"cd /tmp && git clone -q https://github.com/example/gizmo-widget gw && curl -u a:{SECRET} x"
    good = add_call(rig, bot=peer, trigger=peer_trigger(rig, peer), command=command)
    # Same command: under an excluded bot, under another user's session, and
    # another user's call whose turn names a message in this user's session.
    hidden = add_call(rig, bot=protected, trigger=peer_trigger(rig, protected), command=command)
    add_call(rig, bot=peer, trigger=peer_trigger(rig, peer, user="someone-else"), command=command,
             user="someone-else")
    crossed = add_call(rig, bot=peer, trigger=peer_trigger(rig, peer), command=command, user="someone-else")
    # Matches only in the result, which is never searched.
    add_call(rig, bot=peer, trigger=peer_trigger(rig, peer), command="ls")
    scope = RecallScope(rig.bot, USER, rig.session, frozenset({protected}),
                        frozenset({rig.bot, peer, protected}))
    [item] = search(engine, "where was gizmo widget cloned", scope)
    assert (item.id, item.source_bot, item.text) == (good, peer, SHOWN)
    assert item.at is not None and item.session_id
    assert search(engine, "RESULT BODY", scope) == []

    drilldown = EvidenceDrilldown(RecallDatabase(engine), PostgresLedger(engine), TaskSource())

    def resolve(row_id, bot, asker=scope):
        [shown] = asyncio.run(drilldown._resolve(
            "tool_args", [{"source": "tool_args", "id": row_id, "source_bot": bot}], asker))
        return shown

    assert resolve(good, peer)["available"] is True and resolve(good, peer)["snippet"] == SHOWN
    stranger = RecallScope(rig.bot, "someone-else", rig.session, frozenset(), frozenset({rig.bot, peer}))
    for denied in (resolve(crossed, peer), resolve(good, peer, stranger), resolve(hidden, peer)):
        assert denied["available"] is False and "snippet" not in denied


def test_file_tools_are_found_by_path_and_never_show_content(engine):
    """TASK-1567: "file_path" inside written content is not the call's path."""
    rig = Rig(engine)
    peer = f"peer{uuid.uuid4().hex[:10]}"

    def call(tool, arguments):
        return add_call(rig, bot=peer, trigger=peer_trigger(rig, peer), tool=tool,
                        arguments=json.dumps(arguments))

    edit = call("Edit", {"replace_all": False, "file_path": "/srv/gizmo/widgetPose.py",
                         "old_string": f"token = '{SECRET}'", "new_string": "x"})
    read = call("Read", {"file_path": "/srv/gizmo/notes.md", "limit": 20})
    call("Write", {"file_path": "/srv/other/page.py", "content": '{"file_path": "/srv/gizmo/decoy.py"}'})
    call("Grep", {"path": "/srv/gizmo/grep.py", "pattern": "gizmo"})
    scope = RecallScope(rig.bot, USER, rig.session, frozenset(), frozenset({rig.bot, peer}))
    assert {(item.id, item.text) for item in search(engine, "which gizmo files were edited", scope)} == {
        (edit, "attempted edit /srv/gizmo/widgetPose.py"), (read, "attempted read /srv/gizmo/notes.md")}
    # A camelCase name is found by its words.
    assert [item.id for item in search(engine, "who changed the pose", scope)] == [edit]


def test_the_search_uses_its_index_and_replaces_the_older_ones(engine):
    """TASK-3372: without its index every search reads the whole table."""
    params = {"rare": "gizmo", "common": "docker", "lexemes": ["gizmo"], "weights": [1.0], "named": [],
              "named_weight": 3.0, "user": USER, "bots": ["peer"], "parts": ["peer"],
              "delivery_authors": ["peer"], "until": 1e12, "matched_limit": 10, "checked_limit": 10,
              "read_limit": 10, "argument_chars": 100, "rare_after": 0, "common_after": 0}
    with engine.connect() as conn:
        indexes = set(conn.execute(text(
            "SELECT indexname FROM pg_indexes WHERE tablename = 'tool_call_records'")).scalars())
        # On a near-empty table any index is as cheap, so take the others away
        # for this transaction and see that the search can use its own.
        for name in indexes - {SEARCH_INDEX, "tool_call_records_pkey"}:
            conn.execute(text(f'DROP INDEX "{name}"'))
        conn.execute(text("ALTER TABLE tool_call_records DROP CONSTRAINT tool_call_records_pkey CASCADE"))
        conn.execute(text("SET LOCAL enable_seqscan = off"))
        plan = "\n".join(row[0] for row in conn.execute(text("EXPLAIN " + SEARCH_SQL), params))
        conn.rollback()
    assert plan.count(f"Bitmap Index Scan on {SEARCH_INDEX}") == 4
    assert not indexes & {"ix_tool_call_records_bash_clone", "ix_tool_call_records_file_path_trgm"}


@pytest.mark.parametrize("limit", [1, 2, 3, 10])
def test_older_calls_are_searched_only_when_the_newest_hold_too_few(engine, monkeypatch, limit):
    """TASK-4190: where the newest calls end never changes what is found."""
    rig = Rig(engine)
    peer = f"peer{uuid.uuid4().hex[:10]}"
    word = f"splitword{uuid.uuid4().hex[:8]}"
    ids = [add_call(rig, bot=peer, trigger=peer_trigger(rig, peer), command=f"{word} step{n}") for n in range(4)]
    scope = RecallScope(rig.bot, USER, rig.session, frozenset(), frozenset({rig.bot, peer}))
    monkeypatch.setattr(tool_args, "MATCHED_CALLS", limit)
    selection = ToolArgSource.selection
    for newest in range(5):
        after = int(ids[-1]) - newest
        monkeypatch.setattr(ToolArgSource, "selection",
                            staticmethod(lambda terms: {**selection(terms), "rare_after": after}))
        assert [item.id for item in search(engine, word, scope)] == ids[::-1][:limit]
