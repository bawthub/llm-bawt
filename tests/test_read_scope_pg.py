"""TASK-3992: the same stored rows through every message read scope.

One table of rows and one of expected results, so a change to any scope is
visible next to the others. Private PostgreSQL, isolated schema.
"""
from __future__ import annotations

import pytest
from sqlalchemy import text

from llm_bawt.bot_access import PartitionScope
from llm_bawt.memory import read_scope
from llm_bawt.memory.postgresql_messages import PostgreSQLMessageMixin
from llm_bawt.retrieval.ranked import CallerMessageScope, CrossBotMessageSearcher, OperatorMessageScope
from tests.bot_policy_helpers import warm_policy_resolver
from tests.test_messages_find_pg import USER, world  # noqa: F401

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

HUMAN = ("user", USER)
SESSIONS = {  # id -> (user, status, private)
    "live": (USER, "active", False), "archived": (USER, "archived", False),
    "deleted": (USER, "deleted", False), "private": (USER, "active", True),
    "other": ("someone_else", "active", False),
}
ROWS = {  # id -> (session, role, author)
    "human": ("live", "user", HUMAN),
    "reply": ("live", "assistant", ("bot", "pub")),
    "blank_reply": ("live", "assistant", (None, None)),
    "app_line": ("live", "assistant", ("system", "bawthub")),
    "narrator_line": ("live", "assistant", ("system", "openai-narrator")),
    "own_narrator_line": ("live", "assistant", ("system", "narrator")),
    "mismatch": ("live", "assistant", HUMAN),
    "own_wakeup": ("live", "user", ("bot", "pub")),
    "delivery": ("live", "user", ("bot", "pub2")),
    "hidden_delivery": ("live", "user", ("bot", "priv")),
    "summary": ("live", "summary", (None, None)),
    "in_archived": ("archived", "user", HUMAN),
    "in_deleted": ("deleted", "user", HUMAN),
    "in_private": ("private", "user", HUMAN),
    "other_user": ("other", "user", ("user", "someone_else")),
    "no_session": (None, "user", HUMAN),
}
EVERYTHING_BUT_PRIVATE = set(ROWS) - {"in_private"}
OWNED = EVERYTHING_BUT_PRIVATE - {"other_user", "no_session"}
EVIDENCE = {"human", "reply", "in_archived"}
IN_THE_BOTS_PLACE = {"app_line", "narrator_line", "own_narrator_line"}
EXPECTED = {
    "owner": OWNED,
    "owner, for a delete": OWNED | {"in_private"},
    "route owner": OWNED,
    "unowned": EVERYTHING_BUT_PRIVATE,
    "public recall": EVIDENCE | IN_THE_BOTS_PLACE | {"delivery"},
    "own trigger": EVIDENCE | {"mismatch", "own_wakeup"},
    "find, searchable bot": EVIDENCE | IN_THE_BOTS_PLACE | {"delivery", "own_wakeup", "blank_reply"},
    "find, own partition": EVIDENCE | IN_THE_BOTS_PLACE | {"delivery", "own_wakeup"},
    "operator": EVERYTHING_BUT_PRIVATE,
}


@pytest.fixture
def rows(world):  # noqa: F811
    with world.engine.begin() as conn:
        for sid, (user, status, private) in SESSIONS.items():
            conn.execute(text("INSERT INTO sessions VALUES (:id, 'pub', :user, :status, :private)"),
                         {"id": sid, "user": user, "status": status, "private": private})
    for mid, (session, role, author) in ROWS.items():
        world.message("pub", session, "needle", role=role, author=author, mid=mid)
    return world


def _query(scope: str) -> tuple[str, dict]:
    recall = {"bots": ["pub"], "parts": ["pub"], "user": USER, "delivery_authors": ["pub2"]}
    find = {"f_bots": ["pub"], "f_parts": ["pub"], "authority_user": USER,
            "authority_authors": ["pub", "pub2"]}
    joined = "FROM messages m JOIN sessions s ON s.id = m.session_id"
    if scope.startswith("owner"):
        params: dict = {}
        clause = read_scope.history_owner_clause(
            params, bot_id="pub", user_id=USER, include_private=scope != "owner")
        return f"FROM messages m WHERE {clause}", params
    return {
        "route owner": (f"FROM messages m WHERE {read_scope.owned_message_scope()}",
                        {"bot_id": "pub", "user_id": USER}),
        "unowned": (f"FROM messages m WHERE {read_scope.not_private_sql()}", {}),
        "public recall": (
            f"{joined} JOIN unnest(CAST(:bots AS text[]), CAST(:parts AS text[]))"
            f" AS p(source_bot, partition) ON m.bot_id = p.partition"
            f" WHERE {read_scope.PUBLIC_HISTORY_AUTHORITY}", recall),
        "own trigger": (f"{joined} WHERE {read_scope.MESSAGE_AUTHORITY}",
                        {"partition": "pub", "bot": "pub", "user": USER}),
        "find, searchable bot": (f"{read_scope.FIND_FROM} WHERE c.speaker IS NOT NULL",
                                 {**find, "f_auth": ["global"]}),
        "find, own partition": (f"{read_scope.FIND_FROM} WHERE c.speaker IS NOT NULL",
                                {**find, "f_auth": ["caller"]}),
        "operator": (f"{read_scope.OPERATOR_FROM} WHERE {read_scope.OPERATOR_WHERE}",
                     {"op_bots": ["pub"], "op_partitions": ["pub"],
                      "authority_authors": ["pub", "pub2"]}),
    }[scope]


@pytest.mark.parametrize("scope", EXPECTED)
def test_each_scope_admits_exactly_its_rows(rows, scope):
    sql, params = _query(scope)
    with rows.engine.connect() as conn:
        found = conn.execute(text(f"SELECT m.id {sql}"), params).scalars().all()
    assert sorted(found) == sorted(EXPECTED[scope])


@pytest.mark.parametrize("mode", ["fts", "trgm"])
def test_cross_bot_searches_never_return_a_private_session(rows, mode):
    searcher = CrossBotMessageSearcher(rows.engine, lambda found, _source: found)
    page = dict(n_results=50, role_filter=None, sort_by="recent", since=None, until=None)
    for scope in (OperatorMessageScope.from_access(warm_policy_resolver(rows.engine).resolve_sync(None)),
                  CallerMessageScope((PartitionScope("pub", "pub", "global"),))):
        found = {row["id"] for row in searcher.search("needle", scope, mode=mode, **page)}
        assert found == EVERYTHING_BUT_PRIVATE


@pytest.mark.parametrize("user,scope", [(USER, "owner"), (None, "unowned")])
def test_lookup_by_id_returns_only_its_scope(rows, user, scope):
    with rows.engine.begin() as conn:
        conn.execute(text("ALTER TABLE messages ADD created_at timestamptz, ADD summary_metadata jsonb"))
    backend = PostgreSQLMessageMixin()
    backend.engine, backend.bot_id, backend._messages_table_name = rows.engine, "pub", "messages"
    # Padded to a full id, so both the prefix and the exact lookup are covered.
    full = {mid: mid.ljust(36, "-") for mid in ROWS}
    with rows.engine.begin() as conn:
        for mid, whole in full.items():
            conn.execute(text("UPDATE messages SET id = :whole WHERE id = :id"), {"whole": whole, "id": mid})
    expected = {full[mid] for mid in EXPECTED[scope]}
    for ask in (lambda whole: whole, lambda whole: whole[:35]):
        found = {whole for whole in full.values() if backend.get_message_by_id(ask(whole), user_id=user)}
        assert found == expected
    for whole in full.values():
        around = backend.get_message_by_id(whole, before=50, after=50, user_id=user)
        assert (around is not None) == (whole in expected)
        if around:
            seen = [m["id"] for m in (*around["before"], around["message"], *around["after"])]
            assert sorted(seen) == sorted(expected)


def test_a_file_is_only_found_on_its_own_message_by_its_user(rows):
    """TASK-4511: what attachment_get may read as text."""
    with rows.engine.begin() as conn:
        conn.execute(text("ALTER TABLE messages ADD COLUMN IF NOT EXISTS attachments jsonb"))
        for row_id, asset in (("human", "ma_mine"), ("reply", "ma_bots"), ("other_user", "ma_theirs"),
                              ("in_private", "ma_private")):
            conn.execute(text("UPDATE messages SET attachments = CAST(:refs AS jsonb) WHERE id = :id"),
                         {"id": row_id, "refs": f'[{{"asset_id": "{asset}", "kind": "file"}}]'})
    reader = PostgreSQLMessageMixin()
    reader.engine, reader.bot_id, reader._messages_table_name = rows.engine, "pub", "messages"
    on = {"human": "ma_mine", "reply": "ma_bots", "other_user": "ma_theirs", "in_private": "ma_private"}
    assert [m for m, asset in on.items() if reader.user_attached(asset, message_id=m, user_id=USER)] == ["human"]
    assert not reader.user_attached("ma_mine", message_id="in_archived", user_id=USER)
    # TASK-5113: a file from an earlier message counts too; a picture or an unreadable cell doesn't.
    with rows.engine.begin() as conn:
        for row_id, refs in (("in_archived", '[{"asset_id": "ma_pic", "kind": "image"}, {"asset_id": "ma_old", "kind": "file"}]'),
                             ("delivery", '{"asset_id": "ma_odd", "kind": "file"}')):
            conn.execute(text("UPDATE messages SET attachments = CAST(:refs AS jsonb) WHERE id = :id"),
                         {"id": row_id, "refs": refs})
    assert sorted(reader.attached_files(user_id=USER)) == ["ma_mine", "ma_old"]
    assert reader.attached_files(user_id="nobody") == []
