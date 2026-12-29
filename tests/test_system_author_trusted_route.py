"""TASK-1807 Phase 1: system authors are app-written, allowlisted and readable.

Covers the app's one write route (no MCP tool writes history) and the
read-side normalization/classification of persisted system rows.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt.entity_presentation import EntityPresentationResolver
from llm_bawt.memory.client import MemoryClient
from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager
from llm_bawt.memory.speaker_attribution import TOOL, USER, speaker_of
from llm_bawt.message_authorship import (
    SYSTEM_AUTHORS,
    AuthorReference,
    LegacyAuthorResolver,
    normalize_author,
    normalize_persisted_author,
    require_system_author,
)

MCP_ID = "approval-continuation:mcp"
HARNESS_ID = "approval-continuation:harness"
SETUP_ID = "setup-orientation"
BOT, USER_ID = "private_fixture", "user_a"


# ---------------------------------------------------------------- author model

def test_system_reference_is_allowlisted():
    assert set(SYSTEM_AUTHORS) == {MCP_ID, HARNESS_ID, SETUP_ID, "persona-change", "call-handover",
                                   "bawthub", "openai-narrator", "narrator"}
    assert AuthorReference.system(MCP_ID).to_dict() == {
        "entity_type": "system", "entity_id": MCP_ID, "status": "canonical"}
    with pytest.raises(ValueError):
        AuthorReference.system("approval-continuation:other")


@pytest.mark.parametrize("author_id", [MCP_ID, SETUP_ID])
def test_caller_facing_normalizer_stays_user_or_bot(author_id):
    with pytest.raises(ValueError):
        normalize_author("system", author_id)


@pytest.mark.parametrize("pair,expected", [
    (("system", MCP_ID), AuthorReference("system", MCP_ID)),
    (("SYSTEM", HARNESS_ID.upper()), AuthorReference("system", HARNESS_ID)),
    (("user", "Nick_Fixture"), AuthorReference("user", "nick_fixture")),
    (("bot", "byte_fixture"), AuthorReference("bot", "byte_fixture")),
    ((None, None), None),
])
def test_persisted_normalizer_accepts_allowlisted_system(pair, expected):
    assert normalize_persisted_author(*pair) == expected


def test_persisted_normalizer_rejects_unknown_system_id():
    with pytest.raises(ValueError):
        normalize_persisted_author("system", "forged")


@pytest.mark.parametrize("value", [
    AuthorReference.user("user_a"), AuthorReference.bot("bot_a"),
    AuthorReference("system", "forged"), "system", None,
])
def test_require_system_author_rejects_everything_else(value):
    with pytest.raises(ValueError):
        require_system_author(value)


def test_legacy_resolver_reads_explicit_system_rows_without_db():
    rows = [{"id": "m1", "role": "user", "author_entity_type": "system",
             "author_entity_id": MCP_ID}]
    assert LegacyAuthorResolver(engine=None).resolve(rows, bot_id=BOT) == {
        "m1": AuthorReference("system", MCP_ID)}


# ---------------------------------------------------------------- readers

def test_speaker_of_system_row_is_tool_even_without_envelope():
    row = {"role": "user", "content": "plain text, no envelope",
           "author_entity_type": "system", "author_entity_id": HARNESS_ID}
    human = {"role": "user", "content": "hi", "author_entity_type": "user",
             "author_entity_id": USER_ID}
    assert speaker_of(row).kind == TOOL
    assert speaker_of({"role": "user", "content": "x",
                       "author": AuthorReference.system(MCP_ID)}).kind == TOOL
    assert speaker_of(human).kind == USER


def test_presentation_of_system_author_is_fixed_and_lookup_free():
    resolved = EntityPresentationResolver(engine=None).resolve_many(
        [AuthorReference.system(MCP_ID)])
    presentation = resolved[("system", MCP_ID)].to_dict()
    assert presentation["display_name"] == SYSTEM_AUTHORS[MCP_ID]
    assert presentation["entity_type"] == "system"
    assert presentation["status"] == "canonical"


# ---------------------------------------------------------------- writes

@pytest.fixture
def manager():
    writes = []
    result = PostgreSQLShortTermManager.__new__(PostgreSQLShortTermManager)
    result.bot_id, result.user_id = BOT, USER_ID
    result._backend = SimpleNamespace(ensure_schema=lambda: None,
                                      add_message=lambda **kwargs: writes.append(kwargs))
    result.writes = writes
    return result


@pytest.mark.parametrize("author", [
    AuthorReference.system(MCP_ID), AuthorReference.system(HARNESS_ID),
    AuthorReference.user(USER_ID), AuthorReference.bot("bot_a"), None,
])
def test_manager_stores_the_author_it_is_given(manager, author):
    manager.add_message("assistant", "envelope", session_id="s1", author=author)
    [write] = manager.writes
    assert write["author"] == author


def test_manager_refuses_an_unlisted_system_author(manager):
    with pytest.raises(ValueError):
        manager.add_message("user", "x", session_id="s1", author=AuthorReference("system", "forged"))
    assert manager.writes == []


@pytest.mark.parametrize("author_id", [MCP_ID, "forged"])
def test_client_string_authors_cannot_name_the_system(manager, author_id):
    client = MemoryClient(SimpleNamespace(), bot_id=BOT, user_id=USER_ID)
    client._manager = manager
    with pytest.raises(ValueError):
        client.add_message("user", "x", session_id="s1",
                           author_entity_type="system", author_entity_id=author_id)
    assert manager.writes == []
    client.add_message("user", "x", session_id="s1", author_entity_type="user", author_entity_id=USER_ID)
    assert manager.writes[0]["author"] == AuthorReference.user(USER_ID)
