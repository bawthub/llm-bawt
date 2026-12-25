"""TASK-2733: a persona switch appends one marker at the switch point."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from llm_bawt.message_authorship import PERSONA_CHANGE_AUTHOR_ID, is_visible_message
from llm_bawt.models.message import Message
from llm_bawt.persona_markers import (
    CHANGE_PROMPT_KEY,
    OFF_PROMPT_KEY,
    append_persona_markers,
    is_persona_marker,
    render_marker,
)
from llm_bawt.memory.history import HistoryManager

TEMPLATES = {
    CHANGE_PROMPT_KEY: "Now be {persona}:\n{persona_prompt}\nFollow it.",
    OFF_PROMPT_KEY: "Persona off. Be yourself.",
}
CHICKEN = {"title": "Chicken", "body": "Only cluck {like} a chicken."}


def _templates(key, _bot):
    return TEMPLATES[key]


def test_marker_names_the_persona_and_carries_its_text_verbatim():
    text = render_marker(CHICKEN, "sample", _templates)
    assert text.splitlines()[0] == "[Persona change: Chicken]"
    assert "Now be Chicken:\nOnly cluck {like} a chicken.\nFollow it." in text


def test_off_marker_and_empty_prompt():
    assert render_marker(None, "sample", _templates).startswith("[Persona change: off]\nPersona off.")
    assert render_marker(None, "sample", lambda *_: "  ") is None


def _conn(personas: dict, sessions: list[str]):
    """A connection double answering the persona lookup and open sessions."""
    conn = MagicMock()
    inserts = []

    def execute(statement, params):
        sql = str(statement)
        result = MagicMock()
        if "FROM prompt_templates" in sql:
            row = personas.get(params["id"])
            result.mappings.return_value.first.return_value = row
        elif "FROM sessions" in sql:
            result.scalars.return_value = iter(sessions)
        elif "INSERT INTO messages" in sql:
            inserts.append(params)
        return result

    conn.execute.side_effect = execute
    return conn, inserts


PERSONAS = {
    155: {"key": "persona.chicken", "title": "Chicken", "category": "persona", "body": "Cluck."},
    156: {"key": "persona.pirate", "title": "Pirate", "category": "persona", "body": "Arr."},
    157: {"key": "persona.blank", "title": "Blank", "category": "persona", "body": "  "},
}


def test_switch_on_marks_each_open_conversation_once():
    conn, inserts = _conn(PERSONAS, ["s1", "s2"])
    assert append_persona_markers(conn, bot_id="sample", before_id=None, after_id=155,
                                  template_for=_templates) == 2
    assert [p["session"] for p in inserts] == ["s1", "s2"]
    assert all(p["author"] == PERSONA_CHANGE_AUTHOR_ID for p in inserts)
    assert inserts[0]["content"].startswith("[Persona change: Chicken]")


def test_change_and_off_are_marked_but_no_effective_change_is_not():
    conn, inserts = _conn(PERSONAS, ["s1"])
    append_persona_markers(conn, bot_id="sample", before_id=155, after_id=156, template_for=_templates)
    append_persona_markers(conn, bot_id="sample", before_id=156, after_id=None, template_for=_templates)
    # A blank persona falls back to the bot's own prompt: same as off.
    append_persona_markers(conn, bot_id="sample", before_id=None, after_id=157, template_for=_templates)
    assert [p["content"].splitlines()[0] for p in inserts] == [
        "[Persona change: Pirate]", "[Persona change: off]"]


def test_a_failed_write_never_blocks_the_persona_change():
    conn, _ = _conn(PERSONAS, ["s1"])
    original = conn.execute.side_effect

    def failing(statement, params):
        if "INSERT INTO messages" in str(statement):
            raise RuntimeError("no partition")
        return original(statement, params)

    conn.execute.side_effect = failing
    assert append_persona_markers(conn, bot_id="sample", before_id=None, after_id=155,
                                  template_for=_templates) == 0
    conn.begin_nested.return_value.rollback.assert_called_once()


def _history(messages):
    config = SimpleNamespace(HISTORY_FILE=None, SYSTEM_MESSAGE="base")
    manager = HistoryManager(client=MagicMock(), config=config, bot_id="sample",
                             settings_getter=lambda _k, fallback: fallback)
    manager.messages = messages
    return manager


MARKER = Message(role="system", content="[Persona change: Chicken]\nCluck.", timestamp=3.0)
PLAIN_SYSTEM = Message(role="system", content="base prompt", timestamp=0.5)
CONVERSATION = [
    PLAIN_SYSTEM,
    Message(role="user", content="hi", timestamp=1.0),
    Message(role="assistant", content="hello there", timestamp=2.0),
    MARKER,
    Message(role="user", content="hi again", timestamp=4.0),
]


def test_chat_history_keeps_the_marker_at_its_place():
    payload = _history(list(CONVERSATION)).build_context_payload(delivery="inline")
    assert [m.content for m in payload.inline_history] == [
        "hi", "hello there", MARKER.content, "hi again"]


def test_agent_seed_carries_no_marker():
    payload = _history(list(CONVERSATION)).build_context_payload(delivery="seed")
    assert MARKER not in payload.seed_messages


def test_marker_detection_and_visibility():
    assert is_persona_marker(MARKER)
    assert is_persona_marker({"role": "system", "content": MARKER.content})
    assert not is_persona_marker(Message(role="user", content=MARKER.content))
    assert is_visible_message({"role": "system", "author": {
        "entity_type": "system", "entity_id": PERSONA_CHANGE_AUTHOR_ID}})
    assert not is_visible_message({"role": "system", "author_entity_type": None})
    assert not is_visible_message({"role": "summary"})
    assert is_visible_message({"role": "user"})


def test_outbound_marker_copy_is_not_the_operator_turn():
    from llm_bawt.core.base import is_operator_turn

    assert is_operator_turn(Message(role="user", content="hi"))
    assert not is_operator_turn(Message(role="user", content=MARKER.content))
    assert not is_operator_turn(Message(role="assistant", content="hi"))
