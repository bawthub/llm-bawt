"""TASK-4241: a live call moves to another bot with a note, and never by a guess."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from agent_bridge.content_provenance import write_kind
from cryptography.fernet import Fernet
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from llm_bawt.calls import handover as call_handover
from llm_bawt.bot_access import BotAccessError
from llm_bawt.calls.handover import (
    MAX_NOTE, HandoverTicket, apply_ticket, clean_note, handover_author, match_bot, opening_text,
    turn_messages, with_handover_note,
)
from llm_bawt.mcp_server import call_tools
from llm_bawt.service.schemas import CallHandover, ChatCompletionRequest

NOTE = "We were picking paint for the porch."


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    key = Fernet(Fernet.generate_key())
    monkeypatch.setattr("llm_bawt.providers.crypto._get_fernet", lambda: key)
    # The shipped prompt text, without a registry.
    from llm_bawt.prompts.text import usable_text
    monkeypatch.setattr("llm_bawt.prompts.text.prompt_text",
                        lambda key, bot=None, variables=None, **_: usable_text(key, None, variables))


def _ticket(**changes) -> HandoverTicket:
    return HandoverTicket(**{"to_bot": "beta", "user_id": "sample", "from_name": "Alpha", "note": NOTE, **changes})


def _request(content="", **fields) -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[{"role": "user", "content": content}], bot_id="beta", **fields)


def _apply(request) -> bool:
    return apply_ticket(request, bot_id="beta", user_id="Sample")


def test_a_ticket_opens_only_for_its_bot_and_user(monkeypatch):
    token = _ticket().mint()
    assert HandoverTicket.open(token, to_bot="Beta", user_id="SAMPLE") == _ticket()
    assert HandoverTicket.open(token, to_bot="alpha", user_id="sample") is None
    assert HandoverTicket.open(token, to_bot="beta", user_id="other") is None
    assert HandoverTicket.open("not-a-ticket", to_bot="beta", user_id="sample") is None
    monkeypatch.setattr(call_handover, "TICKET_SECONDS", -1)
    assert HandoverTicket.open(token, to_bot="beta", user_id="sample") is None


def test_a_blank_first_message_is_written_by_the_app():
    request = _request(call_handover_ticket=_ticket().mint())
    assert _apply(request)
    assert request.messages[-1].content == f"Alpha passed you this call. {NOTE}"
    assert request.call_handover_ticket is None and request.call_handover.opening
    assert handover_author(request.call_handover).to_dict()["entity_type"] == "system"


def test_the_callers_own_words_stay_theirs_and_carry_the_note_outbound_only():
    request = _request("What about blue?", call_handover_ticket=_ticket().mint())
    assert _apply(request)
    assert request.messages[-1].content == "What about blue?"
    assert handover_author(request.call_handover) is None
    suffix = with_handover_note(request.call_handover, "beta", "earlier note")
    assert suffix.startswith("earlier note\n\n") and NOTE in suffix and "Alpha" in suffix


def test_a_bare_ticket_says_nothing_about_who_passed_the_call():
    assert opening_text(_ticket().bare()) == "This call was moved to you."
    request = _request("Hi", call_handover_ticket=_ticket().bare().mint())
    assert _apply(request)
    assert with_handover_note(request.call_handover, "beta", None) is None


def test_a_bad_ticket_never_loses_the_callers_words_but_refuses_an_empty_message():
    spoken = _request("Hello?", call_handover_ticket="bad")
    assert _apply(spoken) and spoken.call_handover is None
    assert not _apply(_request(call_handover_ticket="bad"))


def test_a_queued_request_keeps_the_handover_and_a_caller_cannot_set_it():
    request = _request(call_handover_ticket=_ticket().mint())
    _apply(request)
    replayed = ChatCompletionRequest.model_validate(request.model_dump(exclude_none=True))
    assert replayed.call_handover == request.call_handover
    # The steer path reads the stored payload itself.
    stored = request.model_dump(exclude_none=True)["call_handover"]
    assert handover_author(stored) == handover_author(request.call_handover)
    assert with_handover_note(stored, "beta", None) == with_handover_note(request.call_handover, "beta", None)

    forged = _request("x", call_handover=CallHandover(opening=True))
    forged.drop_server_fields()
    assert forged.call_handover is None


def test_notes_are_one_short_line():
    assert clean_note("  two\n lines ") == "two lines"
    assert clean_note(" ") is None and len(clean_note("a" * 900)) == MAX_NOTE


def test_names_match_exactly_or_not_at_all():
    names = {"beta": "Beta Bot", "gamma": None, "beta-bot": "Other"}
    assert match_bot("GAMMA", names) == ["gamma"]
    assert match_bot("gama", names) == [] and match_bot("  ", names) == []
    assert match_bot("beta bot", names) == ["beta", "beta-bot"]


def test_a_turn_that_read_a_web_page_cannot_move_a_call():
    assert write_kind("call_switch", {}) == "call"


NAMES = {"alpha": "Alpha", "beta": "Beta", "hidden": "Hidden"}


@pytest.fixture
def tool(monkeypatch):
    state = SimpleNamespace(private=frozenset({"hidden"}), sent=[], answer={"moved": True}, message_id="m1", caller="alpha")
    monkeypatch.setattr(call_tools, "signed_caller", lambda: SimpleNamespace(bot_id=state.caller, user_id="sample"))
    monkeypatch.setattr(call_tools, "current_turn_trigger_message_id", lambda *_: state.message_id)
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _config: None)
    monkeypatch.setattr(call_tools, "turn_messages", lambda _engine, _bot, trigger: [trigger, "m2"])
    monkeypatch.setattr(call_tools, "display_names", lambda _engine, slugs: {s: NAMES[s] for s in slugs})

    class Resolver:
        def __init__(self, _engine):
            pass

        def resolve_sync(self, _caller):
            return SimpleNamespace(partitions=NAMES, private_bots=state.private,
                                   readable_bots=frozenset(NAMES) - state.private)

    async def send(body):
        state.sent.append(body)
        if isinstance(state.answer, Exception):
            raise state.answer
        return state.answer

    monkeypatch.setattr(call_tools, "BotPolicyResolver", Resolver)
    monkeypatch.setattr(call_tools, "_request_switch", send)
    state.call = lambda **args: asyncio.run(call_tools.call_switch(**{"to_bot": "Beta", **args}))
    return state


def _opened(body, key="ticket"):
    return HandoverTicket.open(body[key], to_bot=body["to_bot"], user_id="sample")


def test_the_tool_sends_the_note_and_the_message_that_asked(tool):
    assert tool.call(note=NOTE)["moved"]
    body, = tool.sent
    assert (body["from_bot"], body["to_bot"], body["message_ids"]) == ("alpha", "beta", ["m1", "m2"])
    assert _opened(body) == _ticket()
    assert _opened(body, "bare_ticket") == _ticket().bare()


@pytest.mark.parametrize("caller,target", [("alpha", "hidden"), ("hidden", "beta")])
def test_no_note_passes_to_or_from_a_private_bot(tool, caller, target):
    tool.caller = caller
    assert tool.call(to_bot=target, note=NOTE)["moved"]
    ticket = _opened(tool.sent[0])
    assert ticket.note is None and ticket.from_name is None


def test_only_the_users_own_messages_count_as_asked_in_the_turn():
    engine = create_engine("sqlite://", poolclass=StaticPool)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE messages (id, bot_id, role, author_entity_type, "
                          "interrupt_source_message_id, timestamp)"))
        for row in [("m2", "alpha", "user", "user", "m1", 2), ("bot", "alpha", "user", "bot", "m1", 3),
                    ("other", "beta", "user", "user", "m1", 4), ("later", "alpha", "user", "user", None, 5)]:
            conn.execute(text("INSERT INTO messages VALUES (:a,:b,:c,:d,:e,:f)"), dict(zip("abcdef", row)))
    assert turn_messages(engine, "alpha", "m1") == ["m1", "m2"]


def test_an_unknown_name_asks_and_never_lists_a_private_bot(tool):
    result = tool.call(to_bot="Bety")
    assert not result["moved"] and result["bots"] == ["Beta"] and not tool.sent
    assert "hidden" not in str(result).lower()


def test_nothing_moves_for_itself_an_unsigned_turn_or_an_unverified_caller(tool, monkeypatch):
    assert not tool.call(to_bot="alpha")["moved"]
    tool.message_id = None
    assert not tool.call()["moved"]

    def refuse():
        raise BotAccessError("caller_unverified")

    monkeypatch.setattr(call_tools, "signed_caller", refuse)
    assert tool.call()["error"] == "caller_unverified"
    assert not tool.sent


@pytest.mark.parametrize("answer", [
    {"moved": False, "reason": "page_unavailable"}, {"moved": False, "reason": "new"}, RuntimeError("down")])
def test_a_refused_move_tells_the_bot_it_still_has_the_call(tool, answer):
    tool.answer = answer
    result = tool.call()
    assert not result["moved"] and "still with you" in result["message"]


@pytest.mark.parametrize("sessions, live", [
    ([{"user_id": "Sample", "bot_id": "ada"}], True),
    ([{"user_id": "other", "bot_id": "ada"}, {"user_id": "sample", "bot_id": "max"}], False),
    ([{"user_id": None, "bot_id": None}], False), ([], False), (RuntimeError("down"), False),
])
def test_a_live_call_is_the_users_own_with_that_bot(monkeypatch, sessions, live):
    async def server(method, path, *, seconds, body=None):
        assert (method, path) == ("GET", "sessions")
        if isinstance(sessions, Exception):
            raise sessions
        return {"sessions": sessions}

    monkeypatch.setattr(call_tools, "_voice_server", server)
    assert asyncio.run(call_tools.on_call("sample", "Ada")) is live
