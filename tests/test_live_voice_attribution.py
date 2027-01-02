"""TASK-4670: a live voice's lines never reach a bot as the bot's own words."""
from __future__ import annotations

from datetime import date
from types import SimpleNamespace

from agent_bridge.continuity import render_seed_briefing
from llm_bawt.calls.live_voice import with_narrator_checkpoint
from llm_bawt.core.base import BaseLLMBawt
from llm_bawt.mcp_server.agent_view import for_agent
from llm_bawt.mcp_server.self_tools import _format_bubbles
from llm_bawt.memory.memory_update import Stretch, build_prompt
from llm_bawt.memory.summarization import Session, format_session_for_summarization, summarize_session_heuristic
from llm_bawt.models.message import Message
from llm_bawt.service import side_chat
from llm_bawt.service.history_seed import build_context_seed
from tests.test_bounded_agent_history import _bawt, _service
from tests.test_delivery_context_prefix import _chat_bot

HEARD, SAID = "lv-" + "1" * 32, "lv-" + "2" * 32
VOICE = "OpenAI Narrator (not you, on a call)"
TO_VOICE = "User (to OpenAI Narrator on a call)"


def _rows():
    return [Message("user", "hi", timestamp=1.0, db_id="u1"), Message("assistant", "hello", timestamp=2.0, db_id="a1"),
            Message("user", "any trains?", timestamp=3.0, db_id=HEARD),
            Message("assistant", "one at nine", timestamp=4.0, db_id=SAID)]


def _dicts():
    return [{"id": m.db_id, "role": m.role, "content": m.content, "timestamp": m.timestamp} for m in _rows()]


def test_a_rebuilt_session_names_who_spoke(monkeypatch):
    bawt, backend = _bawt()
    backend.rows = _rows()
    monkeypatch.setattr(side_chat, "read_side_ids", lambda *_: set())
    seed = build_context_seed("bot", None, _service(), llm_bawt=bawt)["messages"]
    assert [m["content"] for m in seed] == ["hi", "hello", "any trains?", "one at nine"]  # stored text is untouched
    assert render_seed_briefing(seed, "BRIEFING") == (
        "BRIEFING\n\nUser: hi\n\nAssistant (you): hello\n\n"
        f"{TO_VOICE}: any trains?\n\n{VOICE}: one at nine")


def test_a_side_chats_block_names_them_inside(monkeypatch):
    bawt, backend = _bawt()
    backend.rows = _rows()
    for row in backend.rows:
        row.session_id = "side"
    monkeypatch.setattr(side_chat, "read_side_ids", lambda *_: {"side"})
    [block] = build_context_seed("bot", None, _service(), llm_bawt=bawt)["messages"]
    assert "speaker" not in block
    assert f"You: hello\n\n{TO_VOICE}: any trains?\n\n{VOICE}: one at nine" in block["content"]


def test_a_chat_bot_reads_them_as_notes_not_as_its_replies(monkeypatch):
    bot = _chat_bot(monkeypatch)
    rows = [*_rows(), Message("user", "book it", timestamp=5.0, db_id="u2")]
    bot.history_manager = SimpleNamespace(build_context_payload=lambda **_: SimpleNamespace(inline_history=rows))
    sent = BaseLLMBawt._build_context_messages(bot, "book it")
    assert [(m.role, m.content) for m in sent[-4:]] == [
        ("assistant", "hello"), ("user", f"[{TO_VOICE}] any trains?"),
        ("user", f"[{VOICE}] one at nine"), ("user", "book it")]
    assert rows[3].content == "one at nine"


def test_summaries_and_memories_are_made_from_named_speakers():
    session = Session(start_timestamp=1.0, end_timestamp=4.0, message_ids=[], messages=_dicts())
    assert format_session_for_summarization(session) == (
        "User: hi\nAssistant: hello\nUser (to OpenAI Narrator on a call): any trains?\n"
        "OpenAI Narrator (not the assistant, on a call): one at nine")
    assert "one at nine" not in summarize_session_heuristic(session)
    stretch = Stretch(0.0, 5.0, date(2026, 1, 1), "UTC", [(m.db_id, m.role, m.content) for m in _rows()])
    prompt = build_prompt("bot", "Sam", stretch, [])
    assert f"[2] you: hello\n[3] Sam (to OpenAI Narrator on a call): any trains?\n[4] {VOICE}: one at nine" in prompt


def test_the_message_tools_say_who_spoke():
    rows = for_agent(_dicts())
    assert [row.get("speaker") for row in rows] == [None, None, "user_to_live_voice", "live_voice"]
    transcript, _, _ = _format_bubbles(_dicts())
    assert f"[{VOICE} @ 1970-01-01 00:00 UTC]\none at nine" in transcript
    assert "[ASSISTANT @ 1970-01-01 00:00 UTC]\nhello" in transcript


def test_the_short_version_in_the_bots_voice_is_narrators():
    """TASK-4751"""
    row = {"id": "lv-own-" + "3" * 28, "role": "assistant", "content": "nine it is", "timestamp": 1.0}
    assert for_agent([row])[0]["speaker"] == "narrator"
    assert "[Narrator (the app, not you, on a call: short version of the written reply) @" in _format_bubbles([row])[0]


def test_resuming_narration_carries_only_the_played_words_to_the_model():
    heard, said = 'First, "a calendar".', "Keep going from where you stopped. Don't start over."
    messages = [Message("user", said)]
    request = SimpleNamespace(narrator_resume_heard=heard, voice_input=True, own_narrator=True)
    [prepared] = with_narrator_checkpoint(messages, request, bot_id="sample-bot")
    assert prepared.content.startswith(said)
    assert '"First, \\"a calendar\\"."' in prepared.content
    assert "Do not repeat the opening" in prepared.content
    assert messages[0].content == said
    request.voice_input = False
    assert with_narrator_checkpoint(messages, request, bot_id="sample-bot") is messages
    request.voice_input, request.own_narrator = True, False
    assert with_narrator_checkpoint(messages, request, bot_id="sample-bot") is messages
