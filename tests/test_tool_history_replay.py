"""TASK-3480: past tool calls replay as structured messages, loop notes stay in place."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from llm_bawt.clients.anthropic_chat_client import AnthropicChatClient
from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.core.base import _following_assistant_id
from llm_bawt.memory import dreams
from llm_bawt.models.message import Message
from llm_bawt.service import tool_history_replay as replay
from llm_bawt.service.turn_terminal_history import project_terminal_history
from llm_bawt.tools.result_images import past_picture


def _call(row_id, name, args, result, response_id="r1", call_id=None):
    return {"id": row_id, "call_id": call_id, "tool_use_id": None, "tool_name": name,
            "arguments_json": args, "result_text": result, "response_id": response_id,
            "iteration": 1}


def _history():
    return [
        Message("system", "You are a bot."),
        Message("user", "What's the weather?"),
        Message("user", "[Tool Results]\n[weather]\nSunny", replay_assistant_id="a1"),
        Message("assistant", "It's sunny.", db_id="a1"),
        Message("user", "And earlier?"),
        Message("user", "[System note]\nUse the tool results above."),
    ]


RECORDED = {"a1": [
    _call(1, "search", '{"q": "weather"}', "found weather", call_id="call_a"),
    _call(2, "weather", '{"city": "X"}', "Sunny", response_id="r2", call_id="call_b"),
    _call(3, "clock", "not json", "x" * (replay.RESULT_CHAR_CAP + 50), response_id="r2"),
]}


def test_tagged_note_becomes_rounds_of_tool_calls_and_results():
    out = replay.replay_tool_history(_history(), lambda ids: RECORDED)

    assert [m.role for m in out] == [
        "system", "user", "assistant", "tool", "assistant", "tool", "tool",
        "assistant", "user", "user",
    ]
    assert [c["name"] for c in out[2].tool_calls] == ["search"]
    assert out[3].tool_call_id == "call_a" and out[3].content == "found weather"
    assert [c["id"] for c in out[4].tool_calls] == ["call_b", "hist_3"]
    assert out[4].tool_calls[1]["arguments"] == '{"raw": "not json"}'
    assert out[6].content.endswith("[... 50 more characters not kept]")
    assert out[7].content == "It's sunny."


def test_unrecorded_or_failing_lookup_keeps_text_note():
    history = _history()
    assert replay.replay_tool_history(history, lambda ids: {}) == history

    def boom(ids):
        raise RuntimeError("db down")

    assert replay.replay_tool_history(history, boom) == history


def test_lookup_skipped_when_nothing_tagged():
    history = [Message("user", "hi")]
    called = []
    assert replay.replay_tool_history(history, lambda ids: called.append(ids)) is history
    assert called == []


def test_following_assistant_id():
    history = [Message("system", "[Tool Results]\nx"), Message("assistant", "ok", db_id="a9"),
               Message("system", "[Tool Results]\ny")]
    assert _following_assistant_id(history, 0) == "a9"
    assert _following_assistant_id(history, 2) is None


def test_openai_keeps_notes_and_replay_in_order_not_in_system_prompt():
    client = OpenAIClient.__new__(OpenAIClient)
    client.config = SimpleNamespace(SYSTEM_MESSAGE="")
    api = client._prepare_api_messages(replay.replay_tool_history(_history(), lambda ids: RECORDED))

    assert api[0] == {"role": "system", "content": "You are a bot."}
    assert sum(m["role"] == "system" for m in api) == 1
    assert [m["role"] for m in api[1:]] == [
        "user", "assistant", "tool", "assistant", "tool", "tool", "assistant", "user", "user",
    ]
    assert api[-1]["content"].startswith("[System note]")


def test_anthropic_pairs_tool_use_with_tool_result():
    client = AnthropicChatClient.__new__(AnthropicChatClient)
    client._replay = {}
    system, turns = client._chat_turns(replay.replay_tool_history(_history(), lambda ids: RECORDED))

    assert system == "You are a bot."
    assert [t["role"] for t in turns] == ["user", "assistant", "user", "assistant", "user", "assistant", "user"]
    assert [b["type"] for b in turns[1]["content"]] == ["tool_use"]
    assert turns[2]["content"][0] == {"type": "tool_result", "tool_use_id": "call_a",
                                     "content": "found weather"}
    assert [b["type"] for b in turns[4]["content"]] == ["tool_result", "tool_result"]


def test_a_dream_told_on_request_is_not_replayed():
    told = '{"dream": "%s", "message": "Tell it now"}' % dreams.told("I carry a gate.").replace("\n", "\\n")
    calls = [_call(1, "dreams", '{"action": "dream_now"}', told, call_id="d"),
             _call(2, "clock", "{}", "noon", call_id="c")]
    out = replay.replay_tool_history(_history(), lambda ids: {"a1": calls})
    assert json.loads(out[3].content) == {"dream": dreams.TOLD_STUB, "message": "Tell it now"}
    assert out[4].content == "noon"


def test_the_saved_note_has_no_dream_told_on_request():
    note = f"[dreams]\n{dreams.told('I carry a gate.')}\n\n[dreams]\n{dreams.told('I am late.')}\n\n[clock]\nnoon"
    kept = dreams.without_told(note)
    assert kept == f"[dreams]\n{dreams.TOLD_STUB}\n\n[dreams]\n{dreams.TOLD_STUB}\n\n[clock]\nnoon"
    assert dreams.without_told(f"{dreams.TOLD_START}\nI carry a ga") == dreams.TOLD_STUB
    rows = MagicMock()
    project_terminal_history({
        "version": 1, "history_session_id": "s", "history_timestamp": 1.0, "turn_id": "t",
        "tool_context": note, "tools_message_id": "n", "completion": {"bot_id": "b"},
    }, rows)
    assert rows.insert_terminal.call_args.kwargs["content"] == f"[Tool Results]\n{kept}"


def test_a_past_result_says_it_came_with_a_picture():
    """Without it the bot decides it made up what it saw (TASK-5194)."""
    looked = {**_call(1, "vrchat", "{}", '{"asset_id": "ma_1"}', call_id="v"), "result_media_blocks": 1}
    out = replay.replay_tool_history(_history(), lambda ids: {"a1": [looked, _call(2, "clock", "{}", "noon")]})
    assert out[3].content.startswith('{"asset_id": "ma_1"}\n[This result came with 1 picture(s)')
    assert out[4].content == "noon"


def _looked(row_id, asset):
    return {**_call(row_id, "vrchat", "{}", json.dumps({"asset_id": asset}), call_id=f"v{row_id}"),
            "result_media_blocks": 1}


def _replies(count):
    """A look in the first reply and another in the second, then replies without one."""
    messages = [Message("system", "You are a bot.")]
    for n in range(1, count + 1):
        messages += [Message("user", f"question {n}"), Message("user", "[Tool Results]", replay_assistant_id=f"a{n}"),
                     Message("assistant", f"answer {n}", db_id=f"a{n}")]
    return messages


def test_only_the_newest_picture_comes_back_right_after_its_results():
    recorded = {"a1": [_looked(1, "old")], "a2": [_looked(2, "new"), _call(3, "clock", "{}", "noon")]}
    out = replay.replay_tool_history(
        _replies(2), lambda ids: recorded, lambda call: Message("user", f"picture {call['id']}"))
    assert [m.content for m in out if m.content.startswith("picture")] == ["picture 2"]
    at = next(i for i, m in enumerate(out) if m.content == "picture 2")
    assert [m.content for m in out[at - 2:at]] == ['{"asset_id": "new"}', "noon"]
    assert out[at + 1].content == "answer 2"
    assert "picture(s)" in next(m.content for m in out if '"old"' in m.content)


def test_a_picture_leaves_after_a_few_replies():
    def pictures(replies):
        out = replay.replay_tool_history(
            _replies(replies), lambda ids: {"a1": [_looked(1, "only")]}, lambda call: Message("user", "picture"))
        return [m.content for m in out].count("picture")
    assert pictures(replay.PICTURE_REPLIES) == 1
    assert pictures(replay.PICTURE_REPLIES + 1) == 0


def _past_picture(monkeypatch, asset, definition=None, read=None):
    store = MagicMock()
    store.db.get_by_id.return_value = asset
    store.read_original_as_data_url.side_effect = read or (lambda asset_id: f"data:image/webp;base64,{asset_id}")
    monkeypatch.setattr("llm_bawt.media.get_media_store", lambda: store)
    monkeypatch.setattr("llm_bawt.media.step_pictures.shown_to", lambda asset, user: asset["owner"] == user)
    return past_picture(_looked(1, "ma_" + "A" * 26), definition, "bot", "user")


def test_a_past_picture_is_loaded_only_for_a_model_and_chat_that_may_see_it(monkeypatch):
    mine = {"owner": "user", "private_bot_id": None}
    shown = _past_picture(monkeypatch, mine)
    assert shown.content_parts[0]["image_url"]["url"].endswith("ma_" + "A" * 26)
    assert _past_picture(monkeypatch, {**mine, "owner": "someone"}) is None
    assert _past_picture(monkeypatch, {**mine, "private_bot_id": "other"}) is None
    assert _past_picture(monkeypatch, None) is None
    assert _past_picture(monkeypatch, mine, {"image_input": False}) is None
    assert _past_picture(monkeypatch, mine, read=FileNotFoundError("gone")) is None
