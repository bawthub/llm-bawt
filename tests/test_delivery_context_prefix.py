"""TASK-2502: the fleet-delivery lineage marker rides the outbound message only."""

from types import SimpleNamespace

import pytest

from llm_bawt.core.base import BaseLLMBawt


def _agent(monkeypatch):
    monkeypatch.setattr(
        "llm_bawt.prompts.registry.get_prompt_resolver",
        lambda _config: SimpleNamespace(resolve=lambda _key: None),
    )
    agent = SimpleNamespace(
        client=None,
        _assemble_system_builder=lambda _prompt: SimpleNamespace(
            build=lambda: "system", enabled_sections=[],
        ),
        config_resolver=None, config=None, debug=False,
        model_definition={"type": "agent_backend"},
        _inject_user_prefix=False, _tts_mode=False, _narrated=False,
    )
    agent._history_messages = lambda: BaseLLMBawt._history_messages(agent)
    return agent


def _chat_bot(monkeypatch):
    agent = _agent(monkeypatch)
    agent.model_definition = {"type": "chat"}
    agent.client = None
    agent.config_resolver = SimpleNamespace(resolve_scalar=lambda key: SimpleNamespace(
        value=True if key == "session_memory_continuity" else "inline+summaries",
    ))
    agent._ha_mode = False
    agent._include_summaries = True
    agent._compaction_window = lambda _: None
    agent._turn_context_block = lambda: ""
    return agent


def test_prefix_precedes_user_text_and_suffix_on_outbound_copy(monkeypatch):
    agent = _agent(monkeypatch)
    messages = BaseLLMBawt._build_context_messages(
        agent, "do the task", context_suffix="manifest", context_prefix='{"source":"fleet-delivery"}',
    )
    assert messages[-1].content == '{"source":"fleet-delivery"}\n\ndo the task\n\nmanifest'


def test_no_prefix_leaves_outbound_unchanged(monkeypatch):
    agent = _agent(monkeypatch)
    messages = BaseLLMBawt._build_context_messages(agent, "do the task")
    assert messages[-1].content == "do the task"


def test_chat_bot_gets_the_suffix_on_its_current_message_only(monkeypatch):
    from llm_bawt.models.message import Message

    agent = _chat_bot(monkeypatch)
    history = [Message("user", "hello", timestamp=100), Message("assistant", "hi", timestamp=101),
               Message("user", "what does it say?", timestamp=102)]
    agent.history_manager = SimpleNamespace(
        build_context_payload=lambda **_: SimpleNamespace(inline_history=list(history)),
    )
    sent = BaseLLMBawt._build_context_messages(
        agent, "what does it say?", context_suffix="file note", context_prefix="marker")
    assert sent[-1].content == "marker\n\nwhat does it say?\n\nfile note"
    assert [m.content for m in sent[-3:-1]] == ["hello", "hi"]
    # The stored messages stay clean, so later turns don't repeat the note.
    assert [m.content for m in history] == ["hello", "hi", "what does it say?"]


def test_a_dream_is_never_the_bots_own_message_nor_the_users_turn(monkeypatch):
    """TASK-4061: sent as the bot's own words, it taught the bot to write "[Dream]" blocks."""
    from llm_bawt.core.base import is_operator_turn
    from llm_bawt.models.message import Message

    agent = _chat_bot(monkeypatch)
    history = [Message("user", "bye", timestamp=100), Message("assistant", "night", timestamp=101),
               Message("assistant", "[Dream.] a gate", timestamp=30000, dream=True),
               Message("user", "morning", timestamp=60000)]
    agent.history_manager = SimpleNamespace(
        build_context_payload=lambda **_: SimpleNamespace(inline_history=list(history)),
    )
    sent = BaseLLMBawt._build_context_messages(agent, "morning")[-4:]
    assert [m.role for m in sent] == ["user", "assistant", "user", "user"]
    assert [is_operator_turn(m) for m in sent] == [True, False, False, True]
    assert sent[2].dream and sent[2].content == "[Dream.] a gate"


def test_summary_period_is_log_only(monkeypatch):
    from llm_bawt.models.message import Message
    from llm_bawt.sessions.turn_payload import message_to_dict

    agent = _chat_bot(monkeypatch)
    text = "[Previous conversation, Monday]\nProject notes"
    summary = Message("summary", text, timestamp=200, summary_start=100)
    user = Message("user", text, timestamp=300)
    agent.history_manager = SimpleNamespace(
        build_context_payload=lambda **_: SimpleNamespace(inline_history=[summary, user]),
    )
    past, current = BaseLLMBawt._build_context_messages(agent, text)[-2:]
    assert past.to_api_format() == current.to_api_format() == {"role": "user", "content": text}
    assert message_to_dict(past) == {
        "role": "user", "content": text, "kind": "summary", "timestamp": 200, "summary_start": 100,
    }
    assert message_to_dict(current) == {"role": "user", "content": text, "timestamp": 300}


def test_style_keywords_and_system_prompt_see_clean_body(monkeypatch):
    seen = []
    agent = _agent(monkeypatch)
    agent._assemble_system_builder = lambda prompt: (seen.append(prompt), SimpleNamespace(
        build=lambda: "system", enabled_sections=[],
    ))[1]
    BaseLLMBawt._build_context_messages(agent, "body", context_prefix="marker")
    assert seen == ["body"]


@pytest.mark.parametrize(("spoken", "narrated", "key"), [
    (False, False, None),
    (True, False, "chat.agent_voice_prefix"),
    (False, True, "chat.narrated_prefix"),
    (True, True, "chat.narrated_prefix"),  # a bot that always writes for voice still writes in full
])
def test_the_rules_for_a_call_are_the_ones_for_who_speaks_on_it(monkeypatch, spoken, narrated, key):
    agent = _agent(monkeypatch)
    monkeypatch.setattr("llm_bawt.prompts.registry.get_prompt_resolver", lambda _config: SimpleNamespace(
        resolve=lambda wanted: SimpleNamespace(body=f"<{wanted}>", source="default")))
    agent._tts_mode, agent._narrated = spoken, narrated
    sent = BaseLLMBawt._build_context_messages(agent, "do the task")[-1].content
    assert [name for name in ("chat.agent_voice_prefix", "chat.narrated_prefix") if f"<{name}>" in sent] == (
        [key] if key else [])
