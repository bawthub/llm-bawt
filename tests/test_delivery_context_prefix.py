"""TASK-2502: the fleet-delivery lineage marker rides the outbound message only."""

from types import SimpleNamespace

from llm_bawt.core.base import BaseLLMBawt


def _agent(monkeypatch):
    monkeypatch.setattr(
        "llm_bawt.prompt_registry.get_prompt_resolver",
        lambda _config: SimpleNamespace(resolve=lambda _key: None),
    )
    return SimpleNamespace(
        _assemble_system_builder=lambda _prompt: SimpleNamespace(
            build=lambda: "system", enabled_sections=[],
        ),
        config_resolver=None, config=None, debug=False,
        model_definition={"type": "agent_backend"},
        _inject_user_prefix=False, _tts_mode=False,
    )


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


def test_summary_period_is_log_only(monkeypatch):
    from llm_bawt.models.message import Message
    from llm_bawt.service.turn_lifecycle import _message_to_dict

    agent = _agent(monkeypatch)
    agent.model_definition = {"type": "chat"}
    agent.client = None
    agent.config_resolver = SimpleNamespace(resolve_config_setting=lambda key: SimpleNamespace(
        value=True if key == "session_memory_continuity" else "inline+summaries",
    ))
    agent._ha_mode = False
    agent._include_summaries = True
    agent._compaction_window = lambda _: None
    agent._turn_context_block = lambda: ""
    text = "[Previous conversation, Monday]\nProject notes"
    summary = Message("summary", text, timestamp=200, summary_start=100)
    user = Message("user", text, timestamp=300)
    agent.history_manager = SimpleNamespace(
        build_context_payload=lambda **_: SimpleNamespace(inline_history=[summary, user]),
    )
    past, current = BaseLLMBawt._build_context_messages(agent, text)[-2:]
    assert past.to_api_format() == current.to_api_format() == {"role": "user", "content": text}
    assert _message_to_dict(past) == {
        "role": "user", "content": text, "kind": "summary", "timestamp": 200, "summary_start": 100,
    }
    assert _message_to_dict(current) == {"role": "user", "content": text, "timestamp": 300}


def test_style_keywords_and_system_prompt_see_clean_body(monkeypatch):
    seen = []
    agent = _agent(monkeypatch)
    agent._assemble_system_builder = lambda prompt: (seen.append(prompt), SimpleNamespace(
        build=lambda: "system", enabled_sections=[],
    ))[1]
    BaseLLMBawt._build_context_messages(agent, "body", context_prefix="marker")
    assert seen == ["body"]
