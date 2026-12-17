"""TASK-3279: a turn that ended near the compact threshold starts the next fresh."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.service.session_lifecycle import auto_new
from llm_bawt.service.session_lifecycle.auto_new import (
    AutoNewDecision,
    auto_new_due,
    stamp_auto_new,
    trigger_ratio_reached,
)
from llm_bawt.service.session_lifecycle.execution import NewSessionExecution
from llm_bawt.setting_definitions import SETTING_DEFINITIONS


def test_settings_are_a_per_bot_switch_and_a_global_percent():
    switch = SETTING_DEFINITIONS["agent_auto_new"]
    assert switch.type == "bool" and switch.default is True and switch.applies_to == ("agent",)
    percent = SETTING_DEFINITIONS["agent_auto_new_percent"]
    assert percent.type == "int" and percent.default == 80 and percent.applies_to == ()


@pytest.mark.parametrize(("resident", "threshold", "percent", "due"), [
    (80_001, 100_000, 80, True),
    (80_000, 100_000, 80, False),
    (79_999, 100_000, 80, False),
    (90_000, 100_000, 0, False),
    (None, 100_000, 80, False),
    (90_000, 0, 80, False),
])
def test_trigger_ratio(resident, threshold, percent, due):
    assert trigger_ratio_reached(resident, threshold, percent) is due


def _fixture(monkeypatch, *, enabled=True, percent=80, resident=85_000, session="s1"):
    settings = {"agent_auto_new": enabled, "agent_auto_new_percent": percent}
    monkeypatch.setattr(
        "llm_bawt.runtime_setting_resolution.resolve_bot_runtime_setting",
        lambda _config, _bot, key, fallback=None: settings[key],
    )
    monkeypatch.setattr(
        "llm_bawt.runtime_setting_resolution.resolve_global_runtime_setting",
        lambda _config, key, fallback=None: settings[key],
    )
    health = Mock(return_value={"session_id": session, "resident_prompt_tokens": resident,
                                "usage_turn_id": "t1"})
    monkeypatch.setattr("llm_bawt.agent_context.AgentContextStore",
                        lambda _config: SimpleNamespace(health=health))
    service = SimpleNamespace(config=object())
    llm_bawt = SimpleNamespace(client=SimpleNamespace(_bot_config={"compact_threshold": 100_000}))
    return service, llm_bawt, health


def _due(service, llm_bawt, **kw):
    return auto_new_due(service, llm_bawt, bot_id="fixture", user_id="user",
                        backend_name=kw.pop("backend", "claude-code"),
                        thread_binding=kw.pop("binding", {"thread_session_id": "s1"}))


def test_due_above_the_percent(monkeypatch):
    service, llm_bawt, health = _fixture(monkeypatch)
    decision = _due(service, llm_bawt)
    assert decision == AutoNewDecision(percent_used=85, trigger_percent=80,
                                       resident_tokens=85_000, compact_threshold=100_000,
                                       usage_turn_id="t1")
    assert health.call_args.kwargs["configured_ceiling"] == 100_000


@pytest.mark.parametrize("change", [
    {"enabled": False}, {"percent": 0}, {"resident": 70_000}, {"session": "other"},
])
def test_not_due(monkeypatch, change):
    service, llm_bawt, _ = _fixture(monkeypatch, **change)
    assert _due(service, llm_bawt) is None


def test_explicit_thread_and_other_backends_never_rotate(monkeypatch):
    service, llm_bawt, health = _fixture(monkeypatch)
    assert _due(service, llm_bawt, binding={"thread_session_id": "s1", "explicit_thread": True}) is None
    assert _due(service, llm_bawt, backend="openai") is None
    health.assert_not_called()


def test_a_failed_check_keeps_the_session(monkeypatch):
    service, llm_bawt, _ = _fixture(monkeypatch)
    monkeypatch.setattr("llm_bawt.agent_context.AgentContextStore",
                        Mock(side_effect=RuntimeError("db down")))
    assert _due(service, llm_bawt) is None


def test_stamp_records_the_action_but_keeps_a_compaction():
    decision = AutoNewDecision(85, 80, 85_000, 100_000, "t1")
    stamped = stamp_auto_new({"input_tokens": 5}, decision)
    assert stamped["context_action"] == "auto_new"
    assert stamped["context_action_percent"] == 85
    compacted = {"context_action": "compact", "context_action_outcome": "success"}
    assert stamp_auto_new(compacted, decision) is compacted
    assert stamp_auto_new({"input_tokens": 5}, None) == {"input_tokens": 5}


def test_a_chat_client_usage_carries_the_idle_gap_action():
    """TASK-3394: chat usage comes from the client at finalize, not a usage event."""
    from llm_bawt.service.turn_stream_finalize import TurnStreamFinalizer

    decision = AutoNewDecision(0, 0, 0, 0, None, reason="idle_gap")
    client = SimpleNamespace(get_token_usage=lambda: {"input_tokens": 900})
    svc = SimpleNamespace(_resolve_turn_token_usage=lambda llm, explicit: explicit or client.get_token_usage())
    ctx = SimpleNamespace(svc=svc, llm_bawt=SimpleNamespace(client=client),
                          token_usage_holder=[None], auto_new=decision)
    finalizer = TurnStreamFinalizer(ctx, publish_event_direct=Mock(), enrich_attachment_refs=Mock())
    usage = finalizer._usage_so_far()
    assert usage["context_action"] == "auto_new"
    assert usage["context_action_reason"] == "idle_gap"
    assert usage["input_tokens"] == 900
    ctx.auto_new = None
    assert "context_action" not in finalizer._usage_so_far()


def test_every_stream_terminal_write_uses_the_stamped_usage():
    """The holder is empty for chat clients; a raw holder write drops the stamp."""
    import inspect

    from llm_bawt.service.turn_stream_finalize import TurnStreamFinalizer

    source = inspect.getsource(TurnStreamFinalizer._finalize)
    assert "token_usage=ctx.token_usage_holder[0]," not in source


def test_due_turn_runs_as_configured_new_with_the_message_unchanged(monkeypatch):
    events = []
    decision = AutoNewDecision(85, 80, 85_000, 100_000, "t1")
    monkeypatch.setattr(auto_new, "auto_new_due", lambda *_a, **_kw: decision)
    service = SimpleNamespace(
        _maybe_summarize_on_new=Mock(side_effect=lambda *_a, **kw: events.append(
            ("summary", kw["thread_binding"]["thread_session_id"]))),
        _maybe_rotate_agent_session=Mock(side_effect=lambda *_a, **kw: (
            events.append(("rotate", kw.get("force"))) or "new-thread")),
        _resolve_active_thread_binding=Mock(return_value={"thread_session_id": "new-thread"}),
    )
    monkeypatch.setattr("llm_bawt.service.routes.history.maybe_build_session_seed",
                        lambda *_a, **_kw: events.append(("seed",)) or ["seed"])
    monkeypatch.setattr("llm_bawt.house_lease.evict_for_reset", lambda *_a, **_kw: None)
    result = NewSessionExecution.prepare_agent(
        service, SimpleNamespace(config_resolver=None), SimpleNamespace(),
        bot_id="fixture", model_alias="model", user_prompt="What next?",
        thread_binding={"thread_session_id": "old-thread"}, delivery_id=None,
        backend_name="codex",
    )
    assert events == [("summary", "old-thread"), ("seed",), ("rotate", True)]
    assert result.bridge_reset_action == "reset_follow_up"
    assert result.bridge_prompt is None
    assert result.thread_binding == {"thread_session_id": "new-thread"}
    assert result.auto_new is decision


@pytest.mark.parametrize("prompt", ["/compact", "/new"])
def test_commands_and_deliveries_skip_the_check(monkeypatch, prompt):
    check = Mock(return_value=None)
    monkeypatch.setattr(auto_new, "auto_new_due", check)
    service = SimpleNamespace(_maybe_summarize_on_new=Mock(), _maybe_rotate_agent_session=Mock(return_value=None),
                              _resolve_active_thread_binding=Mock(return_value=None))
    monkeypatch.setattr("llm_bawt.service.routes.history.maybe_build_session_seed",
                        lambda *_a, **_kw: None)
    monkeypatch.setattr("llm_bawt.house_lease.evict_for_reset", lambda *_a, **_kw: None)
    NewSessionExecution.prepare_agent(
        service, SimpleNamespace(config_resolver=None), SimpleNamespace(),
        bot_id="fixture", model_alias="model", user_prompt=prompt,
        thread_binding={"thread_session_id": "old"}, delivery_id=None, backend_name="codex",
    )
    check.assert_not_called()


def _real_seed_fixture(monkeypatch, events):
    import llm_bawt.service.routes.history_seed as history_seed

    monkeypatch.setattr(history_seed, "build_context_seed",
                        lambda *_a, **_kw: {"messages": [{"role": "user", "content": "carried"}]})
    monkeypatch.setattr("llm_bawt.utils.history.effective_history_scope",
                        lambda *_a, **_kw: "inline+summaries")
    monkeypatch.setattr("llm_bawt.house_lease.evict_for_reset", lambda *_a, **_kw: None)
    return SimpleNamespace(
        _maybe_summarize_on_new=Mock(return_value=True),
        _maybe_rotate_agent_session=Mock(side_effect=lambda *_a, **kw: (
            events.append(("rotate", kw.get("force"))) or "new-thread")),
        _resolve_active_thread_binding=Mock(return_value={"thread_session_id": "new-thread"}),
    )


@pytest.mark.parametrize("backend", ["claude-code", "codex"])
def test_auto_rotation_of_a_warm_session_carries_the_real_seed(monkeypatch, backend):
    events = []
    decision = AutoNewDecision(85, 80, 85_000, 100_000, "t1")
    monkeypatch.setattr(auto_new, "auto_new_due", lambda *_a, **_kw: decision)
    service = _real_seed_fixture(monkeypatch, events)
    llm = SimpleNamespace(config_resolver=None, bot=SimpleNamespace(agent_backend=backend))
    result = NewSessionExecution.prepare_agent(
        service, llm, SimpleNamespace(),
        bot_id="fixture", model_alias="model", user_prompt="What next?",
        thread_binding={"thread_session_id": "old", "thread_resume_id": "sdk-old"},
        delivery_id=None, backend_name=backend,
    )
    assert result.seed_messages == [{"role": "user", "content": "carried"}]
    assert result.bridge_prompt is None
    assert events == [("rotate", True)]


def _delivery_service(producer):
    record = SimpleNamespace(metadata={"_request_identity_producer": producer})
    return SimpleNamespace(_inter_bot_dispatcher=SimpleNamespace(
        store=SimpleNamespace(get=lambda _id: record)))


def _prepare_delivery_turn(monkeypatch, service, *, policy=None):
    service._maybe_summarize_on_new = Mock()
    service._maybe_rotate_agent_session = Mock(return_value=None)
    service._resolve_active_thread_binding = Mock(return_value=None)
    monkeypatch.setattr("llm_bawt.service.routes.history.maybe_build_session_seed",
                        lambda *_a, **_kw: None)
    monkeypatch.setattr("llm_bawt.house_lease.evict_for_reset", lambda *_a, **_kw: None)
    return NewSessionExecution.prepare_agent(
        service, SimpleNamespace(config_resolver=None),
        SimpleNamespace(inter_bot_delivery_id="d1", inter_bot_session_policy=policy),
        bot_id="fixture", model_alias="model", user_prompt="hello",
        thread_binding={"thread_session_id": "old"}, delivery_id=None, backend_name="codex",
    )


# TASK-3303: the requirement is "any turn that ends > 80%"; only retries, setup and
# maintenance (and a caller's explicit session policy) keep the session.
@pytest.mark.parametrize(("producer", "checked"), [
    ("ordinary", True), ("bot", True), ("schedule", True),
    ("retry", False), ("setup", False), ("maintenance", False), (None, False),
])
def test_every_turn_source_but_retries_and_setup_is_checked(monkeypatch, producer, checked):
    check = Mock(return_value=None)
    monkeypatch.setattr(auto_new, "auto_new_due", check)
    _prepare_delivery_turn(monkeypatch, _delivery_service(producer))
    assert check.called is checked


def test_an_explicit_session_policy_is_not_overridden(monkeypatch):
    check = Mock(return_value=None)
    monkeypatch.setattr(auto_new, "auto_new_due", check)
    _prepare_delivery_turn(monkeypatch, _delivery_service("bot"), policy="continue")
    assert not check.called


DECISION = AutoNewDecision(percent_used=85, trigger_percent=80, resident_tokens=85_000,
                           compact_threshold=100_000, usage_turn_id="t1")


def test_a_delivery_turn_rotates_keyed_to_its_delivery(monkeypatch):
    monkeypatch.setattr(auto_new, "auto_new_due", Mock(return_value=DECISION))
    service = _delivery_service("bot")
    result = _prepare_delivery_turn(monkeypatch, service)
    rotate = service._maybe_rotate_agent_session.call_args
    assert rotate.kwargs["delivery_id"] == "d1" and rotate.kwargs["force"] is True
    assert result.auto_new == DECISION
    assert result.bridge_reset_action == "reset_follow_up"


def test_a_redispatched_delivery_replays_its_reset_from_the_predecessor(monkeypatch):
    due = Mock(return_value=None)
    monkeypatch.setattr(auto_new, "auto_new_due", due)
    replay = Mock(return_value=({"thread_session_id": "archived"}, DECISION))
    monkeypatch.setattr(auto_new, "replayed_auto_new", replay)
    service = _delivery_service("bot")
    result = _prepare_delivery_turn(monkeypatch, service)
    assert not due.called
    assert replay.call_args.kwargs["delivery_id"] == "d1"
    summarized = service._maybe_summarize_on_new.call_args.kwargs["thread_binding"]
    assert summarized == {"thread_session_id": "archived"}
    assert service._maybe_rotate_agent_session.call_args.kwargs["delivery_id"] == "d1"
    assert result.auto_new == DECISION


def test_replay_reads_the_archived_predecessor(monkeypatch):
    monkeypatch.setattr("llm_bawt.service.agent_new_rotation.delivery_new_predecessor",
                        lambda *_a, **_kw: "archived")
    session = {"session_metadata": {"context_stats": {"usage": {"resident_tokens": 90_000}}}}
    llm = SimpleNamespace(
        client=SimpleNamespace(_bot_config={"compact_threshold": 100_000}),
        history_manager=SimpleNamespace(_db_backend=SimpleNamespace(get_session=lambda _s: session)),
    )
    service = SimpleNamespace(_resolve_thread_sdk_key=lambda _l, binding, _b: {**binding, "sdk": "k"})
    binding, decision = auto_new.replayed_auto_new(
        service, llm, bot_id="fixture", user_id="user", delivery_id="d1", backend_name="codex",
    )
    assert binding == {"thread_session_id": "archived", "sdk": "k"}
    assert decision.percent_used == 90 and decision.resident_tokens == 90_000


def test_no_replay_without_a_keyed_successor(monkeypatch):
    monkeypatch.setattr("llm_bawt.service.agent_new_rotation.delivery_new_predecessor",
                        lambda *_a, **_kw: None)
    assert auto_new.replayed_auto_new(
        SimpleNamespace(), SimpleNamespace(), bot_id="b", user_id="u",
        delivery_id="d1", backend_name="codex",
    ) is None
