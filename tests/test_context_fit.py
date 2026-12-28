"""TASK-4641: a chat moved to a model it no longer fits starts over from its own history."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_bridge.context_limits import (
    AGENT_BASE_TOKENS,
    compact_point,
    largest_agent_seed,
    largest_prompt,
)
from llm_bawt.service import history_seed
from llm_bawt.service.session_lifecycle import context_fit
from llm_bawt.service.session_lifecycle.auto_new import MODEL_WINDOW
from llm_bawt.service.session_lifecycle.execution import NewSessionExecution

SMALL = 32_768


def _usage(tokens, **extra):
    return json.dumps({"resident_tokens": tokens, **extra})


def test_the_newest_measured_turn_gives_the_size():
    assert context_fit.last_measured_size([_usage(45_046), _usage(16_000)]) == 45_046
    # Failed turns, unmeasured resets and bad rows say nothing; a compacted turn does.
    assert context_fit.last_measured_size(
        [None, "{bad", _usage(900, usage_status="estimated"), _usage(9_429, context_action="compact"),
         _usage(45_046)]) == 9_429
    assert context_fit.last_measured_size([]) == 0


def _refit(monkeypatch, *, size=45_046, window=SMALL, message="hi", backend="claude-code", **binding):
    monkeypatch.setattr(context_fit, "_transcript_size", size if callable(size) else lambda *_a, **_k: size)
    llm = SimpleNamespace(
        client=SimpleNamespace(_bot_config={"context_window": window}),
        history_manager=SimpleNamespace(_db_backend=SimpleNamespace(
            get_session=lambda _s: {"session_metadata": {"side_of": "main"}})))
    service = SimpleNamespace(config=object(), _turn_log_store=SimpleNamespace(engine=None))
    given = {"thread_session_id": "s1", "thread_resume_id": "sdk-1", **binding}
    return given, *context_fit.refit_to_model(
        service, llm, given, bot_id="sample", user_id="user", backend_name=backend, message=message)


@pytest.mark.parametrize("extra", [{}, {"explicit_thread": True}])
def test_a_chat_past_the_window_drops_its_transcript_and_keeps_its_thread(monkeypatch, extra):
    _, binding, decision = _refit(monkeypatch, **extra)
    assert binding == {"thread_session_id": "s1", "transcript_released": True, **extra}
    assert decision.reason == MODEL_WINDOW and decision.resident_tokens == 45_046


@pytest.mark.parametrize("change", [
    {"size": 20_000}, {"size": 0}, {"window": 200_000}, {"window": 0}, {"backend": "openclaw"},
    {"size": Mock(side_effect=RuntimeError("db down"))},
])
def test_a_chat_that_fits_or_cannot_be_measured_is_resumed(monkeypatch, change):
    given, binding, decision = _refit(monkeypatch, **change)
    assert binding is given and decision is None


def test_the_new_message_counts(monkeypatch):
    assert _refit(monkeypatch, size=24_000)[2] is None
    assert _refit(monkeypatch, size=24_000, message="word " * 4_000)[2] is not None


def test_a_side_chat_starts_from_history_when_the_main_chat_is_too_big(monkeypatch):
    monkeypatch.setattr("llm_bawt.service.side_chat.latest_message_id", lambda *_a: "m9")
    asked = []
    _, binding, _ = _refit(
        monkeypatch, size=lambda *_a, **k: asked.append(k["session_id"]) or 45_046,
        fork_session=True, lane="side")
    assert asked == ["main"]
    assert binding == {"thread_session_id": "s1", "lane": "side",
                       "fork_from": {"session_id": "main", "at_message_id": "m9"}}


@pytest.mark.parametrize("prompt", ["What next?", "/compact"])
def test_the_turn_is_seeded_from_its_own_thread_without_rotating(monkeypatch, prompt):
    seeds = []
    monkeypatch.setattr(context_fit, "_transcript_size", lambda *_a, **_k: 45_046)
    monkeypatch.setattr("llm_bawt.service.session_lifecycle.auto_new.fresh_session_due",
                        lambda *_a, **_k: None)
    monkeypatch.setattr(history_seed, "build_context_seed", lambda *_a, **kw: (
        seeds.append(kw) or {"messages": [{"role": "user", "content": "recent"}]}))
    service = SimpleNamespace(
        config=object(), _maybe_summarize_on_new=Mock(),
        _maybe_rotate_agent_session=Mock(return_value=False))
    llm = SimpleNamespace(
        user_id="user", config_resolver=None, bot=SimpleNamespace(agent_backend="claude-code"),
        client=SimpleNamespace(_bot_config={"context_window": SMALL}))
    result = NewSessionExecution.prepare_agent(
        service, llm, SimpleNamespace(), bot_id="sample", model_alias="model", user_prompt=prompt,
        thread_binding={"thread_session_id": "s1", "thread_resume_id": "sdk-1"},
        delivery_id=None, backend_name="claude-code")
    assert result.seed_messages == [{"role": "user", "content": "recent"}]
    assert seeds[0]["session_id"] == "s1"
    assert "thread_resume_id" not in result.thread_binding
    assert result.auto_new.reason == MODEL_WINDOW and result.bridge_reset_action is None
    service._maybe_summarize_on_new.assert_not_called()


@pytest.mark.parametrize("window", [32_768, 65_536, 131_072, 1_000_000])
def test_a_seeded_session_starts_below_the_compact_point(window):
    seed = largest_agent_seed(window)
    assert AGENT_BASE_TOKENS + seed < compact_point(window) < largest_prompt(window) < window


def test_only_agent_seeds_leave_room_for_agent_instructions():
    def budget(backend):
        llm = SimpleNamespace(bot=SimpleNamespace(agent_backend=backend),
                              client=SimpleNamespace(_bot_config={"compact_threshold": 200_000}))
        return history_seed._seed_budget(llm, 28_672, 4_096, SMALL)

    assert budget("claude-code") == 3_468
    assert budget("") == 28_672
