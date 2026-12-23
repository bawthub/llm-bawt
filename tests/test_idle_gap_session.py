"""TASK-3394: one idle-gap fresh-session rule for chat and agent bots."""

from types import SimpleNamespace

from agent_bridge.maintenance import (
    is_reset_bookkeeping,
    new_command_follow_up,
    parse_new_command,
)
from llm_bawt.config_resolver import SOURCE_BOT, SOURCE_DEFAULT
from llm_bawt.models.message import Message
from llm_bawt.service.session_lifecycle import auto_new
from llm_bawt.service.session_lifecycle.auto_new import (
    fresh_session_due,
    idle_gap_due,
    idle_gap_hours,
)
from llm_bawt.service.session_lifecycle.execution import NewSessionExecution

HOUR = 3600.0


def _bot(rows, *, active="s1", gap=0.5, source=SOURCE_DEFAULT):
    backend = SimpleNamespace(
        get_active_session=lambda *a, **k: {"id": active} if active else None,
        get_session=lambda sid: None, bot_id="sample", user_id="u",
    )
    resolver = SimpleNamespace(
        resolve_scalar=lambda key, fallback=None: SimpleNamespace(value=gap, source=source),
    )
    return SimpleNamespace(
        history_manager=SimpleNamespace(messages=rows, _db_backend=backend),
        config_resolver=resolver,
    )


def _row(role, at, session="s1", db_id="x"):
    return Message(role, "hi", timestamp=at, db_id=db_id, session_id=session)


def test_parser_is_the_one_new_rule():
    assert parse_new_command("/new").follow_up is None
    assert new_command_follow_up("  /new  plan the trip ") == "plan the trip"
    assert parse_new_command("/newspaper") is None
    assert parse_new_command("say /new") is None
    assert is_reset_bookkeeping("user", "/new")
    assert not is_reset_bookkeeping("user", "/new do it")
    assert is_reset_bookkeeping("assistant", "New conversation started. Loaded skills: a.")
    assert is_reset_bookkeeping("assistant", "Session reset. Ready for a new conversation.")  # stored before TASK-3851


def test_quiet_active_session_is_due():
    bot = _bot([_row("user", 1000.0), _row("assistant", 1001.0)])
    decision = idle_gap_due(bot, gap_hours=0.5, thread_binding=None, now=1001.0 + HOUR)
    assert decision is not None and decision.reason == "idle_gap"
    assert decision.idle_seconds == HOUR


def test_inside_the_gap_is_not_due():
    bot = _bot([_row("assistant", 1000.0)])
    assert idle_gap_due(bot, gap_hours=0.5, thread_binding=None, now=1000.0 + 60) is None


def test_a_fresh_session_never_rotates_twice():
    # After a rotation the newest rows belong to the archived session.
    bot = _bot([_row("assistant", 1000.0, session="old")], active="new")
    assert idle_gap_due(bot, gap_hours=0.5, thread_binding=None, now=1000.0 + 10 * HOUR) is None


def test_a_newer_background_thread_row_does_not_mask_an_idle_session():
    rows = [_row("assistant", 1000.0), _row("assistant", 1000.0 + HOUR, session="bg")]
    bot = _bot(rows)
    assert idle_gap_due(bot, gap_hours=0.5, thread_binding=None, now=1000.0 + HOUR) is not None


def test_the_unstored_in_flight_message_is_not_the_last_activity():
    rows = [_row("assistant", 1000.0), Message("user", "now", timestamp=1000.0 + HOUR)]
    bot = _bot(rows)
    assert idle_gap_due(bot, gap_hours=0.5, thread_binding=None, now=1000.0 + HOUR) is not None


def test_explicit_thread_and_zero_gap_never_rotate():
    bot = _bot([_row("assistant", 0.0)])
    assert idle_gap_due(bot, gap_hours=0, thread_binding=None, now=10 * HOUR) is None
    assert idle_gap_due(bot, gap_hours=0.5, thread_binding={"explicit_thread": True},
                        now=10 * HOUR) is None


def test_agents_rotate_on_idle_only_when_their_own_row_sets_the_gap():
    assert idle_gap_hours(_bot([], gap=0.5), is_agent=False) == 0.5
    assert idle_gap_hours(_bot([], gap=0.5), is_agent=True) == 0.0
    assert idle_gap_hours(_bot([], gap=2, source=SOURCE_BOT), is_agent=True) == 2.0


def test_chat_bots_never_take_the_compact_trigger(monkeypatch):
    monkeypatch.setattr(auto_new, "idle_gap_due", lambda *a, **k: None)
    monkeypatch.setattr(auto_new, "auto_new_due", lambda *a, **k: "compact")
    common = dict(bot_id="b", user_id="u", thread_binding=None)
    assert fresh_session_due(None, _bot([]), backend_name="", is_agent=False, **common) is None
    assert fresh_session_due(None, _bot([]), backend_name="claude-code", is_agent=True,
                             **common) == "compact"
    assert fresh_session_due(None, _bot([]), backend_name="openclaw", is_agent=True,
                             **common) is None


class _Service:
    def __init__(self):
        self.summarized = []
        self.rotated = []

    def _maybe_summarize_on_new(self, llm_bawt, bot_id, prompt, thread_binding=None, **_):
        self.summarized.append((prompt, thread_binding))
        return True

    def _rotate_chat_session(self, llm_bawt, bot_id, *, working_memory_mode, idempotency_key=None):
        self.rotated.append(idempotency_key)
        return "s2"


def test_chat_idle_gap_runs_the_message_in_a_new_session():
    service = _Service()
    bot = _bot([_row("assistant", 1000.0)])
    request = SimpleNamespace(session_id=None, inter_bot_delivery_id=None)

    prepared = NewSessionExecution.prepare_chat(
        service, bot, request, bot_id="sample", user_id="u", user_prompt="morning!",
    )

    assert prepared.session_id == "s2"
    assert prepared.follow_up == "morning!"
    assert prepared.auto_new.reason == "idle_gap"
    assert service.summarized == [("/new", {"thread_session_id": "s1"})]
    assert service.rotated == [None]


def test_chat_inside_the_gap_keeps_its_session():
    service = _Service()
    import time

    bot = _bot([_row("assistant", time.time() - 60)])
    request = SimpleNamespace(session_id=None, inter_bot_delivery_id=None)

    assert NewSessionExecution.prepare_chat(
        service, bot, request, bot_id="sample", user_id="u", user_prompt="still here",
    ) is None
    assert service.rotated == []
