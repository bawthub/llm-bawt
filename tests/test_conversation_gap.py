"""TASK-2722: chat bots get a fresh-conversation note after a time gap."""
from types import SimpleNamespace

from llm_bawt.core.conversation_gap import humanize_gap, previous_message_gap
from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_manifest import PROMPT_MANIFEST
from llm_bawt.core.prompt_sections import PromptSectionsMixin

NOW = 1_000_000_000.0
DAY = 86400


def _msg(role, age):
    return SimpleNamespace(role=role, timestamp=NOW - age)


def test_gap_skips_the_current_user_turn_and_non_conversation_rows():
    msgs = [_msg("user", 6 * DAY + 60), _msg("assistant", 6 * DAY),
            _msg("summary", 10), _msg("user", 0)]
    assert previous_message_gap(msgs, now=NOW) == 6 * DAY
    assert previous_message_gap([_msg("user", 0)], now=NOW) is None
    assert previous_message_gap([], now=NOW) is None


def test_history_gaps_marks_each_quiet_stretch():
    from llm_bawt.core.conversation_gap import gap_marker, history_gaps

    msgs = [_msg("user", 2 * DAY + 60), _msg("assistant", 2 * DAY),
            _msg("summary", DAY), _msg("user", 120), _msg("assistant", 60)]
    assert history_gaps(msgs, 1800) == [(3, 2 * DAY - 120)]
    assert history_gaps(msgs, 0) == []
    assert "About 3 days passed" in gap_marker(3 * DAY)


def test_humanize_gap():
    assert humanize_gap(30) == "1 minute"
    assert humanize_gap(45 * 60) == "45 minutes"
    assert humanize_gap(59 * 60 + 50) == "1 hour"
    assert humanize_gap(90 * 60) == "2 hours"
    assert humanize_gap(7 * 3600) == "7 hours"
    assert humanize_gap(6 * DAY) == "6 days"
    assert humanize_gap(21 * DAY) == "3 weeks"
    assert humanize_gap(90 * DAY) == "3 months"


def test_section_is_chat_only():
    spec = next(s for s in PROMPT_MANIFEST if s.name == "conversation_gap")
    assert spec.applies_to == ("chat",)


class _Owner(PromptSectionsMixin):
    def __init__(self, messages, threshold=6.0, bodies=None):
        self._ha_mode = False
        self.bot_id = "companion"
        self.bot = SimpleNamespace(requires_memory=False)
        self.history_manager = SimpleNamespace(messages=messages)
        self._threshold = threshold
        self._bodies = bodies or {
            "chat.conversation_gap_note": "Last talk ended {gap} ago.",
            "chat.conversation_opener": "Ask about their day.",
        }
        self.config_resolver = SimpleNamespace(resolve_body=self._resolve)

    def _resolve_setting(self, key, fallback=None):
        return self._threshold

    def _resolve(self, key, scope_type="global", scope_id=None):
        body = self._bodies.get(key)
        return None if body is None else SimpleNamespace(body=body, source="code_default")


def _render(owner):
    builder = PromptBuilder()
    owner._sec_conversation_gap(builder, "hi")
    assert builder.build() == ""  # never in the system prompt
    return owner._turn_gap_note or ""


def test_old_conversation_gets_note_and_opener(monkeypatch):
    monkeypatch.setattr("llm_bawt.core.conversation_gap.time.time", lambda: NOW)
    out = _render(_Owner([_msg("assistant", 6 * DAY), _msg("user", 0)]))
    assert out == "Last talk ended 6 days ago.\n\nAsk about their day."


def test_recent_conversation_and_disabled_threshold_get_nothing(monkeypatch):
    monkeypatch.setattr("llm_bawt.core.conversation_gap.time.time", lambda: NOW)
    recent = [_msg("assistant", 3600), _msg("user", 0)]
    assert _render(_Owner(recent)) == ""
    old = [_msg("assistant", 6 * DAY), _msg("user", 0)]
    assert _render(_Owner(old, threshold=0)) == ""
    assert _render(_Owner([_msg("user", 0)])) == ""


def test_gap_reads_stored_turns_outside_the_loaded_window(monkeypatch):
    """Regression: the previous turn is older than anything in the loaded
    window (or in another thread); the gap still comes from stored turns."""
    monkeypatch.setattr("llm_bawt.core.conversation_gap.time.time", lambda: NOW)
    owner = _Owner([_msg("summary", 60), _msg("user", 0)])
    calls = []

    def reader(*, user_id):
        calls.append(user_id)
        return [_msg("assistant", 5 * DAY), _msg("user", 0)]

    owner.history_manager.user_id = "someone"
    owner.history_manager._db_backend = SimpleNamespace(latest_conversation_rows=reader)
    assert _render(owner) == "Last talk ended 5 days ago.\n\nAsk about their day."
    assert calls == ["someone"]


def test_default_threshold_is_thirty_minutes():
    """TASK-2987: chat bots treat a 30-minute break as a fresh conversation."""
    from llm_bawt.setting_definitions import SETTING_DEFINITIONS

    assert SETTING_DEFINITIONS["conversation_gap_hours"].default == 0.5


def test_gap_note_carries_the_working_memory_list(monkeypatch):
    """TASK-2987: {working_memory} fills from the bot's list inside the same note."""
    monkeypatch.setattr("llm_bawt.core.conversation_gap.time.time", lambda: NOW)
    bodies = {"chat.conversation_gap_note": "Last talk ended {gap} ago.\n\n{working_memory}"}
    old = [_msg("assistant", 40 * 60), _msg("user", 0)]
    owner = _Owner(old, threshold=0.5, bodies=bodies)
    owner._gap_working_memory = lambda: "YOUR WORKING MEMORY: empty."
    assert _render(owner) == "Last talk ended 40 minutes ago.\n\nYOUR WORKING MEMORY: empty."
    off = _Owner(old, threshold=0.5, bodies=bodies)  # no database: working memory off
    assert _render(off) == "Last talk ended 40 minutes ago."
