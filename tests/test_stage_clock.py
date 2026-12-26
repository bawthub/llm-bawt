"""TASK-4342: where a reply's first seconds go."""
from types import SimpleNamespace

from agent_bridge.stage_clock import StageClock
from claude_code_bridge.send_attempt import SendAttempt


def _clock(*seconds):
    ticks = iter(seconds)
    return StageClock(lambda: next(ticks))


def test_each_stage_counts_from_the_start_and_only_once():
    clock = _clock(10.0, 10.25, 11.5)
    assert clock.mark("connected") is True
    assert clock.mark("text") is True
    assert clock.mark("connected") is False
    assert str(clock) == "connected=250 text=1500"


def test_the_first_text_of_a_turn_logs_its_stages_once(caplog):
    attempt = SimpleNamespace(_clock=_clock(0.0, 0.2, 1.0, 1.1, 2.0))
    attempt._clock.mark("connected")
    events = [
        {"type": "message_start"},
        {"type": "content_block_start", "content_block": {"type": "thinking"}},
        {"type": "content_block_delta", "delta": {"type": "thinking_delta"}},
        {"type": "content_block_start", "content_block": {"type": "text"}},
        {"type": "content_block_start", "content_block": {"type": "text"}},
    ]
    with caplog.at_level("INFO", logger="claude_code_bridge.bridge"):
        for event in events:
            SendAttempt._note_first_words(attempt, event)
    lines = [r.message for r in caplog.records if "First words" in r.message]
    assert lines == ["First words, ms from CLI start: connected=200 model_answered=1000 thinking=1100 text=2000"]
