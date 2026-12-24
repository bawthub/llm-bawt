"""TASK-2836 path B: transcript checkpoint and flip decision."""

import json

import pytest

from claude_code_bridge import secondary_fallback as sf
from claude_code_bridge.send_errors import TerminalSDKResultError
from agent_bridge.usage_exhaustion import PROXY_MARKER


@pytest.fixture
def projects(tmp_path, monkeypatch):
    monkeypatch.setattr(sf.Path, "home", classmethod(lambda cls: tmp_path), raising=False)
    import claude_code_bridge._bridge_helpers as helpers
    monkeypatch.setattr(helpers.Path, "home", classmethod(lambda cls: tmp_path), raising=False)
    root = tmp_path / ".claude" / "projects" / "proj"
    root.mkdir(parents=True)
    return root


def _write(path, *entries, mode="a"):
    with path.open(mode) as fh:
        for e in entries:
            fh.write(json.dumps(e) + "\n")


def test_classifies_native_limit_and_marker():
    assert sf.is_usage_exhausted(TerminalSDKResultError(
        "You've hit your weekly limit · resets 7pm (UTC)", status=429, credential_error=False))
    assert sf.is_usage_exhausted(TerminalSDKResultError(
        f'API Error: 429 {{"{PROXY_MARKER}": true}}', status=429, credential_error=False))
    assert not sf.is_usage_exhausted(TerminalSDKResultError(
        "Rate limited", status=429, credential_error=False))
    assert not sf.is_usage_exhausted(TerminalSDKResultError(
        "You've hit your weekly limit", status=429, credential_error=True))
    assert not sf.is_usage_exhausted(RuntimeError("You've hit your weekly limit"))


def test_repeated_identical_prompt_not_persisted_resends_prompt(projects):
    t = projects / "s1.jsonl"
    _write(t, {"type": "user", "message": "continue"}, {"type": "assistant"}, mode="w")
    mark = sf.mark_transcript("s1")
    # The failed attempt wrote nothing new (quota hit before the prompt landed).
    plan = sf.plan_flip(mark=mark, turn_session_id="s1", cli_exited=True, prompt="continue")
    assert plan == sf.FlipPlan(resume_id="s1", nudge=False)


def test_prompt_persisted_after_mark_sends_nudge(projects):
    t = projects / "s1.jsonl"
    _write(t, {"type": "user", "message": "continue"}, mode="w")
    mark = sf.mark_transcript("s1")
    _write(t, {"type": "user", "message": {"content": [{"type": "text", "text": "continue"}]}},
           {"type": "user", "message": {"content": [{"type": "tool_result"}]}})
    plan = sf.plan_flip(mark=mark, turn_session_id="s1", cli_exited=True, prompt="continue")
    assert plan.nudge is True


@pytest.mark.parametrize("row", [
    {"type": "user", "message": {"content": [{"type": "tool_result"}]}},
    {"type": "user", "message": "something else"},
    {"type": "user", "isSidechain": True, "message": "continue"},
])
def test_unproven_user_rows_fail_closed(projects, row):
    t = projects / "s1.jsonl"
    _write(t, {"type": "assistant"}, mode="w")
    mark = sf.mark_transcript("s1")
    _write(t, row)
    assert sf.plan_flip(mark=mark, turn_session_id="s1", cli_exited=True, prompt="continue") is None


def test_unparseable_tail_fails_closed(projects):
    t = projects / "s1.jsonl"
    _write(t, {"type": "assistant"}, mode="w")
    mark = sf.mark_transcript("s1")
    with t.open("a") as fh:
        fh.write("{not json\n")
    assert sf.plan_flip(mark=mark, turn_session_id="s1", cli_exited=True, prompt="hi") is None


def test_cold_start_uses_new_session_from_offset_zero(projects):
    _write(projects / "new.jsonl", {"type": "user", "message": "hi"}, mode="w")
    plan = sf.plan_flip(mark=sf.mark_transcript(None), turn_session_id="new",
                        cli_exited=True, prompt="hi")
    assert plan == sf.FlipPlan(resume_id="new", nudge=True)


def test_mark_for_other_session_does_not_flip(projects):
    _write(projects / "a.jsonl", {"type": "assistant"}, mode="w")
    _write(projects / "b.jsonl", {"type": "assistant"}, mode="w")
    mark = sf.mark_transcript("a")
    assert sf.plan_flip(mark=mark, turn_session_id="b", cli_exited=True, prompt="x") is None


@pytest.mark.parametrize("exited", [None, False])
def test_unconfirmed_exit_does_not_flip(projects, exited):
    _write(projects / "s1.jsonl", {"type": "user"}, mode="w")
    mark = sf.mark_transcript("s1")
    assert sf.plan_flip(mark=mark, turn_session_id="s1", cli_exited=exited) is None


def test_missing_mark_or_transcript_does_not_flip(projects):
    _write(projects / "s1.jsonl", {"type": "assistant"}, mode="w")
    assert sf.plan_flip(mark=None, turn_session_id="s1", cli_exited=True) is None
    cold = sf.mark_transcript(None)
    assert sf.plan_flip(mark=cold, turn_session_id="gone", cli_exited=True) is None
    assert sf.plan_flip(mark=cold, turn_session_id=None, cli_exited=True) is None


def test_egress_domain():
    assert sf.egress_domain(None) == "anthropic"
    assert sf.egress_domain("openai") == "openai"
    assert sf.egress_domain(None) != sf.egress_domain("openai")


def test_prompt_text_reads_text_blocks():
    assert sf.prompt_text(" hi ") == "hi"
    assert sf.prompt_text([{"type": "text", "text": "a"}, {"type": "image"},
                           {"type": "text", "text": "b"}]) == "a\nb"
    assert sf.prompt_text(None) == ""
