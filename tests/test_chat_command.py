"""One definition of ``chat.send``: what is sent is what every bridge reads."""

from dataclasses import fields as dataclass_fields

import pytest

from agent_bridge.chat_command import ChatSendCommand
from agent_bridge.continuity import SeedFraming

FULL = dict(
    session_key="sample:operator", message="hi", request_id="r1",
    attachments=[{"mimeType": "text/plain", "content": "aGk=", "filename": "a.txt"}],
    history=[{"role": "user", "content": "earlier"}],
    system_prompt="be brief", system_prompt_delivery="now", model="sample-model",
    backend="codex", bot_id="sample", user_id="operator", trigger_message_id="m1",
    effort="high", max_turns=4, subagent_model="small", disallowed_tools=["WebFetch"],
    inject_messages=[{"role": "user", "content": "seed"}],
    inject_seed_framing=SeedFraming("Earlier:", "Understood."),
    bridge_reset_action="reset_follow_up", reset_skills={"refs": ["git-commits"], "tokens": 1200},
    context_window=200_000, compact_threshold=150_000, responses_transport="lite_ws",
    openrouter_provider={"order": ["openai"]}, local_base_url="http://localhost:11434",
    responses_strict_tools=True, responses_apply_patch="freeform", mcp_tool_timeout_ms=90_000,
    question_answer_wait_seconds=30, prompt_cache_ttl="5m", thread_session_id="t1",
    thread_resume_id="p1", explicit_thread=True, fork_session=True,
    task_turn_capability="opaque", remote_mcp=("alpha",), access_path="openai_api",
    access_path_provider="openai",
    secondary_route={"model": "claude-sample", "access_path": "claude_oauth",
                     "access_path_provider": None, "endpoint_id": 7},
    private_session="priv-1", room_freeze="locked", computer_access="locked",
    workspace_bot="bot-7",
)
# Sent as a manifest and refs, read as the raw field; see their own tests.
RAW_WHEN_READ = {"skill_selection", "injected_skills"}


def test_every_value_sent_is_the_value_read():
    names = {f.name for f in dataclass_fields(ChatSendCommand)}
    assert set(FULL) == names - RAW_WHEN_READ - {"invalid"}, "cover a new field here"
    sent = ChatSendCommand(**FULL)
    assert ChatSendCommand.from_fields(sent.to_fields()) == sent


def test_unset_values_are_not_sent():
    assert ChatSendCommand("s", "hi", "r1").to_fields() == {
        "action": "chat.send", "session_key": "s", "message": "hi", "request_id": "r1"}


def test_a_blank_access_path_is_sent_and_read_as_blank():
    fields = ChatSendCommand("s", "hi", "r1", access_path="").to_fields()
    assert ChatSendCommand.from_fields(fields).access_path == ""


@pytest.mark.parametrize("name,raw", [
    ("effort", "extreme"), ("max_turns", "many"), ("context_window", "big"),
    ("inject_messages", "not-json"), ("inject_messages", "null"), ("inject_messages", '{"a":1}'),
    ("history", '["text"]'), ("thread_resume_id", "bot:routing-key"),
    ("secondary_route", "{}"), ("question_answer_wait_seconds", "soon"),
])
def test_an_unusable_value_is_dropped_and_named(name, raw, caplog):
    read = ChatSendCommand.from_fields({"session_key": "sample:operator", name: raw})
    assert read.invalid == {name} and not getattr(read, name)
    assert f"Ignoring invalid {name} for sample" in caplog.text
