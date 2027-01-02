"""TASK-935: user escalation is scoped to its owning active turn."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from llm_bawt.service.routes import chat


@pytest.mark.anyio
async def test_escalate_uses_same_message_id_without_resending_text(monkeypatch):
    turn = SimpleNamespace(
        id="turn-1", bot_id="caid", user_id="operator", status="streaming",
        ended_at=None, agent_session_key="caid:operator", agent_request_id="req-1",
    )
    service = SimpleNamespace(config=object(), _turn_log_store=SimpleNamespace(get_turn=lambda _id: turn))
    subscriber = SimpleNamespace(send_steer=AsyncMock(return_value={"ok": True, "detail": "escalated"}))
    monkeypatch.setattr(chat, "get_service", lambda: service)
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda config: SimpleNamespace(
        get_bot=lambda bot: SimpleNamespace(agent_backend="claude-code")))
    monkeypatch.setattr("llm_bawt.agent_backends.agent_bridge.get_agent_subscriber", lambda: subscriber)
    # TASK-1300: the escalation carries the bot's registry-rendered frame.
    monkeypatch.setattr("llm_bawt.steer_prompts.render_interrupt_frame",
                        lambda bot_id: f"[frame for {bot_id}] <<steer_items>>")
    request = chat.ChatSteerEscalateRequest(
        turn_id="turn-1", message_id="message-1", bot_id="caid", user_id="operator",
    )
    assert (await chat.chat_steer_escalate(request))["ok"] is True
    assert (await chat.chat_steer_escalate(request))["ok"] is True
    subscriber.send_steer.assert_awaited_with(
        session_key="caid:operator", message="", message_id="message-1",
        backend="claude-code", target_request_id="req-1",
        request_id="escalate_turn-1_message-1", origin="user", escalate=True,
        interrupt_frame="[frame for caid] <<steer_items>>",
    )


@pytest.mark.anyio
async def test_escalate_without_a_renderable_frame_is_refused_before_bridge(monkeypatch):
    from llm_bawt.steer_prompts import INTERRUPT_REPLACEMENT_KEY, SteerPromptUnavailable

    turn = SimpleNamespace(
        id="turn-1", bot_id="caid", user_id="operator", status="streaming",
        ended_at=None, agent_session_key="caid:operator", agent_request_id="req-1",
    )
    service = SimpleNamespace(config=object(), _turn_log_store=SimpleNamespace(get_turn=lambda _id: turn))
    subscriber = SimpleNamespace(send_steer=AsyncMock(return_value={"ok": True}))
    monkeypatch.setattr(chat, "get_service", lambda: service)
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda config: SimpleNamespace(
        get_bot=lambda bot: SimpleNamespace(agent_backend="claude-code")))
    monkeypatch.setattr("llm_bawt.agent_backends.agent_bridge.get_agent_subscriber", lambda: subscriber)

    def unavailable(bot_id):
        raise SteerPromptUnavailable(INTERRUPT_REPLACEMENT_KEY, "no body renders {messages}")

    monkeypatch.setattr("llm_bawt.steer_prompts.render_interrupt_frame", unavailable)
    with pytest.raises(HTTPException) as caught:
        await chat.chat_steer_escalate(chat.ChatSteerEscalateRequest(
            turn_id="turn-1", message_id="message-1", bot_id="caid", user_id="operator"))
    assert caught.value.status_code == 503
    assert caught.value.detail.startswith(f"steer_prompt_unavailable: {INTERRUPT_REPLACEMENT_KEY}")
    subscriber.send_steer.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("change", [{"status": "ok"}, {"bot_id": "snark"}, {"user_id": "other"}])
async def test_escalate_rejects_inactive_or_mismatched_turn_before_bridge(monkeypatch, change):
    turn = SimpleNamespace(id="turn-1", bot_id="caid", user_id="operator", status="streaming",
                           ended_at=None, agent_session_key="caid:operator", agent_request_id="req-1")
    for key, value in change.items():
        setattr(turn, key, value)
    monkeypatch.setattr(chat, "get_service", lambda: SimpleNamespace(
        _turn_log_store=SimpleNamespace(get_turn=lambda _id: turn)))
    with pytest.raises(HTTPException) as caught:
        await chat.chat_steer_escalate(chat.ChatSteerEscalateRequest(
            turn_id="turn-1", message_id="message-1", bot_id="caid", user_id="operator"))
    assert caught.value.status_code == 409


@pytest.mark.anyio
async def test_cancel_targets_original_turn_and_message_without_resending_text(monkeypatch):
    turn = SimpleNamespace(
        id="turn-1", bot_id="caid", user_id="operator", status="streaming",
        ended_at=None, agent_session_key="caid:operator", agent_request_id="req-1",
    )
    service = SimpleNamespace(config=object(), _turn_log_store=SimpleNamespace(get_turn=lambda _id: turn))
    subscriber = SimpleNamespace(send_steer=AsyncMock(return_value={"ok": True, "detail": "cancelled"}))
    monkeypatch.setattr(chat, "get_service", lambda: service)
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda config: SimpleNamespace(
        get_bot=lambda bot: SimpleNamespace(agent_backend="claude-code")))
    monkeypatch.setattr("llm_bawt.agent_backends.agent_bridge.get_agent_subscriber", lambda: subscriber)
    request = chat.ChatSteerEscalateRequest(
        turn_id="turn-1", message_id="message-1", bot_id="caid", user_id="operator",
    )
    assert (await chat.chat_steer_cancel(request))["detail"] == "cancelled"
    subscriber.send_steer.assert_awaited_once_with(
        session_key="caid:operator", message="", message_id="message-1",
        backend="claude-code", target_request_id="req-1",
        request_id="cancel_turn-1_message-1", origin="user", cancel=True,
    )


@pytest.mark.anyio
async def test_cancel_hands_back_the_whole_message(monkeypatch):
    turn = SimpleNamespace(id="turn-1", bot_id="sample-bot", user_id="operator", status="streaming",
                           ended_at=None, agent_session_key="sample-bot:operator", agent_request_id="req-1")
    service = SimpleNamespace(config=object(), _turn_log_store=SimpleNamespace(get_turn=lambda _id: turn))
    taken_back = json.dumps({"content": "one\n\ntwo", "session_id": "s", "attachment_ids": ["ma_1"]})
    subscriber = SimpleNamespace(send_steer=AsyncMock(return_value={"ok": True, "taken_back": taken_back}))
    monkeypatch.setattr(chat, "get_service", lambda: service)
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda config: SimpleNamespace(
        get_bot=lambda bot: SimpleNamespace(agent_backend="claude-code")))
    monkeypatch.setattr("llm_bawt.agent_backends.agent_bridge.get_agent_subscriber", lambda: subscriber)
    monkeypatch.setattr("llm_bawt.service.attachments.shown.shown_attachments", lambda *messages: list(messages))
    reply = await chat.chat_steer_cancel(chat.ChatSteerEscalateRequest(
        turn_id="turn-1", message_id="message-1", bot_id="sample-bot", user_id="operator"))
    assert reply["user_text"] == "one\n\ntwo" and reply["user_attachments"] == [{"asset_id": "ma_1"}]


@pytest.mark.anyio
@pytest.mark.parametrize("change, answer, want", [
    ({}, {"ok": True, "taken_back": None, "joined_to": "message-0"}, "message-0"),
    ({}, {"ok": False, "error": "steer_already_started"}, "steer_already_started"),
    ({}, None, "Turn is no longer active or ownership mismatch"),
    ({"user_id": "other"}, {"ok": True}, "Turn is no longer active or ownership mismatch"),
])
async def test_cancel_after_the_turn_returns_only_what_the_bridge_answered_before(monkeypatch, change, answer, want):
    """TASK-5186: a page that reloaded before the answer asks again."""
    turn = SimpleNamespace(**{"id": "turn-1", "bot_id": "sample-bot", "user_id": "operator", "status": "ok",
                              "ended_at": "now", **change})
    subscriber = SimpleNamespace(steer_result=AsyncMock(return_value=answer), send_steer=AsyncMock())
    monkeypatch.setattr(chat, "get_service", lambda: SimpleNamespace(
        _turn_log_store=SimpleNamespace(get_turn=lambda _id: turn)))
    monkeypatch.setattr("llm_bawt.agent_backends.agent_bridge.get_agent_subscriber", lambda: subscriber)
    request = chat.ChatSteerEscalateRequest(
        turn_id="turn-1", message_id="message-1", bot_id="sample-bot", user_id="operator")
    if answer and answer["ok"] and not change:
        assert (await chat.chat_steer_cancel(request))["joined_to"] == want
        subscriber.steer_result.assert_awaited_once_with("cancel_turn-1_message-1")
    else:
        with pytest.raises(HTTPException) as caught:
            await chat.chat_steer_cancel(request)
        assert (caught.value.status_code, caught.value.detail) == (409, want)
    subscriber.send_steer.assert_not_awaited()


@pytest.mark.anyio
async def test_cancel_rejects_other_owner_before_bridge(monkeypatch):
    turn = SimpleNamespace(id="turn-1", bot_id="caid", user_id="other", status="streaming",
                           ended_at=None, agent_session_key="caid:other", agent_request_id="req-1")
    monkeypatch.setattr(chat, "get_service", lambda: SimpleNamespace(
        _turn_log_store=SimpleNamespace(get_turn=lambda _id: turn)))
    with pytest.raises(HTTPException) as caught:
        await chat.chat_steer_cancel(chat.ChatSteerEscalateRequest(
            turn_id="turn-1", message_id="message-1", bot_id="caid", user_id="operator"))
    assert caught.value.status_code == 409


def test_user_steer_defaults_to_next():
    assert chat.ChatSteerRequest(
        turn_id="turn-1", bot_id="caid", message_id="message-1", message="hello"
    ).priority == "next"
