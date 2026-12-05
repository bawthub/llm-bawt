"""TASK-2836: bridges tag a terminal quota failure with error_code usage_exhausted."""

from __future__ import annotations

from claude_code_bridge.send_errors import TerminalSDKResultError, classify_terminal_error
from codex_bridge.app_server_events import AppServerEventAdapter, codex_failure_raw


def _turn_completed(error: dict | None, status: str = "failed") -> dict:
    return {"method": "turn/completed",
            "params": {"turn": {"id": "t1", "status": status, "error": error}}}


def test_codex_terminal_usage_limit_is_tagged():
    event = AppServerEventAdapter().adapt(_turn_completed(
        {"message": "You've hit your usage limit.", "codexErrorInfo": "usageLimitExceeded"}
    ))
    assert event.type == "turn.failed"
    assert codex_failure_raw(event.error) == {"error_code": "usage_exhausted", "provider": "codex"}


def test_codex_other_terminal_causes_are_not_quota():
    for info in ("rateLimitExceeded", "sessionBudgetExceeded", "serverOverloaded",
                 {"httpConnectionFailed": {"httpStatusCode": 429}}, None):
        event = AppServerEventAdapter().adapt(_turn_completed(
            {"message": "usage limit", "codexErrorInfo": info}
        ))
        assert codex_failure_raw(event.error) is None, info


def test_codex_nonterminal_error_notice_is_ignored():
    note = {"method": "error", "params": {"error": {"codexErrorInfo": "usageLimitExceeded"},
                                          "willRetry": True}}
    assert AppServerEventAdapter().adapt(note) is None


def _sdk_error(status: int, detail: str) -> TerminalSDKResultError:
    return TerminalSDKResultError(detail, status=status, credential_error=False)


def test_claude_terminal_limit_is_tagged():
    text, raw = classify_terminal_error(_sdk_error(429, "You've hit your weekly limit · resets 5pm"))
    assert raw == {"error_code": "usage_exhausted", "provider": "claude"}
    assert "weekly limit" in text


def test_claude_proxy_marker_is_tagged_with_proxy_provider():
    _, raw = classify_terminal_error(
        _sdk_error(429, "API Error: 429 Proxy exhausted retries [llm_bawt_usage_exhausted]"),
        direct_anthropic=False, proxy_provider="openai_chatgpt",
    )
    assert raw == {"error_code": "usage_exhausted", "provider": "openai_chatgpt"}


def test_claude_rate_limit_and_overload_untagged():
    assert classify_terminal_error(_sdk_error(429, "Rate limited, retry later"))[1] is None
    assert classify_terminal_error(_sdk_error(529, "You've hit your weekly limit"))[1] is None
