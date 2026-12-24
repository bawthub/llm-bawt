"""TASK-2836: quota/usage exhaustion classifier fixtures."""

import pytest

from agent_bridge.usage_exhaustion import PROXY_MARKER, classify, classify_payload


@pytest.mark.parametrize(
    "kwargs, reason",
    [
        (dict(status=429, message="HTTP 429: You've hit your weekly limit · resets 7pm (UTC)", native_claude_result=True), "claude_limit"),
        (dict(status=429, message="You've hit your session limit", native_claude_result=True), "claude_limit"),
        (dict(status=429, code="insufficient_quota"), "code:insufficient_quota"),
        (dict(status=429, code="usage_limit_reached"), "code:usage_limit_reached"),
        (dict(code="usageLimitExceeded"), "code:usagelimitexceeded"),
        (dict(status=429, code=1113), "code:1113"),
        (dict(status=429, marker=True), "proxy_marker"),
        (dict(status=403, code="team-blocked:spending-limit"), "code:spending-limit"),  # xAI
        (dict(status=402), "status:402"),
    ],
)
def test_quota_cases(kwargs, reason):
    v = classify(**kwargs)
    assert v.exhausted and v.reason == reason


@pytest.mark.parametrize(
    "kwargs",
    [
        # Plain rate limit / overload / auth are transient or setup errors.
        dict(status=429, code="rate_limit_exceeded"),
        dict(status=429, message="Rate limited, retry later"),
        dict(status=529, code="overloaded_error"),
        dict(status=503, code="insufficient_quota"),  # 5xx wins
        dict(status=401, code="usage_limit_reached"),  # auth wins
        dict(status=403, message="You've hit your weekly limit", native_claude_result=True),
        # The Claude text rule needs the native terminal result and a 429.
        dict(status=429, message="You've hit your weekly limit"),
        dict(status=400, message="You've hit your weekly limit", native_claude_result=True),
        dict(status=429, message="the user said: you've hit your weekly limit?", native_claude_result=True),
        # Codex CLI text without a structured code is not trusted.
        dict(message="You've hit your usage limit"),
        # TASK-2837: Codex app-server version pin out of date (setup error).
        dict(message="codex app-server 0.174.0 is not the supported 0.163.0"),
        dict(),
    ],
)
def test_not_quota_cases(kwargs):
    assert not classify(**kwargs)


def test_payload_shapes():
    assert classify_payload({"error": {"type": "insufficient_quota", "code": "insufficient_quota"}}, status=429)
    assert classify_payload({"error": {"code": "usage_limit_reached"}}, status=429)
    assert classify_payload({"codexErrorInfo": "usageLimitExceeded"})
    assert classify_payload({"error": {"code": "1113", "message": "余额不足"}}, status=429)
    assert classify_payload({PROXY_MARKER: True}, status=429)
    assert classify_payload({"code": "team-blocked:spending-limit", "error": "limit reached"}, status=403)  # xAI
    assert classify_payload(None, status=402)
    assert not classify_payload({"error": {"type": "rate_limit_error"}}, status=429)
    assert not classify_payload({"error": {"type": "overloaded_error"}}, status=529)
    assert not classify_payload(None, status=429)
    assert not classify_payload({"error": "codex app-server unknown is not the supported 0.163.0"})


def test_native_model_specific_limit_is_quota():
    from agent_bridge.usage_exhaustion import classify
    assert classify(status=429, message="You've hit your Opus limit · resets 7pm", native_claude_result=True)
    assert not classify(status=429, message="You've hit your Opus limit", native_claude_result=False)


def test_statusless_sse_quota_error_is_q():
    import pytest
    pytest.importorskip("fastapi")
    import openai
    import httpx
    from claude_code_bridge.proxy.retry import FailureBucket, classify_initial_exception
    req = httpx.Request("POST", "https://example.invalid")
    for body in ({"code": "insufficient_quota"}, {"type": "insufficient_quota"}):
        exc = openai.APIError("quota", req, body=body)
        assert classify_initial_exception(exc) is FailureBucket.Q_USAGE_EXHAUSTED
    exc = openai.APIError("blip", req, body=None)
    assert classify_initial_exception(exc) is FailureBucket.A_TRANSIENT_NETWORK
