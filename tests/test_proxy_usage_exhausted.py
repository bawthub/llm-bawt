"""TASK-2836 proxy bucket Q: quota exhaustion is final, marked, never resampled."""

from __future__ import annotations

import json

from claude_code_bridge.proxy import retry as r
from claude_code_bridge.proxy import routes
from claude_code_bridge.proxy.errors import final_error_frame, upstream_usage_exhausted
from llm_bawt.usage_exhaustion import PROXY_MARKER


class _StatusError(Exception):
    __module__ = "openai._exceptions"

    def __init__(self, status: int, body: dict | None) -> None:
        super().__init__(f"Error code: {status}")
        self.status_code = status
        self.body = body


def _policy() -> r.RetryPolicy:
    return r.RetryPolicy()


def test_initial_429_with_quota_code_is_q():
    exc = _StatusError(429, {"type": "usage_limit_reached", "message": "limit"})
    assert r.classify_initial_exception(exc) is r.FailureBucket.Q_USAGE_EXHAUSTED
    exc = _StatusError(429, {"code": "insufficient_quota", "message": "quota"})
    assert r.classify_initial_exception(exc) is r.FailureBucket.Q_USAGE_EXHAUSTED


def test_plain_rate_limit_stays_d():
    exc = _StatusError(429, {"code": "rate_limit_exceeded", "message": "slow down"})
    assert r.classify_initial_exception(exc) is r.FailureBucket.D_RATE_LIMIT
    assert r.classify_initial_exception(_StatusError(429, None)) is r.FailureBucket.D_RATE_LIMIT


def test_overload_and_auth_never_q():
    assert r.classify_initial_exception(
        _StatusError(503, {"code": "insufficient_quota"})
    ) is r.FailureBucket.B_UPSTREAM_5XX
    assert r.classify_initial_exception(
        _StatusError(401, {"code": "insufficient_quota"})
    ) is r.FailureBucket.C_PERMANENT


def test_inband_quota_type_is_q_and_rate_limit_is_d():
    assert r.classify_inband_error(
        {"code": "upstream_error", "type": "usage_limit_reached", "message": "x"}
    ) is r.FailureBucket.Q_USAGE_EXHAUSTED
    assert r.classify_inband_error({"code": "insufficient_quota"}) is r.FailureBucket.Q_USAGE_EXHAUSTED
    assert r.classify_inband_error({"code": "rate_limit_exceeded"}) is r.FailureBucket.D_RATE_LIMIT


def test_q_never_retries_in_any_phase():
    for phase in r.RetryPhase:
        d = r.decide(bucket=r.FailureBucket.Q_USAGE_EXHAUSTED, phase=phase, policy=_policy(),
                     allow_text_continuation=True)
        assert not d.retry and d.usage_exhausted
        assert d.final_error_type == "rate_limit_error"


def test_d_decision_unchanged():
    d = r.decide(bucket=r.FailureBucket.D_RATE_LIMIT, phase=r.RetryPhase.PRE_OUTPUT,
                 policy=_policy(), retry_after_s=1.0)
    assert d.retry and not d.usage_exhausted


def test_marked_frame_carries_marker():
    frame = final_error_frame("rate_limit_error", "spent", usage_exhausted=True)
    payload = json.loads(frame.decode().split("data: ", 1)[1])
    assert payload["error"][PROXY_MARKER] is True
    assert PROXY_MARKER in payload["error"]["message"]
    assert PROXY_MARKER.encode() not in final_error_frame("rate_limit_error", "plain")


def test_passthrough_body_classification():
    assert upstream_usage_exhausted(json.dumps({"error": {"code": "1113", "message": "x"}}), 429)
    assert not upstream_usage_exhausted(json.dumps({"error": {"code": "1302"}}), 429)
    assert not upstream_usage_exhausted("not json", 429)


def test_exhausted_registry_answers_resend_with_final_429():
    reg = routes._ExhaustedRequests(ttl_s=60)
    reg.add("req-1")
    assert reg.contains("req-1") and not reg.contains("req-2")
    resp = routes._usage_exhausted_response("Usage limit reached")
    assert resp.status_code == 429
    assert resp.headers["x-should-retry"] == "false"
    body = json.loads(resp.body)
    assert body["error"][PROXY_MARKER] is True


def test_expired_registry_entry_is_gone():
    reg = routes._ExhaustedRequests(ttl_s=-1)
    reg.add("req-1")
    assert not reg.contains("req-1")
