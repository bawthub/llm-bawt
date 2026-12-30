"""A turn that starts while the app restarts waits for its credential (TASK-3731)."""

from __future__ import annotations

import httpx
import pytest

from claude_code_bridge import broker_http
from claude_code_bridge.native_auth import (
    GATEWAY_API_KEY, GATEWAY_LOGIN, AnthropicApiKeyRoute, AnthropicOAuthRoute, NativeCredentialUnavailable,
)


class App:
    """Scripted broker: each entry is an exception to raise or a response."""

    def __init__(self, monkeypatch, *answers):
        self.answers, self.calls, self.now = list(answers), 0, 0.0
        monkeypatch.setenv("LLM_BAWT_API_URL", "http://app.test")
        monkeypatch.setattr(broker_http.httpx, "get", self.get)
        monkeypatch.setattr(broker_http.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(broker_http.time, "sleep", self.sleep)

    def sleep(self, seconds):
        self.now += seconds

    def get(self, url, **kwargs):
        self.calls += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


DOWN = [
    httpx.ConnectError("[Errno 111] Connection refused"),
    httpx.ConnectTimeout("container gone"),
    httpx.ReadError("reset"),
    httpx.RemoteProtocolError("Server disconnected"),
]


@pytest.mark.parametrize("route,key,placeholder", [
    (AnthropicApiKeyRoute, "ANTHROPIC_API_KEY", GATEWAY_API_KEY),
    (AnthropicOAuthRoute, "CLAUDE_CODE_OAUTH_TOKEN", GATEWAY_LOGIN),
])
def test_turn_gets_its_credential_once_the_app_is_back(monkeypatch, route, key, placeholder):
    app = App(monkeypatch, *DOWN, httpx.Response(200, json={"access_token": "t"}))
    assert route().env(force_refresh=False, gateway_base_url="http://gateway")[key] == placeholder
    assert app.calls == len(DOWN) + 1


@pytest.mark.parametrize("route,message", [
    (AnthropicApiKeyRoute, "its Anthropic API key is not connected"),
    (AnthropicOAuthRoute, "is not connected"),
])
def test_a_login_that_is_not_connected_fails_at_once(monkeypatch, route, message):
    app = App(monkeypatch, httpx.Response(503, json={"detail": "not installed"}))
    with pytest.raises(NativeCredentialUnavailable, match=message):
        route().env(force_refresh=False, gateway_base_url=None)
    assert (app.calls, app.now) == (1, 0.0)


def test_the_wait_is_bounded(monkeypatch):
    app = App(monkeypatch, DOWN[0])
    with pytest.raises(NativeCredentialUnavailable, match="unreachable"):
        AnthropicApiKeyRoute().env(force_refresh=False, gateway_base_url=None)
    assert app.now == broker_http.APP_RESTART_WAIT_S


def test_a_slow_app_is_not_retried(monkeypatch):
    app = App(monkeypatch, httpx.ReadTimeout("slow"))
    with pytest.raises(httpx.ReadTimeout):
        broker_http.broker_get("http://app.test")
    assert app.calls == 1
