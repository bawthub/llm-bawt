"""The Claude token route passes the rejected token's digest on. Renewal rules:
``test_oauth_rotation_persistence.py``."""
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.service.routes.providers import router
from llm_bawt.service.usage import claude_oauth
from llm_bawt.service.usage.rotating_login import token_sha256
from tests.oauth_login_fakes import LoginHarness, claude_bundle


def test_broker_route_forwards_validated_digest(monkeypatch):
    monkeypatch.setenv("BRIDGE_GATE_DEFAULT_ENFORCED", "0")  # route test, gate opted out (TASK-2369)
    monkeypatch.delenv("BRIDGE_CLAUDE_TOKEN_SECRET", raising=False)
    account = LoginHarness(monkeypatch, claude_oauth.login(), claude_bundle, "claudeAiOauth")
    account.connect("old")
    app = FastAPI()
    app.include_router(router)
    with TestClient(app) as client:
        for _ in range(2):
            resp = client.get("/v1/providers/claude/token", params={
                "force": "true", "rejected_token_sha256": token_sha256("access-old"),
            })
            assert resp.status_code == 200
            assert resp.json()["access_token"] == "access-1"
        assert client.get("/v1/providers/claude/token?rejected_token_sha256=invalid").status_code == 422
    assert account.spent == ["refresh-old"]
