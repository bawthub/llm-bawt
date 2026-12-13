"""YouTube integration (TASK-3155): connect, token refresh, private-only writes."""
from __future__ import annotations

import io
import json
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from cryptography.fernet import Fernet
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from llm_bawt.integrations.connections import (
    KEEP_SCOPE, YOUTUBE_ANALYTICS_SCOPE, YOUTUBE_READONLY_SCOPE, YOUTUBE_SCOPE, IntegrationConnections, IntegrationError, IntegrationStore,
    callback_path, keep_failure_code,
)
from llm_bawt.integrations.youtube import YouTube, snippet_fields, thumbnail_bytes
from llm_bawt.runtime_settings import RuntimeSetting, RuntimeSettingsStore
from llm_bawt.service.providers import crypto

ORIGIN = "https://dev.example.com"
CLIENT_ID = "test.apps.googleusercontent.com"


@pytest.fixture
def manager(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine, tables=[RuntimeSetting.__table__])
    runtime = object.__new__(RuntimeSettingsStore)
    runtime.engine = engine
    store = object.__new__(IntegrationStore)
    store._store = runtime
    cipher = Fernet(Fernet.generate_key())
    monkeypatch.setattr(crypto, "encrypt", lambda text: cipher.encrypt(text.encode()).decode())
    monkeypatch.setattr(crypto, "decrypt", lambda text: cipher.decrypt(text.encode()).decode())
    manager = IntegrationConnections(None, store=store)
    manager.configure("youtube", CLIENT_ID, "client-secret", ORIGIN + callback_path("youtube"))
    return manager


GRANT = f"openid email {YOUTUBE_SCOPE} {YOUTUBE_READONLY_SCOPE} {YOUTUBE_ANALYTICS_SCOPE} {KEEP_SCOPE}"


def google(manager, *, user=None, channels=None, token_status=200, refresh_token="refresh-1", log=None,
           grant=GRANT, on_probe=None):
    log = log if log is not None else []

    def handle(request: httpx.Request):
        log.append(request)
        if request.url.path == "/token":
            form = parse_qs(request.content.decode())
            if form["grant_type"] == ["refresh_token"]:
                if token_status != 200:
                    return httpx.Response(token_status, json={"error": "invalid_grant"})
                return httpx.Response(200, json={"access_token": f"access-{len(log)}", "expires_in": 3600})
            return httpx.Response(200, json={
                "scope": grant, "access_token": "access-0",
                "expires_in": 3600, **({"refresh_token": refresh_token} if refresh_token else {})})
        if request.url.path == "/v1/userinfo":
            return httpx.Response(200, json=user if user is not None else {"sub": "g-1"})
        if request.url.path == "/youtube/v3/channels":
            if on_probe:
                on_probe()
            return httpx.Response(200, json=channels if channels is not None else {
                "items": [{"id": "UC123", "snippet": {"title": "Sample Channel"}}]})
        return httpx.Response(404)

    transport = httpx.MockTransport(handle)
    manager.client_factory = lambda **kwargs: httpx.Client(transport=transport, **kwargs)
    return log


def connect(manager):
    flow = manager.start("youtube", "/tools/settings/integrations", ORIGIN)
    params = parse_qs(urlsplit(flow["authorization_url"]).query)
    manager.finish("youtube", params["state"][0], flow["browser"], "code", "")
    return params


def test_connect_requests_youtube_scopes_and_labels_by_channel(manager):
    google(manager)
    params = connect(manager)
    scopes = params["scope"][0].split()
    assert YOUTUBE_SCOPE in scopes and YOUTUBE_ANALYTICS_SCOPE in scopes
    assert params["redirect_uri"][0] == ORIGIN + "/api/chat/proxy/v1/integrations/youtube/callback"
    record = manager.store.load("youtube")
    assert record.status == "connected" and record.account == "Sample Channel"
    assert record.secret["refresh_token"] == "refresh-1"
    assert "refresh" not in json.dumps(manager.descriptor("youtube"))


def test_account_without_a_channel_is_not_connected(manager):
    google(manager, channels={"items": []})
    with pytest.raises(IntegrationError, match="youtube_no_channel"):
        connect(manager)
    assert manager.store.load("youtube") is None
    assert manager.store.load("unverified:youtube").meta["verification_error"] == "youtube_no_channel"


def test_keep_still_requires_a_verified_email(manager):
    manager.configure("google-keep", CLIENT_ID, "client-secret", ORIGIN + callback_path("google-keep"))
    google(manager)
    flow = manager.start("google-keep", "/tools/settings/integrations", ORIGIN)
    state = parse_qs(urlsplit(flow["authorization_url"]).query)["state"][0]
    with pytest.raises(IntegrationError, match="account_verification_failed"):
        manager.finish("google-keep", state, flow["browser"], "code", "")


def test_access_token_reuses_fresh_token_and_refreshes_expired(manager):
    log = google(manager)
    connect(manager)
    assert manager.access_token("youtube") == "access-0"
    record = manager.store.load("youtube")
    record.meta["expires_at"] = time.time() - 1
    manager.store.save(record)
    before = len(log)
    token = manager.access_token("youtube")
    assert token.startswith("access-") and token != "access-0"
    refreshed = manager.store.load("youtube")
    assert refreshed.secret["access_token"] == token
    assert refreshed.secret["refresh_token"] == "refresh-1"
    assert refreshed.meta["expires_at"] > time.time() + 3000
    assert len(log) == before + 1
    assert manager.access_token("youtube") == token  # no second refresh


def test_revoked_refresh_asks_for_a_new_sign_in(manager):
    google(manager)
    connect(manager)
    record = manager.store.load("youtube")
    record.meta["expires_at"] = 0
    manager.store.save(record)
    google(manager, token_status=400)
    with pytest.raises(IntegrationError, match="youtube_reauthorization_required"):
        manager.access_token("youtube")


def test_access_token_requires_connection(manager):
    with pytest.raises(IntegrationError, match="youtube_not_connected"):
        manager.access_token("youtube")


def test_quota_errors_are_named():
    response = httpx.Response(403, json={"error": {"errors": [{"reason": "quotaExceeded"}]}})
    assert keep_failure_code(response, "youtube") == "youtube_quota_exceeded"


class FakeApi:
    """A YouTube API double recording every request."""

    def __init__(self, privacy="private", publish_before_delete=False):
        self.requests: list[httpx.Request] = []
        self.privacy = privacy
        self.publish_before_delete = publish_before_delete

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == "/upload/youtube/v3/videos" and request.method == "POST":
            return httpx.Response(200, headers={"location": "https://www.googleapis.com/upload/youtube/v3/videos?upload_id=abc"})
        if path == "/upload/youtube/v3/videos" and request.method == "PUT":
            return httpx.Response(200, json={"id": "vid123456", "snippet": {"title": "T"},
                                             "status": {"privacyStatus": "private"}})
        if path == "/youtube/v3/videos" and request.method == "GET":
            return httpx.Response(200, json={"items": [{"id": "vid123456", "snippet": {
                "title": "Old", "description": "D", "categoryId": "28", "tags": ["a"]},
                "status": {"privacyStatus": self.privacy}, "etag": f"etag-{self.privacy}"}]})
        if path == "/youtube/v3/videos" and request.method == "PUT":
            return httpx.Response(200, json=json.loads(request.content))
        if path == "/youtube/v3/videos" and request.method == "DELETE":
            if self.publish_before_delete:  # published in Studio after the privacy check
                self.privacy, self.publish_before_delete = "public", False
            if request.headers.get("if-match") != f"etag-{self.privacy}":
                return httpx.Response(412, json={"error": {"errors": [{"reason": "conditionNotMet"}]}})
            return httpx.Response(204)
        return httpx.Response(404)


@pytest.fixture
def api(manager):
    google(manager)
    connect(manager)
    fake = FakeApi()
    transport = httpx.MockTransport(fake)
    yt = YouTube(manager, client_factory=lambda **kwargs: httpx.Client(transport=transport, **kwargs))
    return yt, fake


def test_upload_is_always_private(api):
    yt, fake = api
    video = yt.upload(b"\x00" * 10, "video/mp4", title="Draft", tags=["x"])
    start = json.loads(fake.requests[0].content)
    assert start["status"]["privacyStatus"] == "private"
    assert fake.requests[0].headers["x-upload-content-length"] == "10"
    assert video["id"] == "vid123456" and video["privacy"] == "private"
    assert video["studio_url"].endswith("/vid123456/edit")


def test_upload_tool_takes_no_privacy_argument():
    import inspect
    from llm_bawt.mcp_server import youtube_tools
    for tool in (youtube_tools.youtube_upload, youtube_tools.youtube_update_video):
        assert not any("privacy" in name or "status" in name for name in inspect.signature(tool).parameters)


def test_upload_refuses_non_video(api):
    yt, fake = api
    with pytest.raises(IntegrationError, match="youtube_not_a_video"):
        yt.upload(b"x", "image/png", title="Draft")
    assert fake.requests == []


def test_update_keeps_other_snippet_fields_and_never_sends_status(api):
    yt, fake = api
    yt.update_video("vid123456", title="New")
    put = next(r for r in fake.requests if r.method == "PUT")
    assert put.url.params["part"] == "snippet"
    body = json.loads(put.content)
    assert body["snippet"] == {"title": "New", "description": "D", "categoryId": "28", "tags": ["a"]}
    assert "status" not in body


def test_delete_refuses_public_videos(manager):
    google(manager)
    connect(manager)
    fake = FakeApi(privacy="public")
    transport = httpx.MockTransport(fake)
    yt = YouTube(manager, client_factory=lambda **kwargs: httpx.Client(transport=transport, **kwargs))
    with pytest.raises(IntegrationError, match="youtube_delete_not_private"):
        yt.delete_private_video("vid123456")
    assert not any(r.method == "DELETE" for r in fake.requests)


def test_delete_private_video(api):
    yt, fake = api
    assert yt.delete_private_video("vid123456") == {"deleted": "vid123456", "title": "Old"}
    assert fake.requests[-1].method == "DELETE"
    assert fake.requests[-1].headers["if-match"] == "etag-private"


def test_delete_refuses_a_video_published_after_the_check(manager):
    google(manager)
    connect(manager)
    fake = FakeApi(publish_before_delete=True)
    transport = httpx.MockTransport(fake)
    yt = YouTube(manager, client_factory=lambda **kwargs: httpx.Client(transport=transport, **kwargs))
    with pytest.raises(IntegrationError, match="youtube_delete_not_private"):
        yt.delete_private_video("vid123456")
    assert fake.privacy == "public"


def test_grant_without_analytics_scopes_is_not_connected(manager):
    google(manager, grant=f"openid email {YOUTUBE_SCOPE}")
    with pytest.raises(IntegrationError, match="missing_youtube_scope"):
        connect(manager)
    assert manager.store.load("youtube") is None


def test_connect_requests_youtube_readonly_for_analytics(manager):
    google(manager)
    scopes = connect(manager)["scope"][0].split()
    assert YOUTUBE_READONLY_SCOPE in scopes


def test_reconnect_keeps_a_refresh_token_rotated_during_the_probe(manager):
    google(manager)
    connect(manager)

    def rotate():  # an agent call refreshes and Google rotates the refresh token
        record = manager.store.load("youtube")
        record.secret["refresh_token"] = "refresh-2"
        manager.store.save(record)

    google(manager, refresh_token=None, on_probe=rotate)
    connect(manager)
    assert manager.store.load("youtube").secret["refresh_token"] == "refresh-2"


def test_reconnect_does_not_borrow_a_token_with_a_narrower_grant(manager):
    google(manager)
    connect(manager)
    record = manager.store.load("youtube")
    record.meta["scopes"] = ["openid", YOUTUBE_SCOPE]
    manager.store.save(record)
    google(manager, refresh_token=None)
    with pytest.raises(IntegrationError, match="offline_access_required"):
        connect(manager)


def test_upload_session_id_is_redacted_from_http_logs(api, caplog):
    import logging
    yt, _ = api
    with caplog.at_level(logging.INFO, logger="httpx"):
        yt.upload(b"\x00" * 10, "video/mp4", title="Draft")
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "upload_id=abc" not in text


@pytest.mark.parametrize("kwargs,code", [
    ({"title": ""}, "youtube_invalid_title"),
    ({"title": "a<b"}, "youtube_invalid_title"),
    ({"title": "x" * 101}, "youtube_invalid_title"),
    ({"description": "x" * 5001}, "youtube_invalid_description"),
    ({"tags": ["x" * 600]}, "youtube_invalid_tags"),
    ({"category_id": "music"}, "youtube_invalid_category"),
])
def test_snippet_validation(kwargs, code):
    args = {"title": None, "description": None, "tags": None, "category_id": None, **kwargs}
    with pytest.raises(IntegrationError, match=code):
        snippet_fields(**args)


def test_webp_thumbnail_becomes_jpeg():
    from PIL import Image
    buffer = io.BytesIO()
    Image.new("RGB", (1280, 720), (10, 120, 200)).save(buffer, format="WEBP")
    data, mime = thumbnail_bytes(buffer.getvalue(), "image/webp")
    assert mime == "image/jpeg" and data[:2] == b"\xff\xd8"


def test_delete_tool_runs_only_when_the_gate_bound_it(monkeypatch):
    import asyncio
    from llm_bawt.mcp_server import youtube_tools

    monkeypatch.setattr(youtube_tools, "_service", lambda: pytest.fail("must not reach YouTube"))
    result = asyncio.run(youtube_tools.youtube_delete_video("vid123456"))
    assert result == {"ok": False, "error": "youtube_delete_not_approved"}


def test_delete_is_a_gated_tool():
    from llm_bawt.mcp_server.tool_gates import GATED_TOOLS
    assert "youtube_delete_video" in GATED_TOOLS
