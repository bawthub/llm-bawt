"""TASK-4167: a private session's pictures and files are its own, unlisted, and
deleted when it ends; ordinary ones are untouched."""
from __future__ import annotations

import io
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import text as sa_text

from llm_bawt.mcp_server import bot_access_identity, turn_user
from llm_bawt.media.assets import MediaAssetStore
from llm_bawt.media.object_store import FsBlobBackend
from llm_bawt.media.store import MediaStore
from llm_bawt.service.routes import uploads
from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.sessions import persistence, private_media
from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER, mint_task_turn_context
from tests.test_inter_bot_delivery import delivery_store  # noqa: F401  (fixture)

REAL_LOOKUP = persistence._lookup_private  # conftest calls every session ordinary

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def picture(color=(200, 50, 100)):
    out = io.BytesIO()
    Image.new("RGB", (300, 200), color).save(out, "PNG")
    return out.getvalue()


@pytest.fixture
def env(delivery_store, tmp_path, monkeypatch):  # noqa: F811
    deliveries, _, bot = delivery_store
    TurnLogStore(deliveries.config)
    monkeypatch.setattr(persistence, "_private_cache", type(persistence._private_cache)())
    monkeypatch.setattr(persistence, "_lookup_private", REAL_LOOKUP)
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _config: deliveries.engine)
    db = MediaAssetStore.__new__(MediaAssetStore)
    db.engine = deliveries.engine
    store = MediaStore(root=tmp_path, db=db, backend=FsBlobBackend(tmp_path))
    monkeypatch.setattr(uploads, "_store", lambda: store)
    app = FastAPI()
    app.include_router(uploads.router)
    owner = f"owner-{uuid.uuid4().hex[:8]}"

    def session(private):
        sid = str(uuid.uuid4())
        with db.engine.begin() as conn:
            conn.execute(sa_text("INSERT INTO sessions (id, bot_id, user_id, status, started_at, is_private)"
                                 " VALUES (:id, :bot, 'operator', 'archived', now(), :private)"),
                         {"id": sid, "bot": bot, "private": private})
        return sid

    def token(sid, **fields):
        return mint_task_turn_context(**{
            "session_id": sid, "turn_id": f"turn-{uuid.uuid4().hex}", "trigger_message_id": str(uuid.uuid4()),
            "bot_id": bot, "user_id": "operator", **fields})

    def add(raw=None, *, headers=None, **params):
        return TestClient(app).post(
            "/v1/uploads", params={"source": "agent_attachment", **params},
            headers={"X-Entity-Id": owner, **(headers or {})}, files={"file": ("a.png", raw or picture(), "image/png")})

    yield SimpleNamespace(store=store, db=db, bot=bot, owner=owner, session=session, token=token, add=add,
                          client=TestClient(app), files=lambda: [p for p in tmp_path.rglob("*") if p.is_file()])
    with db.engine.begin() as conn:
        conn.execute(sa_text("DELETE FROM media_assets WHERE owner_user_id=:o"), {"o": owner})


def test_a_private_picture_is_usable_unlisted_and_gone_when_the_session_ends(env):
    sid = env.session(True)
    ordinary = env.add().json()["asset_id"]
    kept_files = len(env.files())
    private = env.add(session_id=sid).json()["asset_id"]
    assert private != ordinary, "the same bytes elsewhere must not be shared"
    assert env.add(session_id=sid).json()["asset_id"] == private

    row = env.store.stat(private)
    assert row.storage_key == f"private/{sid}/{private}" and row.caption_status is None
    assert env.store.stat(ordinary).caption_status == "pending"
    for path in ("", "/preview", "/thumb"):
        reply = env.client.get(f"/v1/uploads/{private}{path}")
        assert reply.status_code == 200 and reply.headers["cache-control"] == "no-store"
        assert "etag" not in reply.headers
    assert [item["id"] for item in env.db.browse(q=env.owner)["items"]] == [ordinary]

    assert private_media.sweep(env.store, holds=lambda s: s == sid) == 0
    assert private_media.sweep(env.store, holds=lambda s: False) == 1
    assert env.store.stat(private) is None and len(env.files()) == kept_files
    assert env.client.get(f"/v1/uploads/{ordinary}").status_code == 200


def test_a_private_bots_picture_in_a_private_session_keeps_both_rules(env, monkeypatch):
    """Its own copy, marked as that bot's, and still deleted with the session."""
    monkeypatch.setattr("llm_bawt.sessions.private_attachments.bot_is_private", lambda bot: bot == "quiet")
    sid = env.session(True)
    outside = env.add(made_by="quiet").json()["asset_id"]
    plain = env.add(session_id=sid).json()["asset_id"]
    both = env.add(session_id=sid, made_by="quiet").json()["asset_id"]
    assert len({outside, plain, both}) == 3
    assert env.add(session_id=sid, made_by="quiet").json()["asset_id"] == both
    row = env.store.stat(both)
    assert (row.private_bot_id, row.storage_key) == ("quiet", f"private/{sid}/{both}")
    assert row.caption_status is None
    assert env.db.browse(q=env.owner)["items"] == []
    assert env.store.read_variant(both, "thumb")
    assert private_media.sweep(env.store, holds=lambda s: False) == 2
    assert env.store.stat(both) is None and env.store.stat(plain) is None
    assert env.store.stat(outside) and env.store.read_variant(outside, "thumb")


def test_the_signed_turn_says_whether_an_upload_is_private(env):
    def add(token):
        return env.add(headers={TASK_TURN_CONTEXT_HEADER: token})

    private = add(env.token(env.session(True))).json()["asset_id"]
    ordinary = add(env.token(env.session(False))).json()["asset_id"]
    assert env.store.stat(private).storage_key and not env.store.stat(ordinary).storage_key
    assert add("not-a-token").status_code == 401


def test_an_upload_waits_for_its_message(env):
    sid = env.session(True)
    asset = env.add(session_id=sid, source="chat_upload").json()["asset_id"]
    now = datetime.now(timezone.utc)
    assert private_media.sweep(env.store, holds=lambda s: False, now=now) == 0
    assert private_media.sweep(env.store, holds=lambda s: False, now=now + timedelta(hours=1)) == 1
    assert env.store.stat(asset) is None


def test_one_file_that_cannot_be_deleted_stays_for_the_next_sweep(env, monkeypatch):
    sid = env.session(True)
    first = env.add(session_id=sid).json()["asset_id"]
    second = env.add(picture((1, 2, 3)), session_id=sid).json()["asset_id"]
    delete = env.store.delete

    def flaky(asset_id):
        if asset_id == first:
            raise ConnectionError("storage")
        delete(asset_id)

    monkeypatch.setattr(env.store, "delete", flaky)
    with pytest.raises(ConnectionError):
        private_media.sweep(env.store, holds=lambda s: False)
    assert env.store.stat(first) is not None and env.store.stat(second) is None


@pytest.mark.parametrize("private", [True, False])
def test_a_tool_knows_its_turns_private_session(env, monkeypatch, private):
    sid = env.session(private)
    expected = sid if private else None

    def current(token):
        reset = bot_access_identity._raw_turn_capability.set(token)
        try:
            return turn_user.current_private_session()
        finally:
            bot_access_identity._raw_turn_capability.reset(reset)

    assert current(env.token(sid)) == expected
    # A regular chat bot's token names no conversation: its turn's row does.
    turn_id = f"turn-{uuid.uuid4().hex}"
    with env.db.engine.begin() as conn:
        conn.execute(sa_text("INSERT INTO turn_logs (id, bot_id, user_id, status, path, stream, created_at,"
                             " history_session_id) VALUES (:id, :bot, 'operator', 'streaming', '/chat', true,"
                             " now(), :sid)"), {"id": turn_id, "bot": env.bot, "sid": sid})
    assert current(env.token(str(uuid.uuid4()), turn_id=turn_id, identity_only=True)) == expected
    assert current(None) is None
    with pytest.raises(ValueError):
        current("not-a-token")
