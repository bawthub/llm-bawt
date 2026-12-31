"""Hermetic registry browser tests; never touches Garage or real media."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from llm_bawt.media.assets import MediaAssetStore
from llm_bawt.service.routes import uploads


@pytest.fixture
def store():
    store = MediaAssetStore.__new__(MediaAssetStore)
    store.engine = create_engine("sqlite://")
    with store.engine.begin() as conn:
        conn.execute(text("""CREATE TABLE media_assets (
            id TEXT, filename TEXT, mime_type TEXT, storage_key TEXT,
            owner_user_id TEXT, kind TEXT, source TEXT, size_bytes INTEGER, created_at TEXT,
            caption TEXT, private_bot_id TEXT)
        """))
        for row in [
            ("a", "screen_100%.png", "image/webp", None, "operator", "image", "chat_upload", 20),
            ("b", "screen_1000.png", "image/webp", None, "operator", "image", "tool_generated", 30),
            ("c", "notice.mp3", "audio/mpeg", "audio/notice.mp3", None, "file", "agent_attachment", 50),
        ]:
            conn.execute(text("INSERT INTO media_assets VALUES (:id,:name,:mime,:key,:owner,:kind,:source,:size,'2026-09-23',NULL,NULL)"),
                         dict(zip(["id", "name", "mime", "key", "owner", "kind", "source", "size"], row)))
        # A private bot's picture: never listed, whatever is searched.
        conn.execute(text("INSERT INTO media_assets (id, filename, kind, source, size_bytes, created_at, private_bot_id)"
                          " VALUES ('p', 'screen_private.png', 'image', 'tool_generated', 40, '2026-09-23', 'quiet')"))
    yield store
    store.engine.dispose()


def test_browse_order_pagination_and_totals(store):
    page = store.browse(limit=2)
    assert [x["id"] for x in page["items"]] == ["c", "b"]
    assert page["total"] == 3 and page["total_bytes"] == 100
    assert [x["id"] for x in store.browse(limit=2, offset=2)["items"]] == ["a"]
    assert store.browse(offset=100)["total"] == 3
    assert store.browse(offset=100)["items"] == []


def test_browse_filters_literal_search_and_injection(store):
    assert store.browse(q="SCREEN_100%") ["total"] == 1
    assert store.browse(q="audio/notice")["total"] == 1
    assert store.browse(q="operator")["total"] == 2
    assert store.browse(q="' OR 1=1 --")["total"] == 0
    assert store.browse(kind="image", source="tool_generated")["total"] == 1
    assert store.browse(kind="file")["total_bytes"] == 50
    assert store.browse(q="missing")["total_bytes"] == 0


def test_browse_matches_every_caption_word_in_any_order(store):
    with store.engine.begin() as conn:
        for asset_id, caption in [("a", "A woman with long hair in a Red dress."), ("b", "A red car, 100% electric.")]:
            conn.execute(text("UPDATE media_assets SET caption=:c WHERE id=:id"), {"c": caption, "id": asset_id})

    def found(q, **kwargs):
        page = store.browse(q=q, **kwargs)
        assert page["total"] == len(page["items"])
        return [x["id"] for x in page["items"]]

    assert found("red hair") == ["a"]
    assert found("  HAIR   red ") == ["a"]
    assert found("red") == ["b", "a"]
    assert found("red boat") == []
    assert found("100%") == ["b", "a"]  # b by description, a by filename
    assert found("r_d") == [] and found("red%electric") == []
    assert found("red", source="tool_generated") == ["b"]
    assert store.browse(q="red", limit=1, offset=1)["total"] == 2


def test_browse_date_range_is_inclusive_start_exclusive_end(store):
    with store.engine.begin() as conn:
        for asset_id, stamp in [("a", "2026-09-01 10:00:00+00:00"), ("b", "2026-10-01 00:00:00+00:00"),
                                ("c", "2026-11-15 08:30:00+00:00")]:
            conn.execute(text("UPDATE media_assets SET created_at=:t WHERE id=:id"), {"t": stamp, "id": asset_id})
    sep = datetime(2026, 9, 1, tzinfo=timezone.utc)
    octo = datetime(2026, 10, 1, tzinfo=timezone.utc)
    assert [x["id"] for x in store.browse(since=sep, until=octo)["items"]] == ["a"]
    assert [x["id"] for x in store.browse(since=octo)["items"]] == ["c", "b"]
    assert store.browse(until=sep)["total"] == 0
    assert store.browse(since=octo, kind="file")["total_bytes"] == 50


@pytest.mark.parametrize("params", [{"limit":0}, {"limit":101}, {"offset":-1}, {"kind":"sql"}, {"source":"sql"},
    {"since": datetime(2026, 10, 1, tzinfo=timezone.utc), "until": datetime(2026, 9, 1, tzinfo=timezone.utc)}])
def test_store_rejects_invalid_filters(store, params):
    with pytest.raises(ValueError):
        store.browse(**params)


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.include_router(uploads.router)
    row = {"id":"ma_test", "kind":"image", "filename":"test.png", "mime_type":"image/webp",
           "size_bytes":100, "source":"chat_upload", "owner_user_id":"operator",
           "created_at":datetime(2026,9,23,tzinfo=timezone.utc)}
    db = SimpleNamespace(engine=True, browse=lambda **kwargs: {"items":[row], "total":1,"total_bytes":100,
                                                              "limit": kwargs["limit"], "offset": kwargs["offset"],
                                                              "seen": {k: str(v) for k, v in kwargs.items()}})
    monkeypatch.setattr(uploads, "_store", lambda: SimpleNamespace(db=db))
    monkeypatch.setenv("LLM_BAWT_PUBLIC_ORIGIN", "https://example.test")
    return TestClient(app)


def test_list_route_serializes_canonical_links_and_metadata(client):
    response = client.get("/v1/uploads?limit=12&offset=0&q=test")
    assert response.status_code == 200
    body = response.json()
    assert body["limit"] == 12
    asset = body["items"][0]
    assert asset["asset_id"] == "ma_test"
    assert asset["public_url"] == "https://example.test/api/chat/uploads/ma_test"
    assert asset["urls"]["thumb"] == "/v1/uploads/ma_test/thumb"
    assert asset["owner_user_id"] == "operator"
    assert asset["created_at"].startswith("2026-09-23")


def test_list_route_passes_dates_as_utc(client):
    body = client.get("/v1/uploads?since=2026-09-01T04:00:00Z&until=2026-10-01T00:00:00").json()
    assert body["seen"]["since"] == "2026-09-01 04:00:00+00:00"
    assert body["seen"]["until"] == "2026-10-01 00:00:00+00:00"


def test_each_person_sees_their_own_and_ownerless_files(store, monkeypatch):
    """TASK-4204: the list, its totals and its search leave out other people's files."""
    with store.engine.begin() as conn:
        for asset_id, owner in [("a", "alice"), ("b", "bob")]:
            conn.execute(text("UPDATE media_assets SET owner_user_id=:o WHERE id=:id"), {"o": owner, "id": asset_id})
        # An owner with a bot's name may still be a person, whatever the source says.
        conn.execute(text("INSERT INTO media_assets (id, filename, kind, source, size_bytes, created_at, owner_user_id)"
                          " VALUES ('d', 'shot.png', 'image', 'agent_attachment', 5, '2026-09-24', 'helper'),"
                          " ('e', 'old.png', 'image', 'chat_upload', 7, '2026-09-24', 'no-profile')"))
    monkeypatch.setattr(uploads, "_store", lambda: SimpleNamespace(db=store))

    def listed(person, **params):
        page = uploads.list_assets(**{"q": "", "limit": 48, "offset": 0, "since": None, "until": None, **params},
                                   signed_in=person)
        return {item["asset_id"] for item in page["items"]}, page["total"], page["total_bytes"]

    assert listed("alice") == ({"a", "c"}, 2, 70)
    assert listed("bob") == ({"b", "c"}, 2, 80)
    assert listed("helper") == ({"c", "d"}, 2, 55)
    for owner in ("bob", "helper", "no-profile"):
        assert listed("alice", q=owner) == (set(), 0, 0)
    assert listed(None)[1] == 5  # a bot or internal caller, as before


@pytest.mark.parametrize("query", ["since=2026-10-01&until=2026-09-01", "since=not-a-date", "limit=101", "offset=-1", "kind=video", "source=unknown", "q=" + "x"*201])
def test_list_route_validates_query(client, query):
    assert client.get("/v1/uploads?" + query).status_code == 422


def test_admin_bot_library_and_delete(store, monkeypatch):
    from fastapi import HTTPException, Request
    from llm_bawt.service.routes.service_auth import WEB_SERVER
    from llm_bawt.media.assets import MediaAsset

    with store.engine.begin() as conn:
        conn.execute(text("CREATE TABLE bot_profiles (slug TEXT)"))
        conn.execute(text("CREATE TABLE entity_profiles (entity_id TEXT, entity_type TEXT)"))
        conn.execute(text("INSERT INTO bot_profiles VALUES ('helper'), ('operator')"))
        conn.execute(text("INSERT INTO entity_profiles VALUES ('Operator', 'USER')"))
        conn.execute(text("UPDATE media_assets SET owner_user_id='helper' WHERE id='a'"))
        conn.execute(text("INSERT INTO media_assets (id,owner_user_id,private_bot_id,storage_key) VALUES "
                          "('d','helper','private',NULL), ('e','helper',NULL,'private/session'), ('f','unknown',NULL,NULL)"))
    deleted = []
    monkeypatch.setattr(uploads, '_store', lambda: SimpleNamespace(
        db=store, stat=lambda key: MediaAsset(**store.get_by_id(key)), delete=deleted.append))
    req = Request({'type': 'http', 'headers': [(b'x-bawthub-user', b'alice'), (b'x-bawthub-admin', b'1')]})
    assert uploads.media_admin(req) is None
    req.state.api_principal = WEB_SERVER
    admin = uploads.media_admin(req)
    assert admin == 'alice'
    page = uploads.list_assets(q='a', kind='image', limit=10, offset=0, since=None, until=None,
                               signed_in='alice', admin=admin)
    assert (page['total'], page['total_bytes']) == (1, 20)
    assert page['items'][0]['asset_id'] == 'a' and page['items'][0]['can_delete']
    assert store.browse(owner='alice', include_bots=True)['total'] == 2
    assert store.browse(owner='alice')['total'] == 1
    for key, user, grant in [('a', 'alice', None), ('a', 'other-bot', None), ('a', 'other-bot', admin),
                             ('b', 'alice', admin), ('d', 'alice', admin), ('e', 'alice', admin), ('f', 'alice', admin)]:
        with pytest.raises(HTTPException) as exc:
            uploads.delete_asset(key, user, grant)
        assert exc.value.status_code == 403
    assert uploads.delete_asset('a', 'alice', admin).status_code == 204
    assert deleted == ['a']


def test_missing_registry_is_not_an_empty_library(client, monkeypatch):
    monkeypatch.setattr(uploads, "_store", lambda: SimpleNamespace(db=None))
    assert client.get("/v1/uploads").status_code == 503
