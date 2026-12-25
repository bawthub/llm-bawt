"""TASK-4123: a picture added on the Media page keeps its size, its owner and its own copy."""

import io

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from llm_bawt.media.store import MediaStore
from llm_bawt.service.routes import uploads
from tests.test_media_store import FakeMediaAssetStore


class LibraryFakeDB(FakeMediaAssetStore):
    """Like the real insert: a row with a storage key is never deduplicated."""

    def insert(self, **row):
        if not row.get("storage_key"):
            return super().insert(**row)
        by_sha = dict(self.by_sha)
        self.by_sha.clear()
        try:
            return super().insert(**row)
        finally:
            self.by_sha = by_sha


@pytest.fixture
def store(tmp_path):
    return MediaStore(root=tmp_path, db=LibraryFakeDB())


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(uploads, "_store", lambda: store)
    app = FastAPI()
    app.include_router(uploads.router)
    return TestClient(app)


def picture(size, fmt="JPEG", **save):
    out = io.BytesIO()
    Image.new("RGB", size, (200, 50, 100)).save(out, fmt, **save)
    return out.getvalue()


def add(client, raw, *, library=True, owner="operator", name="portrait.jpg", mime="image/jpeg"):
    return client.post("/v1/uploads", params={"library": "true"} if library else {},
                       headers={"X-Entity-Id": owner}, files={"file": (name, raw, mime)})


def files(store):
    return [p for p in store.root.rglob("*") if p.is_file()]


def test_a_large_picture_keeps_its_resolution_and_gets_small_previews(client, store):
    asset = add(client, picture((1500, 2000))).json()
    assert (asset["width"], asset["height"]) == (1500, 2000)
    base = f"/v1/uploads/{asset['asset_id']}"
    sizes = {}
    for path in ("", "/preview", "/thumb"):
        reply = client.get(base + path)
        assert reply.status_code == 200
        assert "immutable" in reply.headers["cache-control"]
        sizes[path] = Image.open(io.BytesIO(reply.content)).size
    assert sizes == {"": (1500, 2000), "/preview": (768, 1024), "/thumb": (192, 256)}
    # The chat's own uploads are still shrunk.
    assert add(client, picture((1500, 2000)), library=False).json()["height"] == 1568


def test_a_phone_photo_is_turned_upright(client):
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated a quarter turn
    asset = add(client, picture((2000, 1500), exif=exif)).json()
    assert (asset["width"], asset["height"]) == (1500, 2000)


def test_it_never_shares_a_copy_with_a_chat_attachment(client, store):
    raw = picture((300, 400))
    chat = add(client, raw, library=False, owner="someone-else").json()["asset_id"]
    chat_files = len(files(store))
    kept = add(client, raw).json()["asset_id"]
    assert kept != chat
    assert store.stat(kept).owner_user_id == "operator"
    assert store.stat(kept).storage_key == f"library/{kept}"

    assert client.delete(f"/v1/uploads/{kept}", headers={"X-Entity-Id": "operator"}).status_code == 204
    assert len(files(store)) == chat_files  # all three of its files are gone, the chat's are not
    assert client.get(f"/v1/uploads/{chat}").status_code == 200


def test_a_damaged_picture_is_refused_and_leaves_nothing(client, store):
    assert add(client, b"not a picture").status_code == 400
    assert not store.db.rows and not files(store)


def test_a_failed_save_leaves_no_files_behind(store, monkeypatch):
    def fail(**_):
        raise RuntimeError("database down")

    monkeypatch.setattr(store.db, "insert", fail)
    with pytest.raises(RuntimeError):
        store.add_to_library(picture((300, 400)), "image/jpeg", "operator")
    assert not files(store)
