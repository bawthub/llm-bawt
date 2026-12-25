"""TASK-3686: bots created without a render get one filled in afterwards."""

import gzip
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.media import avatar
from llm_bawt.media.avatar_backfill import fill_missing_avatar_renders
from llm_bawt.utils import public_http


def _engine(rows):
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE bot_profiles (slug TEXT, avatar TEXT, avatar_render TEXT)"))
        for row in rows:
            conn.execute(text("INSERT INTO bot_profiles VALUES (:s, :a, :r)"),
                         {"s": row[0], "a": row[1], "r": row[2]})
    return engine


def _renders(engine):
    with engine.connect() as conn:
        return dict(conn.execute(text("SELECT slug, avatar_render FROM bot_profiles")).all())


def test_fills_only_bots_missing_a_render():
    engine = _engine([("rook", "♖", None), ("al", "🤖", "data:old"),
                      ("blank", "", None), ("empty", "😀", "")])
    with patch("llm_bawt.media.avatar_backfill.resolve_avatar_render",
               side_effect=lambda a, allow_remote: f"data:{a}") as resolve:
        filled = fill_missing_avatar_renders(engine)
    assert sorted(filled) == ["empty", "rook"]
    assert all(call.kwargs["allow_remote"] for call in resolve.call_args_list)
    renders = _renders(engine)
    assert renders["rook"] == "data:♖" and renders["al"] == "data:old"
    assert renders["blank"] is None


def test_limits_to_named_slugs_and_skips_offline_failures():
    engine = _engine([("rook", "♖", None), ("vex", "🦊", None)])
    with patch("llm_bawt.media.avatar_backfill.resolve_avatar_render", return_value=None):
        assert fill_missing_avatar_renders(engine) == []
    with patch("llm_bawt.media.avatar_backfill.resolve_avatar_render", return_value="data:x"):
        assert fill_missing_avatar_renders(engine, ["VEX"]) == ["vex"]
    assert _renders(engine) == {"rook": None, "vex": "data:x"}


def test_does_not_overwrite_an_avatar_changed_meanwhile():
    engine = _engine([("rook", "♖", None)])

    def resolve(avatar, allow_remote):
        with engine.begin() as conn:  # a save lands while the fetch runs
            conn.execute(text("UPDATE bot_profiles SET avatar = '♜'"))
        return "data:stale"

    with patch("llm_bawt.media.avatar_backfill.resolve_avatar_render", side_effect=resolve):
        assert fill_missing_avatar_renders(engine) == []
    assert _renders(engine) == {"rook": None}


def test_existing_rook_bot_is_filled_offline():
    engine = _engine([("rook", "♖", None)])
    with patch("llm_bawt.media.avatar.urllib.request.urlopen", side_effect=OSError) as fetch:
        assert fill_missing_avatar_renders(engine) == ["rook"]
    fetch.assert_not_called()
    assert _renders(engine)["rook"].startswith("data:image/svg+xml;base64,")


@pytest.fixture
def picture_host(monkeypatch):
    """A local picture server; ``trust()`` lets the public-address check pass."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path in ("/moved.png", "/loop.png"):
                self.send_response(302)
                self.send_header("Location", "/ok.png" if self.path == "/moved.png" else "/loop.png")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", "1000000000")
                self.end_headers()
                self.wfile.write(b"not gzip, and shorter than promised")
                return
            body = b"x" * (1000 if self.path == "/big.png" else 10)
            self.send_response(200)
            if self.path == "/packed.png":
                body = gzip.compress(body * 100)
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield (f"http://pictures.example:{server.server_port}",
               lambda: monkeypatch.setattr(public_http.PublicBackend, "resolve",
                                           staticmethod(lambda _host: ["127.0.0.1"])))
    finally:
        server.shutdown()
        server.server_close()


def test_an_oversized_picture_is_not_downloaded_whole(picture_host, monkeypatch):
    base, trust = picture_host
    trust()
    monkeypatch.setattr(avatar, "AVATAR_SOURCE_MAX_BYTES", 10)
    assert avatar._read_image_bytes(f"{base}/big.png") is None
    assert avatar._read_image_bytes(f"{base}/ok.png") == b"x" * 10


def test_a_compressed_picture_is_never_unpacked(picture_host):
    """TASK-4167: it could be small on the wire and fill memory here."""
    base, trust = picture_host
    trust()
    assert avatar._read_image_bytes(f"{base}/packed.png") is None


def test_a_redirect_is_followed_without_reading_its_body(picture_host):
    """TASK-4167: the body here can't be read or unpacked, so reading it fails."""
    base, trust = picture_host
    trust()
    assert avatar._read_image_bytes(f"{base}/moved.png") == b"x" * 10
    assert avatar._read_image_bytes(f"{base}/loop.png") is None


def test_an_avatar_address_on_the_home_network_is_never_requested(picture_host, monkeypatch):
    """TASK-4167: by name or by number."""
    base, _trust = picture_host
    monkeypatch.setattr(public_http, "_addresses", lambda _host: ["127.0.0.1"])
    assert avatar._read_image_bytes(f"{base}/ok.png") is None
    assert avatar._read_image_bytes(base.replace("pictures.example", "127.0.0.1") + "/ok.png") is None
