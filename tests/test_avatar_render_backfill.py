"""TASK-3686: bots created without a render get one filled in afterwards."""

from unittest.mock import patch

from sqlalchemy import create_engine, text

from llm_bawt.media.avatar_backfill import fill_missing_avatar_renders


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


def test_an_oversized_picture_is_not_downloaded_whole(monkeypatch):
    from io import BytesIO

    from llm_bawt.media import avatar

    monkeypatch.setattr(avatar, "AVATAR_SOURCE_MAX_BYTES", 10)
    monkeypatch.setattr(avatar.urllib.request, "urlopen", lambda url, timeout: BytesIO(b"x" * 1000))
    assert avatar._read_image_bytes("https://pictures.example/big.png") is None
    monkeypatch.setattr(avatar.urllib.request, "urlopen", lambda url, timeout: BytesIO(b"x" * 10))
    assert avatar._read_image_bytes("https://pictures.example/ok.png") == b"x" * 10
