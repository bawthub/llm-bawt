"""TASK-3368: agent turns get attachments as files on their own filesystem."""

from __future__ import annotations

import base64
import logging
import os
import time
from types import SimpleNamespace

from agent_bridge.turn_files import save_turn_files, sweep, with_note
from llm_bawt.service.agent_turn_files import stored_files, take_private_files

log = logging.getLogger("test")


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def test_saves_every_attachment_and_lists_paths_not_contents(tmp_path):
    atts = [
        {"mimeType": "image/png", "content": _b64(b"PNG"), "filename": "shot.png"},
        {"mimeType": "application/pdf", "content": _b64(b"%PDF-secret"), "filename": "../../etc/r.pdf",
         "save_only": True},
        {"mimeType": "text/plain", "content": _b64(b"hello body"), "filename": "r.pdf", "save_only": True},
    ]
    images, note = save_turn_files(atts, "req-1", root=tmp_path)
    assert images == [{"mimeType": "image/png", "content": _b64(b"PNG")}]
    turn = tmp_path / "req-1"
    assert (turn / "shot.png").read_bytes() == b"PNG"
    assert (turn / "r.pdf").read_bytes() == b"%PDF-secret"
    assert (turn / "r-2.pdf").read_bytes() == b"hello body"
    assert str(turn / "r.pdf") in note and "application/pdf" in note
    assert "secret" not in note and "hello body" not in note
    assert "http" not in note and "curl" not in note
    assert with_note("hi", note).startswith("hi\n\n[Attached files]")
    assert with_note("hi", "") == "hi"


def test_a_vrm_is_named_as_an_avatar_unless_it_is_private(tmp_path):
    vrm = {"mimeType": "application/octet-stream", "content": _b64(b"glTF"), "filename": "Fox.VRM", "save_only": True}
    assert "avatar_preset with vrm_file" in save_turn_files([vrm], "r", root=tmp_path)[1]
    assert "avatar_preset" not in save_turn_files([{**vrm, "no_store": True}], "r", root=tmp_path)[1]


def test_no_attachments_no_note(tmp_path):
    assert save_turn_files([], "r", root=tmp_path) == ([], "")
    assert not any(tmp_path.iterdir())


def test_bad_data_is_named_not_dropped(tmp_path):
    _, note = save_turn_files([{"mimeType": "text/plain", "content": "!!", "filename": "a.txt",
                                "save_only": True}], "r", root=tmp_path)
    assert "a.txt (text/plain): could not be saved" in note


def test_sweep_removes_turn_dirs_older_than_a_day(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(), new.mkdir()
    past = time.time() - 25 * 3600
    os.utime(old, (past, past))
    sweep(tmp_path)
    assert not old.exists() and new.exists()


def test_private_file_parts_leave_the_message_and_keep_a_placeholder():
    msg = SimpleNamespace(content=[
        {"type": "text", "text": "read this"},
        {"type": "file", "file": {"filename": "n.txt", "mime_type": "text/plain; x=<", "data": _b64(b"body")},
         "no_store": True},
        {"type": "file", "file": {"filename": "d.pdf", "data": "data:application/pdf;base64," + _b64(b"%PDF")}},
    ])
    files, held = take_private_files(msg, log=log)
    assert len(msg.content) == 3  # left intact for admission's vault/restore
    assert [f["filename"] for f in files] == ["n.txt", "d.pdf"]
    assert all(f["save_only"] for f in files)
    assert files[0]["mimeType"] == "text/plain" and files[1]["mimeType"] == "application/pdf"
    assert held[0] == {"kind": "file", "inline": True, "filename": "n.txt", "mime_type": "text/plain",
                       "size_bytes": 4}


class _Store:
    def stat(self, asset_id):
        return SimpleNamespace(size_bytes=3, filename=f"{asset_id}.pdf")

    def read_variant(self, asset_id, variant):
        assert variant == "original"
        return b"PDF", "application/pdf"


def test_stored_non_image_attachments_are_read_for_the_agent():
    files = stored_files([{"asset_id": "ma_1", "kind": "file"}],
                         _Store(), log=log)
    assert files == [{"mimeType": "application/pdf", "content": _b64(b"PDF"), "filename": "ma_1.pdf",
                      "save_only": True, "asset_id": "ma_1"}]


def test_text_only_turn_still_sweeps_expired_dirs(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    past = time.time() - 25 * 3600
    os.utime(old, (past, past))
    assert save_turn_files([], "two", root=tmp_path) == ([], "")
    assert not old.exists()


def test_skip_save_is_shown_not_written_and_unavailable_is_named(tmp_path):
    atts = [
        {"mimeType": "image/webp", "content": _b64(b"preview"), "skip_save": True},
        {"mimeType": "image/png", "content": _b64(b"orig"), "filename": "shot.png", "save_only": True},
        {"mimeType": "application/pdf", "filename": "big.pdf", "save_only": True,
         "unavailable": "larger than 100 MB"},
    ]
    images, note = save_turn_files(atts, "r", root=tmp_path)
    assert images == [{"mimeType": "image/webp", "content": _b64(b"preview")}]
    assert sorted(p.name for p in (tmp_path / "r").iterdir()) == ["shot.png"]
    assert "big.pdf (application/pdf): not available, larger than 100 MB" in note


def test_oversized_and_unreadable_stored_files_are_named_not_dropped():
    class Big(_Store):
        def stat(self, asset_id):
            return SimpleNamespace(size_bytes=101 * 1024 * 1024, filename="big.pdf", mime_type="application/pdf")

    class Broken(_Store):
        def read_variant(self, asset_id, variant):
            raise FileNotFoundError(asset_id)

    assert stored_files([{"asset_id": "a", "kind": "file"}], Big(), log=log)[0]["unavailable"]
    assert stored_files([{"asset_id": "a", "kind": "file"}], Broken(), log=log)[0]["unavailable"]
    assert stored_files([{"asset_id": "x", "kind": "file"}], None, log=log)[0]["unavailable"]


def test_stored_images_are_saved_as_named_originals():
    files = stored_files([{"asset_id": "ma_2", "kind": "image"}], _Store(), log=log)
    assert files[0]["filename"] == "ma_2.pdf" and files[0]["save_only"]


def test_private_files_are_marked_no_store():
    msg = SimpleNamespace(content=[{"type": "file", "file": {"filename": "n.txt", "data": _b64(b"x")}}])
    files, _ = take_private_files(msg, log=log)
    assert files[0]["no_store"] is True


def test_no_store_attachment_seals_the_command(monkeypatch):
    import agent_bridge.private_seal as ps

    key = b"k" * 32
    sealed = ps.seal({"request_id": "r", "attachments": "[{\"no_store\": true}]", "message": "m"}, key)
    assert "attachments" not in sealed and ps.FIELD in sealed
    ps.unseal_in_place(sealed, key)
    assert sealed["message"] == "m"


class _FakeRedis:
    def __init__(self):
        self.added, self.deleted = [], []

    async def xadd(self, stream, fields, **_kw):
        self.added.append(dict(fields))
        return "1-0"

    async def xdel(self, stream, msg_id):
        self.deleted.append(msg_id)


def _publish(attachments, tmp_path, monkeypatch):
    import asyncio

    from agent_bridge.command_publisher import CommandPublisherMixin

    keyfile = tmp_path / "key"
    keyfile.write_text("shared-secret")
    monkeypatch.setenv("LLM_BAWT_PRIVATE_SEAL_KEY_FILE", str(keyfile))

    class Pub(CommandPublisherMixin):
        pass

    pub = Pub()
    pub._pub_redis = _FakeRedis()
    asyncio.run(pub.send_command("s", "hello", "req-1", attachments=attachments))
    return pub._pub_redis.added[-1]


def test_private_file_command_is_sealed_then_forgotten_and_opens_on_the_bridge(tmp_path, monkeypatch):
    import asyncio

    from agent_bridge.private_home import forget_command
    from agent_bridge.private_seal import FIELD, unseal_in_place

    secret = _b64(b"private body")
    fields = _publish([{"mimeType": "text/plain", "content": secret, "save_only": True, "no_store": True}],
                      tmp_path, monkeypatch)
    assert FIELD in fields and secret not in str(fields) and "hello" not in str(fields)
    redis = _FakeRedis()
    asyncio.run(forget_command(redis, "cmds", fields, "9-0"))
    assert redis.deleted == ["9-0"]
    unseal_in_place(fields)
    assert secret in fields["attachments"] and fields["message"] == "hello"


def test_regular_file_command_stays_clear_but_is_forgotten_once_read(tmp_path, monkeypatch):
    import asyncio

    from agent_bridge.private_home import forget_command
    from agent_bridge.private_seal import FIELD

    fields = _publish([{"mimeType": "text/plain", "content": _b64(b"x"), "save_only": True}], tmp_path, monkeypatch)
    assert FIELD not in fields
    redis = _FakeRedis()
    asyncio.run(forget_command(redis, "cmds", fields, "9-1"))
    assert redis.deleted == ["9-1"]
    plain = _publish([{"mimeType": "image/png", "content": _b64(b"p")}], tmp_path, monkeypatch)
    asyncio.run(forget_command(redis, "cmds", plain, "9-2"))
    assert redis.deleted == ["9-1"]


def test_turn_bytes_are_bounded_and_only_file_bridges_take_files():
    from llm_bawt.service import agent_turn_files as atf

    big = "A" * (atf.MAX_TURN_BYTES // 2 + 1)
    out = atf.bound_turn_bytes([{"content": big, "save_only": True}, {"content": big, "save_only": True}])
    assert "content" in out[0] and out[1]["unavailable"] and "content" not in out[1]
    assert atf.takes_files(SimpleNamespace(_backend_name="codex"))
    assert not atf.takes_files(SimpleNamespace(_backend_name="local"))


def test_private_image_only_agent_send_is_sealed_from_request_prep_and_forgotten(tmp_path, monkeypatch):
    import asyncio

    from agent_bridge.private_home import forget_command
    from agent_bridge.private_seal import FIELD
    from llm_bawt.service import stream_request_attachments as sra

    monkeypatch.setattr(sra, "get_media_store", lambda: None)
    png = _b64(b"private image")
    msg = SimpleNamespace(role="user", content=[
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}, "filename": "a.png"},
    ])
    _, images, _, _ = asyncio.run(sra.prepare_stream_request_attachments(
        SimpleNamespace(messages=[msg]), user_id="u", log=log, private=True))
    files, _ = take_private_files(msg, log=log, images=images)
    fields = _publish(images + files, tmp_path, monkeypatch)
    assert FIELD in fields and png not in str(fields)
    redis = _FakeRedis()
    asyncio.run(forget_command(redis, "cmds", fields, "9-3"))
    assert redis.deleted == ["9-3"]


def test_requested_assets_that_no_longer_exist_are_named_unavailable():
    from llm_bawt.service.agent_turn_files import missing_attachments

    msg = SimpleNamespace(attachment_ids=["ma_ok", "ma_gone"])
    out = missing_attachments(msg, [{"asset_id": "ma_ok", "kind": "file"}])
    assert len(out) == 1 and "no longer exists" in out[0]["unavailable"]


def test_private_files_survive_admission_vault_and_second_prep():
    from llm_bawt.sessions import private_attachments as pa
    from llm_bawt.service.ordinary_turn_queue import payload_has_media

    for extra in ([], [{"type": "text", "text": "read"}],
                  [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + _b64(b"i")}}]):
        content = extra + [{"type": "file", "file": {"filename": "d.txt", "mime_type": "text/plain",
                                                     "data": _b64(b"doc")}, "no_store": True}]
        msg = SimpleNamespace(content=content)
        first, _ = take_private_files(msg, log=log)  # first pass, pre-admission
        payload = {"messages": [{"role": "user", "content": msg.content}]}  # admission dumps the prepped message
        assert len(first) == 1 and payload_has_media(payload)
        row = pa.vault_inline_data(payload)
        assert _b64(b"doc") not in str(row)
        restored = pa.restore_inline_data(row)
        again, _ = take_private_files(SimpleNamespace(content=restored["messages"][-1]["content"]), log=log)
        assert again == first
