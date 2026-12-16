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
    assert images == [atts[0]]
    turn = tmp_path / "req-1"
    assert (turn / "shot.png").read_bytes() == b"PNG"
    assert (turn / "r.pdf").read_bytes() == b"%PDF-secret"
    assert (turn / "r-2.pdf").read_bytes() == b"hello body"
    assert str(turn / "r.pdf") in note and "application/pdf" in note
    assert "secret" not in note and "hello body" not in note
    assert "http" not in note and "curl" not in note
    assert with_note("hi", note).startswith("hi\n\n[Attached files]")
    assert with_note("hi", "") == "hi"


def test_no_attachments_no_note(tmp_path):
    assert save_turn_files([], "r", root=tmp_path) == ([], "")
    assert not any(tmp_path.iterdir())


def test_bad_data_is_named_not_dropped(tmp_path):
    _, note = save_turn_files([{"mimeType": "text/plain", "content": "!!", "filename": "a.txt",
                                "save_only": True}], "r", root=tmp_path)
    assert "a.txt (text/plain): could not be saved" in note


def test_sweep_removes_turn_dirs_older_than_an_hour(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(), new.mkdir()
    past = time.time() - 3700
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
    assert msg.content == [{"type": "text", "text": "read this"}]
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
    files = stored_files([{"asset_id": "ma_1", "kind": "file"}, {"asset_id": "ma_2", "kind": "image"}],
                         _Store(), log=log)
    assert files == [{"mimeType": "application/pdf", "content": _b64(b"PDF"), "filename": "ma_1.pdf",
                      "save_only": True}]
    assert stored_files([{"asset_id": "x", "kind": "file"}], None, log=log) == []
