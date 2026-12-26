"""TASK-4511: with computer access off, a bot gets its message's files as text."""

from __future__ import annotations

import asyncio
import base64
from types import SimpleNamespace

import pytest

from agent_bridge.turn_files import save_turn_files
from llm_bawt.bot_access import BotAccessError
from llm_bawt.mcp_server import server as _server  # noqa: F401 - registers the tools
from llm_bawt.mcp_server import attachment_tools
from llm_bawt.media import file_text as module
from llm_bawt.media.file_text import NoText, file_text
from llm_bawt.service.chat_turn_files import locked_turn_files
from tests.support.pdf import pdf

ASSET = "ma_" + "0" * 26


def _file(raw: bytes, name: str, mime: str = "text/plain", **extra) -> dict:
    return {"mimeType": mime, "content": base64.b64encode(raw).decode(), "filename": name,
            "save_only": True, **extra}


def test_text_csv_and_pdf_are_in_the_message_and_no_path_is_named(tmp_path):
    picture = {"mimeType": "image/webp", "content": "UE5H", "skip_save": True}
    prompt, left = locked_turn_files("what is due?", [
        picture, _file(b"PNG", "shot.png", "image/png"),
        _file(b"item,due\nroses,17", "a.csv", "text/csv"),
        _file(b"the code word is marigold", "notes.txt"),
        _file(pdf("Page one", "Total 42"), "bill.pdf", "application/pdf"),
        _file(b"PK\x03\x04\x00\x00", "b.zip", "application/zip"),
        {"mimeType": "text/plain", "save_only": True, "filename": "gone.txt", "unavailable": "it was deleted"},
    ])
    assert prompt.startswith("what is due?\n\n[Attached files]")
    assert "roses,17" in prompt and "marigold" in prompt and "[Page 2 of 2]\nTotal 42" in prompt
    assert "b.zip (application/zip, 6 B): you can't read it" in prompt
    assert "gone.txt" in prompt and "it was deleted" in prompt
    assert "shot.png" not in prompt  # the model sees that picture itself
    assert save_turn_files(left, "r", root=tmp_path) == ([{"mimeType": "image/webp", "content": "UE5H"}], "")
    assert not any(tmp_path.iterdir())


def test_a_picture_that_did_not_load_is_named():
    prompt, left = locked_turn_files("hi", [_file(b"PNG", "shot.png", "image/png")])
    assert "1 image(s): you can't see them" in prompt and left == []


def test_a_cut_stored_file_can_be_read_on_and_a_private_one_cannot(tmp_path):
    long = _file(b"z" * 90_000, "big.csv", asset_id=ASSET)
    prompt, left = locked_turn_files("hi", [long])
    assert "first 40000 of 90000 characters" in prompt and prompt.count("z") < 40_100
    assert f'attachment_get tool, ref "{ASSET}" and text_from 40000' in prompt and left == []
    assert "first 3000 of" in locked_turn_files("hi", [long], window=3_000)[0]
    assert "attachment_get" not in locked_turn_files("hi", [long], private_session=True)[0]
    prompt, left = locked_turn_files("hi", [{**long, "no_store": True}])
    assert "the rest was cut" in prompt and ASSET not in prompt
    # The command still says it is private, so it is sealed; the bridge lists nothing.
    assert any(a.get("no_store") for a in left)
    assert save_turn_files(left, "r", root=tmp_path) == ([], "")


def test_pdfs_without_text_say_why(monkeypatch):
    for raw, why in ((pdf("", ""), "only pictures"), (b"%PDF-1.7 nonsense", "damaged")):
        with pytest.raises(NoText, match=why):
            file_text(raw)
    text, complete = file_text(pdf("one", "two", "three"), enough=5)
    assert "one" in text and "three" not in text and not complete
    monkeypatch.setattr(module, "MAX_PDF_PAGES", 2)
    text, complete = file_text(pdf("one", "two", "three"))
    assert "two" in text and "three" not in text and not complete


def test_utf16_text_is_read():
    assert file_text("h\u00e9".encode("utf-16")) == ("h\u00e9", True)


@pytest.fixture
def upload(monkeypatch):
    asset = SimpleNamespace(kind="file", filename="big.txt", size_bytes=50_000, private_bot_id=None)
    store = SimpleNamespace(stat=lambda _id: asset,
                            read_variant=lambda _id, _variant: (b"a" * 20_000 + b"b" * 30_000, "text/plain"))
    asked = []

    def user_attached(asset_id, *, message_id, user_id):
        asked.append((asset_id, message_id, user_id))
        return message_id == "now"

    caller = SimpleNamespace(bot_id="helper", user_id="ann", message="now")
    monkeypatch.setattr("llm_bawt.media.get_media_store", lambda: store)
    monkeypatch.setattr("llm_bawt.memory.storage.get_storage", lambda: SimpleNamespace(
        get_backend=lambda _bot: SimpleNamespace(user_attached=user_attached)))
    monkeypatch.setattr(attachment_tools, "signed_caller", lambda: caller)
    monkeypatch.setattr(attachment_tools, "current_turn_trigger_message_id", lambda _bot, _user: caller.message)
    monkeypatch.setattr("llm_bawt.mcp_server.media_generation_tools._caller_bot", lambda: caller.bot_id)
    return SimpleNamespace(asset=asset, caller=caller, asked=asked)


def _get(**kwargs):
    return asyncio.run(attachment_tools.attachment_get(ASSET, **kwargs))[-1]


def test_attachment_get_pages_through_an_attached_file(upload):
    first = _get()
    assert first["text"] == "a" * 20_000 and first["text_next"] == 20_000
    last = _get(text_from=40_000)
    assert last["text"] == "b" * 10_000 and last["text_next"] is None and "note" not in last
    assert upload.asked[0] == (ASSET, "now", "ann")


def test_attachment_get_refuses_any_other_file(upload, monkeypatch):
    for message in ("another message", None):
        upload.caller.message = message
        assert "isn't a file on the message" in _get()["error"]
    upload.caller.message, upload.asset.private_bot_id = "now", "secret"
    assert "isn't a file on the message" in _get()["error"]

    def unsigned():
        raise BotAccessError("caller_unverified")

    monkeypatch.setattr(attachment_tools, "signed_caller", unsigned)
    assert "in its own turn" in _get()["error"]
