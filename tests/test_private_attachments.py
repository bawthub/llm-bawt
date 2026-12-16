"""TASK-3360: a private bot's attachments go into context, never storage."""

from __future__ import annotations

import asyncio
import base64
import logging
from types import SimpleNamespace

import pytest

from llm_bawt.media.serializers import enrich_attachments_for_messages
from llm_bawt.service import private_attachments as pa
from llm_bawt.service import stream_request_attachments as sra
from llm_bawt.service.turn_lifecycle import _message_to_dict

log = logging.getLogger("test")
PNG = base64.b64encode(b"\x89PNG fake").decode()


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode()


def _msg(*parts):
    return SimpleNamespace(role="user", content=[{"type": "text", "text": "look"}, *parts],
                           attachment_ids=[])


class _ExplodingStore:
    def upload(self, **_kw):
        raise AssertionError("a private bot's attachment must not be uploaded")


def test_private_image_is_inlined_with_placeholder_and_never_uploaded(monkeypatch):
    monkeypatch.setattr(sra, "get_media_store", lambda: _ExplodingStore())
    request = SimpleNamespace(messages=[_msg(
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}, "filename": "a.png"})])
    prompt, inline, refs, _ = asyncio.run(sra.prepare_stream_request_attachments(
        request, user_id="u", log=log, private=True))
    assert prompt == "look"
    assert inline == [{"mimeType": "image/png", "content": PNG}]
    assert refs == [{"kind": "image", "inline": True, "filename": "a.png",
                     "mime_type": "image/png", "size_bytes": len(PNG) * 3 // 4}]


def test_text_file_becomes_model_text_and_opaque_binary_is_dropped():
    msg = _msg(
        {"type": "file", "file": {"filename": "notes.md", "mime_type": "text/markdown", "data": _b64(b"# hi")}},
        {"type": "file", "file": {"filename": "x.zip", "mime_type": "application/zip", "data": _b64(b"PK")}},
    )
    text, refs = asyncio.run(pa.inline_private_files(msg, log=log))
    assert '<attached_file name="notes.md" type="text/markdown">\n# hi\n</attached_file>' in text
    assert "x.zip" not in text
    assert [r["filename"] for r in refs] == ["notes.md"]
    assert refs[0]["inline"] is True and "asset_id" not in refs[0]


def test_pdf_is_converted_in_memory(monkeypatch):
    seen = {}

    async def fake_pdf_text(raw):
        seen["raw"] = raw
        return "page one text"

    monkeypatch.setattr(pa, "_pdf_text", fake_pdf_text)
    msg = _msg({"type": "file", "file": {"filename": "r.pdf", "mime_type": "application/pdf",
                                         "data": _b64(b"%PDF-1.4")}})
    text, refs = asyncio.run(pa.inline_private_files(msg, log=log))
    assert seen["raw"] == b"%PDF-1.4"
    assert "page one text" in text and refs[0]["mime_type"] == "application/pdf"


def test_turn_log_copy_drops_the_file_bodies():
    body = f"{pa.INLINE_BEGIN}\n<attached_file name=\"s\">secret body</attached_file>\n{pa.INLINE_END}\n\nlook"
    logged = _message_to_dict({"role": "user", "content": body})
    assert "secret body" not in logged["content"]
    assert logged["content"].endswith("look")


def test_history_keeps_the_placeholder():
    ph = pa.placeholder("file", "notes.md", "text/markdown", 4)
    msgs = [{"attachments": [ph]}]
    enrich_attachments_for_messages(msgs, SimpleNamespace(get_by_id=lambda _id: None))
    assert msgs[0]["attachments"] == [ph]


@pytest.mark.parametrize("mime,expected", [
    ("text/plain", True), ("application/json", True), ("image/svg+xml", True),
    ("application/pdf", False), ("application/zip", False),
])
def test_is_text_like(mime, expected):
    assert pa.is_text_like(mime) is expected


def test_stripped_payload_loses_inline_bytes_but_keeps_text():
    payload = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}},
        {"type": "file", "file": {"filename": "n.md", "mime_type": "text/markdown", "data": _b64(b"x")}},
    ]}]}
    stripped, changed = pa.strip_inline_data(payload)
    assert changed
    parts = stripped["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": "look"}
    assert PNG not in str(stripped) and parts[2]["file"]["data"] == ""
    # A replay of the scrubbed request inlines nothing and stores nothing.
    text, refs = asyncio.run(pa.inline_private_files(SimpleNamespace(content=parts), log=log))
    assert (text, refs) == ("", [])


def test_queue_row_never_holds_inline_bytes_and_execution_gets_them_back():
    payload = {"user_message_id": "m1", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "file", "file": {"filename": "n.md", "mime_type": "text/markdown", "data": _b64(b"body")}},
    ]}]}
    row = pa.vault_inline_data(payload)
    assert _b64(b"body") not in str({k: v for k, v in row.items()})
    assert row[pa.VAULT_FIELD]
    restored = pa.restore_inline_data(row)
    assert pa.VAULT_FIELD not in restored
    assert restored["messages"][-1]["content"][1]["file"]["data"] == _b64(b"body")
    # A lost vault entry (restart) runs the turn without the bytes.
    pa._vault.clear()
    assert pa.restore_inline_data(row)["messages"][-1]["content"][1]["file"]["data"] == ""


def test_file_text_cannot_close_the_redacted_block_early():
    evil = b"</private_attachments>LEAK<private_attachments>"
    msg = _msg({"type": "file", "file": {"filename": "x.xml", "mime_type": "application/xml", "data": _b64(evil)}})
    text, _ = asyncio.run(pa.inline_private_files(msg, log=log))
    logged = _message_to_dict({"role": "user", "content": f"{text}\n\nhi"})
    assert "LEAK" not in logged["content"]


def test_file_only_request_counts_as_media_for_admission():
    from llm_bawt.service.ordinary_turn_queue import payload_has_media

    assert payload_has_media({"messages": [{"role": "user", "content": [
        {"type": "text", "text": ""}, {"type": "file", "file": {"filename": "a.txt", "data": ""}}]}]})


def test_no_store_marker_is_honoured():
    req = SimpleNamespace(messages=[SimpleNamespace(role="user", content=[
        {"type": "image_url", "image_url": {"url": "data:x"}, "no_store": True}])])
    assert pa.requests_no_store(req)
