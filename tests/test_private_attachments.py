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
    assert inline == [{"mimeType": "image/png", "content": PNG, "filename": "a.png", "no_store": True}]
    assert refs == [{"kind": "image", "inline": True, "filename": "a.png",
                     "mime_type": "image/png", "size_bytes": len(PNG) * 3 // 4}]


def test_file_parts_to_a_private_bot_are_dropped_unread():
    msg = _msg(
        {"type": "file", "file": {"filename": "notes.md", "mime_type": "text/markdown", "data": _b64(b"# hi")}},
        {"type": "file", "file": {"filename": "r.pdf", "mime_type": "application/pdf", "data": _b64(b"%PDF")}},
    )
    assert pa.drop_private_files(msg, log=log) == 2
    assert msg.content == [{"type": "text", "text": "look"}]


def test_history_keeps_the_placeholder():
    ph = pa.placeholder("image", "a.png", "image/png", 4)
    msgs = [{"attachments": [ph]}]
    enrich_attachments_for_messages(msgs, SimpleNamespace(get_by_id=lambda _id: None))
    assert msgs[0]["attachments"] == [ph]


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
    # A lost vault entry (restart, TTL, eviction) fails the turn visibly.
    pa._vault.clear()
    with pytest.raises(pa.InlineAttachmentLost, match="Attach it again"):
        pa.restore_inline_data(row)


def _file_payload(body: bytes) -> dict:
    return {"user_message_id": "m1", "messages": [{"role": "user", "content": [
        {"type": "text", "text": "look"},
        {"type": "file", "file": {"filename": "n.md", "mime_type": "text/markdown", "data": _b64(body)}},
    ]}]}


def test_identical_retry_gets_the_same_vault_key_and_different_bytes_do_not():
    a = pa.vault_inline_data(_file_payload(b"one"))
    again = pa.vault_inline_data(_file_payload(b"one"))
    other = pa.vault_inline_data(_file_payload(b"two"))
    assert a == again
    assert a[pa.VAULT_FIELD] != other[pa.VAULT_FIELD]
    # The key is a salted hash, not a plain digest of the content.
    import hashlib
    assert hashlib.sha256(b"one").hexdigest() not in str(a)


def test_eviction_fails_visibly_instead_of_dropping_the_file():
    pa._vault.clear()
    first = pa.vault_inline_data(_file_payload(b"first"))
    for i in range(pa._VAULT_MAX):
        pa.vault_inline_data(_file_payload(f"n{i}".encode()))
    with pytest.raises(pa.InlineAttachmentLost):
        pa.restore_inline_data(first)


@pytest.mark.parametrize("raw,expected", [
    ("text/plain; charset=utf-8", "text/plain"),
    ('text/plain"><x', "text/plainx"),
    ("garbage", "application/octet-stream"),
    (None, "application/octet-stream"),
])
def test_clean_mime(raw, expected):
    assert pa.clean_mime(raw) == expected


def test_file_only_request_counts_as_media_for_admission():
    from llm_bawt.service.ordinary_turn_queue import payload_has_media

    assert payload_has_media({"messages": [{"role": "user", "content": [
        {"type": "text", "text": ""}, {"type": "file", "file": {"filename": "a.txt", "data": ""}}]}]})


def test_no_store_marker_is_honoured():
    req = SimpleNamespace(messages=[SimpleNamespace(role="user", content=[
        {"type": "image_url", "image_url": {"url": "data:x"}, "no_store": True}])])
    assert pa.requests_no_store(req)


def test_upload_route_refuses_a_private_destination_before_storing(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from llm_bawt.service.routes import uploads

    monkeypatch.setattr(pa, "bot_is_private", lambda bot, engine=None: bot == "secretbot")
    monkeypatch.setattr(uploads, "_store", lambda: _ExplodingStore())
    app = FastAPI()
    app.include_router(uploads.router)
    client = TestClient(app)
    res = client.post("/v1/uploads?source=chat_upload&target_bot=secretbot",
                      headers={"X-Entity-Id": "user1"},
                      json={"data_url": f"data:image/png;base64,{PNG}"})
    assert res.status_code == 409 and res.json()["detail"] == "private_target"
