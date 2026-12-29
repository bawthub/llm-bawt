"""pdf_convert stores a converted PDF in media and caches it (TASK-2796)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import itertools
import json
import socket
from types import SimpleNamespace

import pytest

from llm_bawt.mcp_server import pdf_tools

PDF = b"%PDF-1.7\n" + b"x" * 64
PNG = b"\x89PNG\r\n\x1a\n" + b"y" * 32
SOURCE = "ma_" + "0" * 26
MARK = "<!-- docconv:figure -->"


class FakeStore:
    """Just the media-store surface pdf_convert touches, in memory."""

    def __init__(self):
        self.rows: dict[str, dict] = {}
        self.blobs: dict[str, bytes] = {}
        self._ids = (f"ma_{n:026d}" for n in itertools.count(1))
        self.db = self
        self._add(PDF, "application/pdf", filename="Quarterly Report.pdf", asset_id=SOURCE)

    def _add(self, data, mime, *, filename=None, storage_key=None, asset_id=None):
        if storage_key:
            existing = self.get_by_storage_key(storage_key)
            asset_id = existing["id"] if existing else None
        asset_id = asset_id or next(self._ids)
        self.rows[asset_id] = {"id": asset_id, "sha256": hashlib.sha256(data).hexdigest(), "mime_type": mime,
                               "size_bytes": len(data), "filename": filename, "storage_key": storage_key}
        self.blobs[asset_id] = data
        return SimpleNamespace(id=asset_id)

    # db surface
    def get_by_id(self, asset_id):
        return self.rows.get(asset_id)

    def get_many(self, ids):
        return [self.rows[i] for i in ids if i in self.rows]

    def get_by_storage_key(self, key):
        return next((r for r in self.rows.values() if r["storage_key"] == key), None)

    # store surface
    def read_variant(self, asset_id, variant):
        assert variant == "original"
        if asset_id not in self.blobs:
            raise FileNotFoundError(asset_id)
        return self.blobs[asset_id], self.rows[asset_id]["mime_type"]

    def upload(self, raw, mime, source, owner, expires_at=None, *, filename=None, kind=None, replace_key=None,
               private_session=None, for_bot=None):
        assert source == "tool_generated"
        return self._add(raw, mime, filename=filename, storage_key=f"named/{replace_key}" if replace_key else None)

    def upload_file(self, raw, mime, source, owner, *, filename=None, expires_at=None, private_session=None):
        return self._add(raw, mime, filename=filename)


@pytest.fixture
def store(monkeypatch):
    fake = FakeStore()
    monkeypatch.setattr("llm_bawt.media.get_media_store", lambda: fake)
    monkeypatch.setattr(pdf_tools, "_owner", lambda: "owner")
    monkeypatch.setenv("LLM_BAWT_AGENT_ORIGIN", "http://app:8642")
    monkeypatch.setenv("LLM_BAWT_PUBLIC_ORIGIN", "")
    return fake


@pytest.fixture
def converter(monkeypatch):
    calls: list[int] = []

    async def convert(pdf: bytes, max_pages: int) -> dict:
        assert pdf == PDF
        calls.append(max_pages)
        return {
            "markdown": f"# Report\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n{MARK}\n\nText.\n\n{MARK}\n",
            "figure_mark": MARK,
            "figures": [
                {"page": 2, "caption": "Revenue [by] quarter", "png_base64": base64.b64encode(PNG).decode()},
                {"page": 3, "caption": None, "png_base64": None},
            ],
            "pages_total": 12,
            "pages_converted": 12,
            "timed_out": False,
        }

    monkeypatch.setattr(pdf_tools, "_convert", convert)
    return calls


def test_converts_stores_links_and_then_hits_the_cache(store, converter):
    first = asyncio.run(pdf_tools.pdf_convert(SOURCE))

    assert first["cached"] is False and "error" not in first
    figure, missing = first["figures"]
    assert figure["page"] == 2 and figure["agent_url"] == f"http://app:8642/v1/uploads/{figure['asset_id']}"
    assert store.blobs[figure["asset_id"]] == PNG
    assert "asset_id" not in missing
    md_id = first["markdown"]["asset_id"]
    assert store.rows[md_id]["filename"] == "Quarterly-Report.md"
    markdown = store.blobs[md_id].decode()
    assert MARK not in markdown and "| 1 | 2 |" in markdown
    assert f"![Figure 1, page 2: Revenue by quarter]({figure['url']})" in markdown
    assert "*[Figure 2, page 3: image not extracted]*" in markdown
    assert first["truncated"] is False

    second = asyncio.run(pdf_tools.pdf_convert(f"/api/chat/uploads/{SOURCE}"))
    assert converter == [pdf_tools.DEFAULT_MAX_PAGES]
    assert second["cached"] is True
    assert second["markdown"] == first["markdown"] and second["figures"] == first["figures"]


def test_a_private_sessions_result_is_its_own_and_never_reused(store, converter, monkeypatch):
    monkeypatch.setattr("llm_bawt.mcp_server.turn_user.current_private_session", lambda: "private-1")
    uploads = []
    for name in ("upload", "upload_file"):
        real = getattr(store, name)
        monkeypatch.setattr(store, name, lambda *a, _real=real, **k: uploads.append(k) or _real(*a, **k))
    for _ in range(2):
        assert asyncio.run(pdf_tools.pdf_convert(SOURCE))["cached"] is False
    assert len(uploads) == 4 and all(k["private_session"] == "private-1" for k in uploads)


def test_text_from_returns_the_markdown_in_chunks(store, converter, monkeypatch):
    assert "text" not in asyncio.run(pdf_tools.pdf_convert(SOURCE))
    monkeypatch.setattr(pdf_tools, "TEXT_CHUNK_CHARS", 30)
    text, start = "", 0
    while start is not None:
        page = asyncio.run(pdf_tools.pdf_convert(SOURCE, text_from=start))
        text, start = text + page["text"], page["text_next"]
    assert text == store.blobs[page["markdown"]["asset_id"]].decode()
    assert len(converter) == 1


def test_cache_is_ignored_when_a_stored_asset_is_gone(store, converter):
    first = asyncio.run(pdf_tools.pdf_convert(SOURCE))
    del store.rows[first["markdown"]["asset_id"]]

    again = asyncio.run(pdf_tools.pdf_convert(SOURCE))
    assert again["cached"] is False and len(converter) == 2
    manifest_row = store.get_by_storage_key(f"named/{pdf_tools._cache_key(store.rows[SOURCE]['sha256'], 100)}")
    assert json.loads(store.blobs[manifest_row["id"]])["markdown"] == again["markdown"]


def test_cache_is_ignored_when_a_stored_blob_is_gone(store, converter):
    first = asyncio.run(pdf_tools.pdf_convert(SOURCE))
    del store.blobs[first["markdown"]["asset_id"]]  # row kept, file wiped

    again = asyncio.run(pdf_tools.pdf_convert(SOURCE))
    assert again["cached"] is False and len(converter) == 2


@pytest.mark.parametrize("missing", [{"errors": ["page 3 failed"]}, {"timed_out": True}])
def test_a_partial_result_is_reported_and_converted_again_later(store, converter, monkeypatch, missing):
    whole = pdf_tools._convert

    async def partial(pdf, max_pages):
        return {**await whole(pdf, max_pages), **missing}

    monkeypatch.setattr(pdf_tools, "_convert", partial)
    first = asyncio.run(pdf_tools.pdf_convert(SOURCE))
    assert missing.items() <= first.items()
    # Reading on in chunks must not convert again.
    assert asyncio.run(pdf_tools.pdf_convert(SOURCE, text_from=0))["cached"] is True

    later = pdf_tools.time.time() + pdf_tools.PARTIAL_REUSE_SECONDS + 1
    monkeypatch.setattr(pdf_tools, "time", SimpleNamespace(time=lambda: later))
    assert asyncio.run(pdf_tools.pdf_convert(SOURCE))["cached"] is False
    assert len(converter) == 2


def test_missing_converter_is_reported_as_not_installed(store, monkeypatch):
    with socket.socket() as sock:  # a local port with nothing listening
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("LLM_BAWT_DOCCONV_URL", f"http://127.0.0.1:{port}")

    out = asyncio.run(pdf_tools.pdf_convert(SOURCE))
    assert "isn't installed" in out["error"]


def test_non_pdf_and_foreign_refs_are_refused(store, converter):
    store._add(PNG, "image/png", asset_id="ma_" + "9" * 26)
    assert "not a PDF" in asyncio.run(pdf_tools.pdf_convert("ma_" + "9" * 26))["error"]
    assert "error" in asyncio.run(pdf_tools.pdf_convert("https://evil.example/x.pdf"))
    assert converter == []


def test_extra_figure_marks_without_figures_are_dropped():
    out = pdf_tools._link_figures(f"a{MARK}b{MARK}c", MARK, [{"index": 1, "page": None, "caption": None}])
    assert out == "a*[Figure 1: image not extracted]*bc"
