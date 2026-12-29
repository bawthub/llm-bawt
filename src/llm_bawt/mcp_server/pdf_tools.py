"""``pdf_convert``: a stored PDF becomes Markdown plus figure images (TASK-2796).

The conversion runs in the optional ``docconv`` service (Docling on CPU,
``Dockerfile.docconv-cpu``), reached on the internal network at
``LLM_BAWT_DOCCONV_URL`` (default ``http://docconv:8690``). An install without
that service gets a clear "not installed" answer instead of a failure.

The tool reads the PDF from BawtHub media (a chat upload id or URL, or a task
UI upload), sends it to the converter, stores the Markdown and every figure
back in media and returns their URLs. Figures are linked from the Markdown in
place, so an agent can read the text first and fetch only the images it needs.

Results are cached per source content and page cap: a manifest in a named
media slot (``named/pdf-convert/<sha256>-p<cap>.json``) maps the PDF to the
stored assets, so the same PDF converts once. A result with pages missing is
reused only for ``PARTIAL_REUSE_SECONDS``, long enough to read it in chunks.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import time
from typing import Any

import httpx
from agent_bridge.shared_tls import shared_tls

from llm_bawt.media.serializers import public_urls

from llm_bawt.service_urls import web_url
from .registry import mcp
from .tool_access import Access
from .task_images import ImageRefError, parse_image_ref

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://docconv:8690"
DEFAULT_MAX_PAGES = 100
MAX_PAGES_CAP = 300
MAX_PDF_BYTES = 100 * 1024 * 1024
#: The converter's own per-document limit is 600 s; allow for queueing behind one.
CONVERT_TIMEOUT = httpx.Timeout(1300.0, connect=5.0)
CACHE_VERSION = 1
PARTIAL_REUSE_SECONDS = 3600
#: Markdown characters one ``text_from`` read returns.
TEXT_CHUNK_CHARS = 20_000
_SOURCE = "tool_generated"
_NOT_INSTALLED = (
    "The PDF converter isn't installed on this BawtHub (no docconv service at {url}). "
    "An admin can turn it on with the optional converter image."
)


class PdfConvertError(RuntimeError):
    """A failure to report to the caller as ``{"error": ...}``."""


def _converter_url() -> str:
    return (os.environ.get("LLM_BAWT_DOCCONV_URL", "").strip() or DEFAULT_URL).rstrip("/")


def converter_ready() -> bool:
    """Whether this install's converter answers right now (blocking, brief)."""
    try:
        return httpx.get(f"{_converter_url()}/health", timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


def _agent_url(asset_id: str) -> str:
    origin = (os.environ.get("LLM_BAWT_AGENT_ORIGIN", "") or "").rstrip("/")
    return f"{origin}/v1/uploads/{asset_id}"


def _links(asset_id: str, kind: str) -> dict[str, str]:
    return {"asset_id": asset_id, "url": public_urls(asset_id, kind)["url"], "agent_url": _agent_url(asset_id)}


def _cache_key(sha256: str, max_pages: int) -> str:
    return f"pdf-convert/v{CACHE_VERSION}-{sha256}-p{max_pages}.json"


# --------------------------------------------------------------------------
# Blocking media-store work (always called through asyncio.to_thread)
# --------------------------------------------------------------------------


def _read_source(asset_id: str) -> bytes:
    from llm_bawt.media import get_media_store

    data, _mime = get_media_store().read_variant(asset_id, "original")
    return data


async def _fetch_task_upload(path: str) -> bytes:
    """A task-UI upload from BawtHub's internal serve route (no sign-in there)."""
    async with httpx.AsyncClient(verify=shared_tls(), timeout=60.0, follow_redirects=False) as client:
        resp = await client.get(f"{web_url()}{path}")
    if resp.status_code == 404:
        raise PdfConvertError(f"no stored upload at {path}")
    if resp.status_code != 200:
        raise PdfConvertError(f"BawtHub returned {resp.status_code} for {path}")
    if len(resp.content) > MAX_PDF_BYTES:
        raise PdfConvertError(f"{path} is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB")
    return resp.content


def _cached(key: str) -> dict[str, Any] | None:
    """The stored manifest for ``key`` if it and every asset it names still exist."""
    from llm_bawt.media import get_media_store

    store = get_media_store()
    if store.db is None:
        return None
    row = store.db.get_by_storage_key("named/" + key)
    if row is None:
        return None
    try:
        data, _mime = store.read_variant(row["id"], "original")
        manifest = json.loads(data)
    except Exception:  # a damaged slot just converts again and overwrites it
        logger.warning("pdf_convert: unreadable cache manifest %s", key, exc_info=True)
        return None
    if manifest["timed_out"] or manifest.get("errors"):
        if time.time() - manifest.get("converted_at", 0) > PARTIAL_REUSE_SECONDS:
            return None
    ids = [manifest["markdown"]["asset_id"]] + [f["asset_id"] for f in manifest["figures"] if f.get("asset_id")]
    if len(store.db.get_many(ids)) != len(set(ids)):
        return None
    try:  # a row can outlive its blob (wiped volume, partial restore); convert again then
        store.read_variant(manifest["markdown"]["asset_id"], "original")
    except FileNotFoundError:
        return None
    return manifest


def _store_result(result: dict[str, Any], *, key: str, filename: str, owner: str | None) -> dict[str, Any]:
    from llm_bawt.media import get_media_store

    from .turn_user import current_bot_id, current_private_session

    store = get_media_store()
    private_session = current_private_session()
    figures: list[dict[str, Any]] = []
    for index, figure in enumerate(result.get("figures") or [], start=1):
        entry: dict[str, Any] = {"index": index, "page": figure.get("page"), "caption": figure.get("caption")}
        if figure.get("png_base64"):
            asset = store.upload(base64.b64decode(figure["png_base64"]), "image/png", _SOURCE, owner,
                                 private_session=private_session, for_bot=current_bot_id())
            entry.update(_links(asset.id, "image"))
        figures.append(entry)

    markdown = _link_figures(result.get("markdown") or "", result.get("figure_mark") or "", figures)
    md_asset = store.upload_file(markdown.encode("utf-8"), "text/markdown", _SOURCE, owner, filename=filename,
                                 private_session=private_session)
    manifest = {
        "markdown": {**_links(md_asset.id, "file"), "chars": len(markdown)},
        "figures": figures,
        "pages_total": result.get("pages_total"),
        "pages_converted": result.get("pages_converted"),
        "truncated": (result.get("pages_converted") or 0) < (result.get("pages_total") or 0),
        "timed_out": bool(result.get("timed_out")),
        "errors": result.get("errors") or [],
        "converted_at": time.time(),
    }
    if not private_session:  # a private result ends with its session, so it is never reused
        store.upload(json.dumps(manifest).encode("utf-8"), "application/json", _SOURCE, owner,
                     kind="file", filename="pdf-convert-manifest.json", replace_key=key)
    return manifest


def _link_figures(markdown: str, mark: str, figures: list[dict[str, Any]]) -> str:
    """Replace each figure mark, in order, with a link to that figure's stored image."""

    def label(figure: dict[str, Any]) -> str:
        text = f"Figure {figure['index']}"
        if figure.get("page"):
            text += f", page {figure['page']}"
        if figure.get("caption"):
            text += ": " + " ".join(re.sub(r"[\[\]]", " ", figure["caption"]).split())
        return text

    def render(figure: dict[str, Any]) -> str:
        if figure.get("url"):
            return f"![{label(figure)}]({figure['url']})"
        return f"*[{label(figure)}: image not extracted]*"

    if not mark:
        return markdown
    pieces = markdown.split(mark)
    out = [pieces[0]]
    for i, rest in enumerate(pieces[1:]):
        out.append(render(figures[i]) if i < len(figures) else "")
        out.append(rest)
    return "".join(out)


# --------------------------------------------------------------------------
# Converter call
# --------------------------------------------------------------------------


async def _convert(pdf: bytes, max_pages: int) -> dict[str, Any]:
    url = _converter_url()
    try:
        async with httpx.AsyncClient(verify=shared_tls(), timeout=CONVERT_TIMEOUT) as client:
            resp = await client.post(f"{url}/convert", params={"max_pages": max_pages}, content=pdf,
                                     headers={"Content-Type": "application/pdf"})
    except httpx.ConnectError as exc:
        raise PdfConvertError(_NOT_INSTALLED.format(url=url)) from exc
    except httpx.TimeoutException as exc:
        raise PdfConvertError("the PDF converter timed out; try a smaller max_pages") from exc
    except httpx.HTTPError as exc:
        raise PdfConvertError(f"the PDF converter could not be reached: {exc}") from exc
    if resp.status_code != 200:
        try:
            detail = resp.json().get("error")
        except ValueError:
            detail = None
        raise PdfConvertError(f"the PDF converter returned {resp.status_code}: {detail or resp.text[:200]}")
    return await asyncio.to_thread(resp.json)  # figures can make this tens of MB


def _pdf_filename(row: dict[str, Any] | None, ref: str) -> str:
    name = (row or {}).get("filename") or ref.rsplit("/", 1)[-1] or "document.pdf"
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", re.sub(r"\.pdf$", "", name, flags=re.IGNORECASE)).strip("-.")
    return f"{stem[:80] or 'document'}.md"


@mcp.tool(
    name="pdf_convert",
    access=Access.NOT_HISTORY,
    description=(
        "PDF in media (ma_ id or upload URL) to Markdown + figure images; returns URLs, plus "
        "text with text_from=0."
    ),
)
async def pdf_convert(ref: str, max_pages: int = DEFAULT_MAX_PAGES,
                      text_from: int | None = None) -> dict[str, Any]:
    """Convert a PDF in BawtHub media to Markdown plus one image per figure.

    ``ref``: a chat upload id (``ma_…``) or upload URL/path. Converts the first
    ``max_pages`` pages (default 100, at most 300). Tables come out as Markdown
    tables; charts, diagrams and photos are stored as images and linked in the
    Markdown where they appear. Returns ``markdown`` and ``figures`` (page,
    caption) with ``url`` for the user and ``agent_url`` to fetch from tools.
    The same PDF converts once; later calls return the cached result.
    ``truncated``, ``timed_out`` or ``errors`` mean text is missing: say so.
    Can't fetch URLs? ``text_from=0`` also returns the Markdown itself as
    ``text``, 20,000 characters at a time; pass ``text_next`` to read on.
    """
    result = await _convert_ref(ref, max_pages)
    if text_from is None or "error" in result:
        return result
    try:
        data = await asyncio.to_thread(_read_source, result["markdown"]["asset_id"])
    except Exception as exc:  # noqa: BLE001 - the links still work
        logger.warning("pdf_convert: stored Markdown unreadable", exc_info=True)
        return {**result, "text_error": f"the converted text could not be read: {type(exc).__name__}"}
    text, start = data.decode("utf-8"), max(0, int(text_from))
    end = start + TEXT_CHUNK_CHARS
    return {**result, "text": text[start:end], "text_next": end if end < len(text) else None}


async def _convert_ref(ref: str, max_pages: int) -> dict[str, Any]:
    value = (ref or "").strip()
    pages = max(1, min(int(max_pages or DEFAULT_MAX_PAGES), MAX_PAGES_CAP))
    try:
        asset_id, stored = parse_image_ref(value)
    except ImageRefError as exc:
        return {"ref": value, "error": str(exc).replace("image reference", "PDF reference")}

    try:
        row = None
        if asset_id:
            row = await asyncio.to_thread(_get_row, asset_id)
            key = _cache_key(row["sha256"], pages)
            cached = await asyncio.to_thread(_cached, key)
            if cached is not None:
                return {"ref": value, "cached": True, **cached}
            pdf = await asyncio.to_thread(_read_source, asset_id)
        else:
            pdf = await _fetch_task_upload(stored)
            key = _cache_key(hashlib.sha256(pdf).hexdigest(), pages)
            cached = await asyncio.to_thread(_cached, key)
            if cached is not None:
                return {"ref": value, "cached": True, **cached}
        if not pdf.startswith(b"%PDF"):
            raise PdfConvertError(f"{value} is not a PDF")
        result = await _convert(pdf, pages)
        owner = await asyncio.to_thread(_owner)
        manifest = await asyncio.to_thread(
            _store_result, result, key=key, filename=_pdf_filename(row, stored), owner=owner)
    except (PdfConvertError, ImageRefError) as exc:
        return {"ref": value, "error": str(exc)}
    except httpx.HTTPError as exc:
        return {"ref": value, "error": f"fetch failed: {exc}"}
    logger.info("pdf_convert %s: %s/%s pages, %d figures", value, manifest["pages_converted"],
                manifest["pages_total"], len(manifest["figures"]))
    return {"ref": value, "cached": False, **manifest}


def _get_row(asset_id: str) -> dict[str, Any]:
    from llm_bawt.media import MediaRegistryUnavailable, get_media_store

    db = get_media_store().db
    if db is None:
        raise MediaRegistryUnavailable()
    row = db.get_by_id(asset_id)
    if row is None:
        raise PdfConvertError(f"unknown upload id: {asset_id}")
    if (row.get("size_bytes") or 0) > MAX_PDF_BYTES:
        raise PdfConvertError(f"{asset_id} is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB")
    return row


def _owner() -> str | None:
    from .turn_user import current_user_id

    return current_user_id() or None
