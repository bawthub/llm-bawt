"""What a Playground page looks like, for a bot (TASK-4662).

The app itself draws it: BawtHub's bare ``/playground-picture`` page shows the
content with the viewer's own frame, styles and mockup tags, and copies it the
way Copy screenshot does. It runs in the hidden browser, which isn't signed in,
so the content and the uploads it shows are passed in, and nothing is opened, or
marked read, as the user.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass

from llm_bawt.integrations.web_browse import BrowseError, HiddenBrowser
from llm_bawt.service_urls import web_url

DEFAULT_WIDTH = 1280

#: Most base64 in one message. The connection to the browser refuses a message
#: over 1 MB, and an answer repeats the code it was asked to run, so both the
#: page's source and its picture travel in slices.
SLICE = 700_000

#: Most bytes of uploads passed in for one page; the rest count as missing.
MAX_UPLOADS = 24_000_000

_UPLOAD = r"/api/chat/uploads/(ma_[0-9A-Za-z]{10,40})(?:/(thumb|preview|full))?(?![0-9A-Za-z/])"
#: The viewer hands a web page only the uploads its src and poster name
#: (`withMediaBridge`); a document's own links load as they are.
_SHOWN = {"html": re.compile(r"""\s(?:src|poster)\s*=\s*["'](?:https?://[^"'\s/]+)?""" + _UPLOAD, re.IGNORECASE),
          "markdown": re.compile(_UPLOAD)}

#: Reads an upload by id and variant ("original", "thumb", "preview", "full"): its bytes and type, or None.
ReadUpload = Callable[[str, str], "tuple[bytes, str] | None"]

_OPEN = r"""async (page) => {
  const ask = %s;
  // The app asks for uploads itself; a sandboxed page's own requests fail, as they do in the viewer.
  await page.route('**/api/chat/uploads/**', async (route) => {
    const path = decodeURI(route.request().url()).replace(/^https?:\/\/[^/]+|[?#].*$/g, '');
    const file = route.request().frame() === page.mainFrame()
      ? await page.evaluate((path) => window.itemParts[path]?.join(''), path) : null;
    if (!file) return route.abort();
    const [contentType, body] = file.split(',');
    // This code has no Buffer; Playwright only asks one for its length and its base64.
    await route.fulfill({ contentType, body: { length: body.length * 3 / 4 - (body.match(/=*$/)[0].length), toString: () => body } });
  });
  await page.setViewportSize({ width: Math.max(ask.width, 320), height: 900 });
  await page.goto(ask.url, { waitUntil: 'domcontentloaded', timeout: 20000 });
  await page.waitForFunction(() => typeof window.drawPlaygroundItem === 'function', null, { timeout: 20000 });
  await page.evaluate(() => { window.itemParts = {}; });
  return { ready: true };
}"""

_SEND = r"""async (page) => {
  await page.evaluate(([name, slice]) => { (window.itemParts[name] ??= []).push(slice); }, %s);
  return { sent: true };
}"""

_DRAW = r"""async (page) => page.evaluate(async (ask) => {
  const bytes = Uint8Array.from(atob(window.itemParts.source.join('')), (char) => char.charCodeAt(0));
  const made = await window.drawPlaygroundItem({ ...ask, text: new TextDecoder().decode(bytes) });
  window.itemPicture = made.image;
  return { length: made.image.length, missing: made.missing, slice: made.image.slice(0, ask.slice) };
}, %s)"""

_FETCH = r"""async (page) => page.evaluate(
  ([from, to]) => ({ slice: window.itemPicture.slice(from, to) }), %s)"""


class PictureUnavailable(Exception):
    """No picture could be made. The message is for the bot."""


@dataclass(frozen=True)
class PagePicture:
    data: bytes
    #: Pictures or embedded parts of the page that couldn't be included.
    missing: int


def _page_url() -> str:
    # The address the hidden browser is known to reach, when the install names one.
    origin = os.getenv("BAWTHUB_BROWSER_CHECK_ORIGIN", "").strip().rstrip("/")
    return f"{origin or web_url()}/playground-picture"


def shown_uploads(kind: str, text: str) -> list[tuple[str, str]]:
    """``(id, variant)`` of each upload the viewer would show in the page; no variant is the original."""
    return list(dict.fromkeys(_SHOWN[kind].findall(text))) if kind in _SHOWN else []


def _uploads(kind: str, text: str, read: ReadUpload) -> dict[str, str]:
    """Each upload the viewer would show in the page, by path, as ``type,base64``."""
    found: dict[str, str] = {}
    room = MAX_UPLOADS
    for asset_id, variant in shown_uploads(kind, text):
        upload = read(asset_id, variant or "original")
        if upload is None or len(upload[0]) > room:
            continue
        room -= len(upload[0])
        path = f"/api/chat/uploads/{asset_id}" + (f"/{variant}" if variant else "")
        found[path] = f"{upload[1]},{base64.b64encode(upload[0]).decode()}"
    return found


async def draw_page(kind: str, text: str, read_upload: ReadUpload, *, width: int = DEFAULT_WIDTH) -> PagePicture:
    """The whole page as one PNG, ``width`` CSS pixels wide."""
    parts = await asyncio.to_thread(_uploads, kind, text, read_upload)
    parts["source"] = base64.b64encode(text.encode()).decode()
    browser = HiddenBrowser()
    try:
        await browser.value(_OPEN % json.dumps({"url": _page_url(), "width": width}))
        for name, part in parts.items():
            for start in range(0, len(part), SLICE):
                await browser.value(_SEND % json.dumps([name, part[start:start + SLICE]]))
        made = await browser.value(_DRAW % json.dumps({"kind": kind, "width": width, "slice": SLICE}))
        # The first slice comes along: every message to the browser costs about half a second.
        slices = [made["slice"]] + [(await browser.value(_FETCH % json.dumps([start, start + SLICE])))["slice"]
                                    for start in range(SLICE, made["length"], SLICE)]
        return PagePicture(base64.b64decode("".join(slices)), int(made.get("missing") or 0))
    except BrowseError as error:
        raise PictureUnavailable(f"The page's picture couldn't be made ({error})") from error
    except (KeyError, ValueError) as error:
        raise PictureUnavailable("The page's picture couldn't be made.") from error
    finally:
        await browser.close()
