"""What a Playground page looks like, for a bot (TASK-4662).

The app itself draws it: BawtHub's bare ``/playground-picture`` page shows the
content with the viewer's own frame, styles and mockup tags, and copies it the
way Copy screenshot does. It runs in the hidden browser, which isn't signed in,
so the content is passed in and nothing is opened, or marked read, as the user.
"""
from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass

from llm_bawt.integrations.web_browse import BrowseError, HiddenBrowser
from llm_bawt.service_urls import web_url

DEFAULT_WIDTH = 1280

_DRAW = r"""async (page) => {
  const ask = %s;
  await page.setViewportSize({ width: Math.max(ask.width, 320), height: 900 });
  await page.goto(ask.url, { waitUntil: 'domcontentloaded', timeout: 20000 });
  await page.waitForFunction(() => typeof window.drawPlaygroundItem === 'function', null, { timeout: 20000 });
  return await page.evaluate((item) => window.drawPlaygroundItem(item), { kind: ask.kind, text: ask.text, width: ask.width });
}"""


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


async def draw_page(kind: str, text: str, *, width: int = DEFAULT_WIDTH) -> PagePicture:
    """The whole page as one PNG, ``width`` CSS pixels wide."""
    browser = HiddenBrowser()
    try:
        made = await browser.value(_DRAW % json.dumps(
            {"url": _page_url(), "kind": kind, "text": text, "width": width}))
        return PagePicture(base64.b64decode(made["image"]), int(made.get("missing") or 0))
    except BrowseError as error:
        raise PictureUnavailable(f"The page's picture couldn't be made ({error})") from error
    except (KeyError, ValueError) as error:
        raise PictureUnavailable("The page's picture couldn't be made.") from error
    finally:
        await browser.close()
