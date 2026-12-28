"""A Playground page's picture travels in messages the browser's connection accepts (TASK-4662)."""
from __future__ import annotations

import asyncio
import base64
import json
import re

import pytest

from llm_bawt.integrations.web_browse import HiddenBrowser
from llm_bawt.playground import picture

#: What the MCP client accepts in one server-sent event.
LIMIT = 1024 * 1024


class Service:
    """The Playwright service: runs the four steps and echoes the code, as the real one does."""

    def __init__(self, image: bytes):
        self.image, self.source, self.largest = base64.b64encode(image).decode(), "", 0

    async def run(self, code: str) -> str:
        if "itemSource.push" in code:
            self.source += json.loads(re.search(r'"[^"]*"', code)[0])
            found = {"sent": True}
        elif "drawPlaygroundItem({" in code:
            found = {"length": len(self.image), "missing": 1}
        elif "itemPicture.slice" in code:
            start, end = json.loads(re.search(r"\[\d+, \d+\]", code)[0])
            found = {"slice": self.image[start:end]}
        else:
            found = {"ready": True}
        answer = f"### Result\n{json.dumps(found)}\n### Ran Playwright code\n{code}"
        self.largest = max(self.largest, len(json.dumps(answer)))
        return answer


@pytest.mark.parametrize("size", [10, 3_000_000])
def test_a_large_page_and_its_picture_stay_under_the_message_limit(monkeypatch, size):
    image, text = bytes(range(256)) * (size // 256 + 1), 'é"\\\n' * (size // 5 + 1)
    service = Service(image)

    async def idle(self):
        await asyncio.Event().wait()
    monkeypatch.setattr(HiddenBrowser, "_serve", idle)
    monkeypatch.setattr(HiddenBrowser, "_run", lambda self, code: service.run(code))
    monkeypatch.setattr(HiddenBrowser, "close", lambda self: asyncio.sleep(0, self._task.cancel()))

    made = asyncio.run(picture.draw_page("html", text))
    assert made == picture.PagePicture(image, 1)
    assert base64.b64decode(service.source).decode() == text
    assert service.largest < LIMIT
