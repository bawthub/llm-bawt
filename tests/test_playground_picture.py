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
        self.image, self.parts, self.largest = base64.b64encode(image).decode(), {}, 0

    async def run(self, code: str) -> tuple[str, bool]:
        if ".push(slice)" in code:
            name, part = json.loads(re.search(r'\["[^\]]*\]', code)[0])
            self.parts[name] = self.parts.get(name, "") + part
            found = {"sent": True}
        elif "drawPlaygroundItem({" in code:
            found = {"length": len(self.image), "missing": 1, "slice": self.image[:picture.SLICE]}
        elif "itemPicture.slice" in code:
            start, end = json.loads(re.search(r"\[\d+, \d+\]", code)[0])
            found = {"slice": self.image[start:end]}
        else:
            found = {"ready": True}
        answer = f"### Result\n{json.dumps({'value': found})}\n### Ran Playwright code\n{code}"
        self.largest = max(self.largest, len(json.dumps(answer)))
        return answer, False


@pytest.mark.parametrize("size", [10, 3_000_000])
def test_a_large_page_and_its_picture_stay_under_the_message_limit(monkeypatch, size):
    image, text = bytes(range(256)) * (size // 256 + 1), 'é"\\\n' * (size // 5 + 1)
    service = Service(image)

    async def idle(self):
        await asyncio.Event().wait()
    monkeypatch.setattr(HiddenBrowser, "_serve", idle)
    monkeypatch.setattr(HiddenBrowser, "_answer", lambda self, code: service.run(code))
    monkeypatch.setattr(HiddenBrowser, "close", lambda self: asyncio.sleep(0, self._task.cancel()))

    made = asyncio.run(picture.draw_page("html", text, lambda *_: None))
    assert made == picture.PagePicture(image, 1)
    assert base64.b64decode(service.parts["source"]).decode() == text
    assert service.largest < LIMIT


ONE, TWO = "ma_01MAZSYD50H4EER6ZQN47QDXN6", "ma_01MAZSYDFE9X4GXXVD8CJNJKZ3"


@pytest.mark.parametrize("kind, text, paths", [
    ("html", f'<img src="/api/chat/uploads/{ONE}"><img src="https://app.example/api/chat/uploads/{TWO}/preview?v=1">',
     [f"/api/chat/uploads/{ONE}", f"/api/chat/uploads/{TWO}/preview"]),
    # The viewer doesn't load these either.
    ("html", f'<div style="background:url(/api/chat/uploads/{ONE})"></div>', []),
    ("markdown", f"![](/api/chat/uploads/{ONE})", [f"/api/chat/uploads/{ONE}"]),
    ("text", f"/api/chat/uploads/{ONE}", []),
])
def test_a_page_gets_the_uploads_the_viewer_would_show(kind, text, paths):
    assert list(picture._uploads(kind, text, lambda _id, _variant: (b"x", "image/webp"))) == paths


def test_uploads_past_the_limit_or_unreadable_are_left_out(monkeypatch):
    monkeypatch.setattr(picture, "MAX_UPLOADS", 3)
    text = f'<img src="/api/chat/uploads/{ONE}"><img src="/api/chat/uploads/{TWO}">'
    assert list(picture._uploads("html", text, lambda _id, _variant: (b"xx", "image/webp"))) == [f"/api/chat/uploads/{ONE}"]
    assert picture._uploads("html", text, lambda _id, _variant: None) == {}
