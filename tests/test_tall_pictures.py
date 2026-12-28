"""A long picture reaches the model as readable parts; everything else stays one (TASK-4662)."""

from __future__ import annotations

import asyncio
import base64
import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from llm_bawt.mcp_server import server as _server  # noqa: F401  registers the tools
from llm_bawt.mcp_server import attachment_tools
from llm_bawt.media.asset_kinds import FULL_SIZE_IMAGE_KIND, IMAGE_KIND, is_tall
from llm_bawt.media.attached_files import locked_turn_files
from llm_bawt.media.tall_pictures import MAX_PARTS, PART_PIXELS, picture_count, picture_parts
from llm_bawt.service.agent_turn_files import FILE_BACKENDS
from llm_bawt.service.schemas import ChatCompletionRequest, ChatMessage
from llm_bawt.service.stream_request_attachments import resolve_attachment_ids
from llm_bawt.service.turn_attachments import TurnAttachments
from llm_bawt.tools.result_images import take_images

LOG = SimpleNamespace(error=Mock(), warning=Mock(), info=Mock())


def _png(width: int, height: int, fmt: str = "PNG", **save) -> bytes:
    """A picture whose rows tell how far down they are."""
    column = Image.new("L", (1, height))
    column.putdata([y * 255 // height for y in range(height)])
    buffer = io.BytesIO()
    column.resize((width, height)).convert("RGB").save(buffer, fmt, **save)
    return buffer.getvalue()


def _open(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


@pytest.mark.parametrize("width,height,mime,tall", [
    (1280, 9000, "image/png", True), (2560, 4400, "image/png", True), (1440, 3000, "image/png", True),
    (390, 1700, "image/webp", True), (1080, 9000, "image/jpeg", True),
    (3024, 5376, "image/jpeg", False), (1080, 2400, "image/png", False), (904, 2316, "image/png", False),
    (1440, 3120, "image/png", False), (1290, 2796, "image/png", False), (2400, 3600, "image/png", False),
    (9000, 1280, "image/png", False), (100, 400, "image/png", False), (None, None, None, False),
])
def test_what_counts_as_tall(width, height, mime, tall):
    # The same cases as the browser's rule, bawthub lib/tallPicture.test.ts.
    assert is_tall(width, height, mime) is tall


def test_parts_cover_the_whole_picture_in_order_at_a_size_no_model_shrinks():
    parts = picture_parts(_png(1280, 6000))
    assert parts.first == 1 and parts.last == parts.total == len(parts.pictures) and parts.next is None
    ends = []
    for data in parts.pictures:
        image = _open(data).convert("L")
        assert image.width == 1280 and max(image.size) <= 1568 and image.width * image.height <= PART_PIXELS
        strip = next(y for y in range(image.height) if image.getpixel((1279, y)) or y > 60)
        ends.append((image.getpixel((1200, strip + 2)), image.getpixel((1200, image.height - 1))))
    assert ends[0][0] <= 5 and ends[-1][1] >= 250
    for (_, bottom), (top, _) in zip(ends, ends[1:]):
        assert top <= bottom  # each part starts before the last one ended


def test_a_long_picture_shows_some_parts_and_can_go_on():
    raw = _png(1280, 30000)
    parts = picture_parts(raw, more='attachment_get ref="x"')
    assert len(parts.pictures) == MAX_PARTS and parts.next == MAX_PARTS + 1
    rest = picture_parts(raw, first=parts.next, limit=100)
    assert rest.first == parts.next and rest.last == rest.total == parts.total
    assert picture_parts(raw, first=999).first == parts.total


def test_narrow_and_transparent_pictures_keep_to_the_size_limit():
    buffer = io.BytesIO()
    Image.new("RGBA", (120, 5000), (0, 0, 0, 0)).save(buffer, "PNG")
    for data in picture_parts(buffer.getvalue(), limit=2, more="a tool with quite a long name").pictures:
        assert max(_open(data).size) <= 1568


def test_a_known_page_is_split_as_soon_as_it_would_shrink():
    raw = _png(1280, 1900)
    assert picture_parts(raw) is None
    assert picture_parts(raw, page=True).total == 3
    assert picture_parts(_png(1280, 700), page=True).total == 1
    assert picture_parts(b"not a picture") is None


def test_a_long_picture_is_stored_at_its_own_size_and_a_photo_is_not():
    stored = IMAGE_KIND.prepare(_png(1280, 6000), "image/png")
    assert (stored.width, stored.height) == (1280, 6000)
    assert max(_open(stored.blobs[2].data).size) == 1024
    photo = IMAGE_KIND.prepare(_png(1500, 2700, "JPEG"), "image/jpeg")
    assert max(photo.width, photo.height) == 1568


class _Store:
    """Real prepared pictures behind the calls the resolver makes."""

    def __init__(self, **pictures):
        self.rows = {}
        for asset_id, (raw, mime) in pictures.items():
            kind = FULL_SIZE_IMAGE_KIND if mime == "image/jpeg" else IMAGE_KIND
            self.rows[asset_id] = (kind.prepare(raw, mime), mime)

    def stat(self, asset_id):
        prepared, mime = self.rows[asset_id]
        return SimpleNamespace(kind="image", width=prepared.width, height=prepared.height, original_mime_type=mime)

    def read_variant(self, asset_id, variant):
        blob = next(b for b in self.rows[asset_id][0].blobs if b.variant == variant)
        return blob.data, blob.mime

    def read_preview_as_data_url(self, asset_id):
        return "data:image/webp;base64," + base64.b64encode(self.read_variant(asset_id, "preview")[0]).decode()


def _resolve(store, *ids, **kw):
    return asyncio.run(resolve_attachment_ids(list(ids), store, log=LOG, **kw))


def test_a_stored_long_picture_goes_in_parts_and_a_photo_whole():
    store = _Store(ma_long=(_png(1280, 6000), "image/png"), ma_photo=(_png(2000, 4000, "JPEG"), "image/jpeg"))
    images, refs = _resolve(store, "ma_photo", "ma_long")
    assert refs == [{"asset_id": "ma_photo", "kind": "image"}, {"asset_id": "ma_long", "kind": "image"}]
    assert len(images) > 5 and picture_count(images) == 2
    assert "continues" not in images[0] and "continues" not in images[1] and images[2]["continues"]
    assert all(image["skip_save"] for image in images)


def test_a_steer_never_carries_more_pictures_than_the_bridge_takes():
    long = (_png(1280, 9000), "image/png")
    store = _Store(ma_a=long, ma_b=long, ma_photo=(_png(800, 600, "JPEG"), "image/jpeg"))
    images, _ = _resolve(store, "ma_a", "ma_photo", "ma_b", max_pictures=8)
    assert len(images) == 7 and picture_count(images) == 3


def test_an_unreadable_original_still_goes_as_its_preview():
    store = _Store(ma_long=(_png(1280, 6000), "image/png"))
    store.read_variant = Mock(side_effect=FileNotFoundError("gone"))
    store.read_preview_as_data_url = lambda asset_id: "data:image/webp;base64,UA=="
    images, _ = _resolve(store, "ma_long")
    assert images == [{"mimeType": "image/webp", "content": "UA==", "skip_save": True}]


@pytest.mark.parametrize("backend", [sorted(FILE_BACKENDS)[0], None])
def test_a_private_long_picture_is_shown_in_parts_and_filed_whole(monkeypatch, backend):
    monkeypatch.setattr("llm_bawt.service.stream_request_attachments.get_media_store", Mock(return_value=None))
    monkeypatch.setattr("llm_bawt.service.turn_attachments.requests_no_store", lambda request: True)
    content = base64.b64encode(_png(1280, 6000)).decode()
    request = ChatCompletionRequest(messages=[ChatMessage(role="user", content=[
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{content}"}, "filename": "page.png"}])])
    turn = asyncio.run(TurnAttachments.resolve(
        request, client=SimpleNamespace(_backend_name=backend), bot_id="b", user_id="u", log=LOG))
    assert len(turn.images) > 5 and picture_count(turn.images) == 1
    if backend is None:
        assert turn.private_files == []
        return
    assert all(image["no_store"] and image["skip_save"] for image in turn.images)
    [file] = turn.private_files
    assert file["content"] == content and file["save_only"] and file["no_store"] and file["filename"] == "page.png"


def test_a_picture_that_did_not_load_is_still_missed_beside_a_long_one():
    parts = [{"mimeType": "image/webp", "content": "UA==", "skip_save": True},
             {"mimeType": "image/webp", "content": "UA==", "skip_save": True, "continues": True}]
    original = {"mimeType": "image/webp", "content": "UA==", "save_only": True}
    prompt, _ = locked_turn_files("hi", [*parts, original, original])
    assert "1 image(s)" in prompt
    assert locked_turn_files("hi", [*parts, original])[0] == "hi"


def test_attachment_get_goes_through_a_long_upload(monkeypatch):
    asset = "ma_" + "0" * 26
    store = _Store(**{asset: (_png(1280, 12000), "image/png")})
    monkeypatch.setattr("llm_bawt.media.get_media_store", lambda: store)
    monkeypatch.setattr(attachment_tools, "may_read_asset", lambda *a: True)
    out = asyncio.run(attachment_tools.attachment_get(asset))
    [item] = out[-1]["items"]
    assert len(out) == 9 and item["parts"].startswith("1-8 of ") and "part=9" in item["note"]
    rest = asyncio.run(attachment_tools.attachment_get(asset, part=9))
    assert rest[-1]["items"][0]["parts"].startswith("9-") and "note" not in rest[-1]["items"][0]


def test_a_tools_long_picture_is_split_once():
    block = SimpleNamespace(type="image", mime_type="image/png", data=base64.b64encode(_png(1280, 5000)).decode())
    images: list[str] = []
    assert take_images(SimpleNamespace(content=[block]), images) == "" and len(images) > 4
    again: list[str] = []
    parts = [SimpleNamespace(type="image", mime_type="image/webp", data=url.split(",", 1)[1]) for url in images]
    take_images(SimpleNamespace(content=parts), again)
    assert again == images
