"""TASK-5127: a picture is kept as it was sent, without its metadata; models still get the small one."""

import hashlib
import io
import random
import struct
import zlib

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageCms, PngImagePlugin

from llm_bawt.media.asset_kinds import IMAGE_KIND, full_picture, picture_shape
from llm_bawt.media.store import MediaStore
from llm_bawt.service.routes import uploads
from tests.test_media_library_upload import LibraryFakeDB

SECRET = b"40.4406N 79.9959W"
OWNER = {"X-Entity-Id": "someone"}


def pixels(size, mode="RGB"):
    """A picture no two pixels of which can be assumed equal, so any loss shows."""
    small = Image.frombytes(mode, (40, 40), random.Random(7).randbytes(1600 * len(mode)))
    return small.resize(size, Image.Resampling.BICUBIC)


def gps_exif(orientation=None):
    exif = Image.Exif()
    exif[0x010E] = SECRET.decode()  # ImageDescription
    exif.get_ifd(0x8825)[2] = (40.0, 26.0, 26.0)
    if orientation:
        exif[0x0112] = orientation
    return exif


def saved(image, fmt, **options):
    out = io.BytesIO()
    image.save(out, fmt, **options)
    return out.getvalue()


def opened(raw):
    image = Image.open(io.BytesIO(raw))
    image.load()
    return image


def same_pixels(a, b):
    return opened(a).convert("RGBA").tobytes() == opened(b).convert("RGBA").tobytes()


def jpeg_segment(marker, payload):
    return b"\xff" + bytes([marker]) + struct.pack(">H", len(payload) + 2) + payload


def png_chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


@pytest.mark.parametrize("progressive", [False, True])
def test_a_jpeg_loses_its_metadata_and_nothing_else(progressive):
    plain = saved(pixels((1290, 2796)), "JPEG", quality=90, exif=gps_exif(), icc_profile=ICC,
                  comment=SECRET, progressive=progressive)
    hidden = jpeg_segment(0xE1, b"http://ns.adobe.com/xap/1.0/\x00" + SECRET) + jpeg_segment(0xED, SECRET)
    raw = plain[:2] + hidden + plain[2:] + b"motion clip " + SECRET  # after the picture's end
    full = full_picture(raw)
    assert SECRET in raw and SECRET not in full
    image = opened(full)
    assert (image.format, image.size) == ("JPEG", (1290, 2796))
    assert not dict(image.getexif()) and image.info["icc_profile"] == ICC
    assert same_pixels(raw, full)


@pytest.mark.parametrize("orientation", range(2, 9))
def test_a_phone_photo_stays_upright_and_only_that_is_kept(orientation):
    raw = saved(pixels((400, 300)), "JPEG", exif=gps_exif(orientation))
    full = full_picture(raw)
    assert dict(opened(full).getexif()) == {0x0112: orientation}
    assert SECRET not in full and same_pixels(raw, full)
    assert picture_shape(full) == picture_shape(raw)


def test_a_jpeg_thumbnail_of_the_uncropped_picture_goes():
    raw = saved(pixels((60, 60)), "JPEG")
    assert raw[2:4] == b"\xff\xe0"
    end = 4 + struct.unpack(">H", raw[4:6])[0]
    jfif = raw[6:18] + b"\x05\x05" + SECRET.ljust(75, b"!")
    full = full_picture(raw[:2] + jpeg_segment(0xE0, jfif) + jpeg_segment(0xE0, b"JFXX\x00" + SECRET) + raw[end:])
    assert SECRET not in full and same_pixels(raw, full)


def test_a_png_loses_its_text_and_whatever_follows_it():
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", SECRET.decode())
    info.add_itxt("XML:com.adobe.xmp", SECRET.decode())
    raw = saved(pixels((1290, 2796), "RGBA"), "PNG", pnginfo=info, exif=gps_exif(), icc_profile=ICC)
    raw = raw[:33] + png_chunk(b"prVt", SECRET) + raw[33:] + SECRET
    full = full_picture(raw)
    assert SECRET not in full and not dict(opened(full).getexif())
    assert opened(full).info["icc_profile"] == ICC
    assert (opened(full).format, opened(full).size) == ("PNG", (1290, 2796))
    assert same_pixels(raw, full)


@pytest.mark.parametrize("lossless", [False, True])
def test_a_webp_loses_its_metadata(lossless):
    raw = saved(pixels((301, 200), "RGBA"), "WEBP", lossless=lossless, exif=gps_exif(), xmp=SECRET, icc_profile=ICC)
    full = full_picture(raw)
    assert SECRET in raw and SECRET not in full
    assert "exif" not in opened(full).info and opened(full).info["icc_profile"] == ICC
    assert same_pixels(raw, full)


@pytest.mark.parametrize("fmt", ["GIF", "PNG", "WEBP"])
def test_an_animation_keeps_moving(fmt):
    frames = [Image.new("RGB", (50, 40), color) for color in ("red", "green", "blue")]
    options = {"comment": SECRET} if fmt == "GIF" else {"exif": gps_exif()}
    raw = saved(frames[0], fmt, save_all=True, append_images=frames[1:], duration=80, loop=0, **options)
    full = full_picture(raw)
    assert SECRET not in full
    before, after = Image.open(io.BytesIO(raw)), Image.open(io.BytesIO(full))
    assert after.n_frames == before.n_frames == 3 and after.info.get("loop") == 0
    for frame in range(3):
        before.seek(frame)
        after.seek(frame)
        assert before.convert("RGB").tobytes() == after.convert("RGB").tobytes()


def test_a_picture_that_cannot_be_rebuilt_becomes_a_png_without_loss():
    sideways = saved(pixels((400, 300)), "PNG", exif=gps_exif(6))
    full = full_picture(sideways)
    assert (opened(full).format, opened(full).size) == ("PNG", (300, 400))
    assert SECRET not in full and not dict(opened(full).getexif())
    assert opened(full).tobytes() == opened(sideways).transpose(Image.Transpose.ROTATE_270).tobytes()
    assert opened(full_picture(saved(pixels((90, 50)), "BMP"))).size == (90, 50)


# -- Storing and serving it -----------------------------------------------------


@pytest.fixture
def store(tmp_path):
    return MediaStore(root=tmp_path, db=LibraryFakeDB())


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setattr(uploads, "_store", lambda: store)
    app = FastAPI()
    app.include_router(uploads.router)
    return TestClient(app)


def send(client, raw, mime="image/png", name="shot.png", **params):
    reply = client.post("/v1/uploads", params=params, headers=OWNER, files={"file": (name, raw, mime)})
    assert reply.status_code == 200, reply.text
    return reply.json()


def blobs(store):
    return sorted(p.relative_to(store.root).parts[0] for p in store.root.rglob("*") if p.is_file())


def test_the_full_picture_comes_back_and_the_model_size_has_not_changed(client, store):
    raw = saved(pixels((1290, 2796)), "PNG", exif=gps_exif())
    asset = send(client, raw)
    # What models read is exactly what it was before full copies existed.
    small = IMAGE_KIND.prepare(raw, "image/png")
    assert (asset["width"], asset["height"], asset["sha256"]) == (small.width, small.height, small.sha256)
    for blob in small.blobs:
        assert store.read_variant(asset["asset_id"], blob.variant) == (blob.data, "image/webp")
    assert max(opened(client.get(asset["urls"]["original"]).content).size) == 1568

    full = client.get(asset["urls"]["full"])
    assert full.headers["content-type"] == "image/png" and "immutable" in full.headers["cache-control"]
    assert full.headers["content-disposition"] == 'inline; filename="shot.png"'
    assert opened(full.content).size == (1290, 2796) and same_pixels(full.content, raw)
    assert SECRET not in full.content
    download = client.get(asset["urls"]["full"] + "?download=1")
    assert download.headers["content-disposition"].startswith("attachment;")

    # The two sizes never answer for each other in a browser's cache.
    tag = full.headers["etag"]
    assert tag != client.get(asset["urls"]["original"]).headers["etag"]
    assert client.get(asset["urls"]["full"], headers={"If-None-Match": tag}).status_code == 304
    assert client.get(asset["urls"]["original"], headers={"If-None-Match": tag}).status_code == 200


def test_a_jpeg_is_named_after_what_it_is(client):
    asset = send(client, saved(pixels((90, 50)), "JPEG"), "image/jpeg", "Beach.JPEG")
    full = client.get(asset["urls"]["full"])
    assert full.headers["content-type"] == "image/jpeg"
    assert 'filename="Beach.jpg"' in full.headers["content-disposition"]


def test_a_picture_without_a_full_copy_answers_with_the_one_it_has(client, store):
    raw = saved(pixels((2000, 1000)), "PNG")
    asset = send(client, raw, source="agent_attachment")
    assert "full" not in blobs(store)
    reply = client.get(asset["urls"]["full"])
    assert reply.content == client.get(asset["urls"]["original"]).content
    assert reply.headers["cache-control"] == "no-store" and "etag" not in reply.headers
    assert reply.headers["content-type"] == "image/webp" and "shot.webp" in reply.headers["content-disposition"]
    # Sent again by a person, the same picture gains one, on the same row.
    assert send(client, raw)["asset_id"] == asset["asset_id"]
    assert opened(client.get(asset["urls"]["full"]).content).size == (2000, 1000)
    # A bot's own copy of it afterwards takes nothing away.
    assert send(client, raw, source="agent_attachment")["asset_id"] == asset["asset_id"]
    assert opened(client.get(asset["urls"]["full"]).content).size == (2000, 1000)


@pytest.mark.parametrize("library", [False, True])
def test_deleting_it_removes_every_copy(client, store, library):
    raw = saved(pixels((300, 400)), "PNG")
    asset = send(client, raw, **({"library": "true"} if library else {}))
    assert len(blobs(store)) == 4
    assert opened(client.get(asset["urls"]["full"]).content).size == (300, 400)
    assert client.delete(asset["urls"]["original"], headers=OWNER).status_code == 204
    assert blobs(store) == []


def test_a_private_bots_copy_has_its_own_key(store):
    raw = saved(pixels((300, 400)), "PNG")
    shared = store.upload(raw, "image/png", "chat_upload", "someone")
    own = store.upload(raw, "image/png", "chat_upload", "someone", private_bot_id="hidden")
    store.delete(own.id)
    assert store.read_full(shared.id)[2]
    assert hashlib.sha256(store.read_full(shared.id)[0]).digest() == hashlib.sha256(full_picture(raw)).digest()


def test_a_failure_to_keep_it_never_costs_the_upload(client, store, monkeypatch):
    monkeypatch.setattr("llm_bawt.media.asset_kinds.full_picture", lambda _raw: 1 / 0)
    asset = send(client, saved(pixels((300, 400)), "PNG"))
    assert client.get(asset["urls"]["full"]).status_code == 200
    assert "full" not in blobs(store)


def test_a_file_answers_with_itself(client):
    asset = send(client, b"a,b\n1,2\n", "text/csv", "table.csv")
    assert client.get(f"/v1/uploads/{asset['asset_id']}/full").content == b"a,b\n1,2\n"
