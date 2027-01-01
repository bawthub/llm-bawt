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
from llm_bawt.media.color_profile import plain_profile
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


def icc_with(profile, extra):
    """``profile`` with more tags: {name: data}."""
    count = struct.unpack_from(">I", profile, 128)[0]
    added = 12 * len(extra)
    entries = [struct.unpack_from(">4sII", profile, 132 + 12 * i) for i in range(count)]
    table = b"".join(struct.pack(">4sII", name, at + added, size) for name, at, size in entries)
    body = profile[132 + 12 * count:]
    for name, data in extra.items():
        table += struct.pack(">4sII", name, 132 + 12 * count + added + len(body), len(data))
        body += data + b"\x00" * (-len(data) % 4)
    head = profile[:48] + b"MINE" + profile[52:84] + SECRET[:16] + profile[100:128]
    whole = head + struct.pack(">I", count + len(extra)) + table + body
    return struct.pack(">I", len(whole)) + whole[4:]


SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
#: As a calibrated screen writes it: its owner in the description, its serial number in a private tag.
ICC = icc_with(SRGB, {b"dmdd": b"desc\x00\x00\x00\x00" + SECRET, b"mmod": b"mmod\x00\x00\x00\x00" + SECRET})
PLAIN_ICC = plain_profile(ICC)


def through(profile, image):
    """What the picture looks like on an sRGB screen that honours ``profile``."""
    source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
    return ImageCms.profileToProfile(image, source, ImageCms.createProfile("sRGB")).tobytes()


def test_a_colour_profile_keeps_its_colours_and_loses_its_text():
    assert SECRET in ICC and SECRET not in PLAIN_ICC and SECRET[:16] not in PLAIN_ICC and b"MINE" not in PLAIN_ICC
    image = pixels((60, 60))
    assert through(PLAIN_ICC, image) == through(ICC, image)
    assert plain_profile(PLAIN_ICC) == PLAIN_ICC
    # A description may not hide in a tag that should hold numbers, nor numbers carry a tail.
    where = ICC.index(b"rXYZ", 132)
    at, size = struct.unpack_from(">II", ICC, where + 4)
    text = ICC[:at] + b"text\x00\x00\x00\x00" + SECRET[:12] + ICC[at + size:]
    assert SECRET[:12] not in plain_profile(text)
    assert plain_profile(b"") == plain_profile(SECRET * 20) == b""


IDENTITY = struct.pack(">9i", *(65536 if i % 4 == 0 else 0 for i in range(9)))


def table_16(grid):
    """An ``mft2`` lookup table with ``grid`` points a side."""
    ramp = struct.pack(">HH", 0, 65535) * 3
    points = random.Random(3).randbytes(2 * 3 * grid ** 3)
    return b"mft2" + bytes(4) + bytes([3, 3, grid, 0]) + IDENTITY + struct.pack(">HH", 2, 2) + ramp + points + ramp


def table_8():
    ramp = bytes(range(256)) * 3
    return b"mft1" + bytes(4) + bytes([3, 3, 5, 0]) + IDENTITY + ramp + random.Random(4).randbytes(3 * 5 ** 3) + ramp


def staged_table(kind=b"mAB ", gap=b""):
    """A table in stages, with ``gap`` hidden between them."""
    curve = b"para" + bytes(4) + struct.pack(">HHi", 0, 0, 90_000)
    parts = [curve * 3 + gap, IDENTITY + bytes(12) + gap, curve * 3 + gap,
             bytes([5, 5, 5]) + gap[:13].ljust(13, b"\x00") + bytes([2, 0, 0, 0]) + random.Random(5).randbytes(2 * 3 * 5 ** 3)
             + b"\x00\x00" + gap, curve * 3]
    offsets = [32 + sum(map(len, parts[:i])) for i in range(5)]
    return kind + bytes(4) + bytes([3, 3, 0, 0]) + struct.pack(">5I", *offsets) + b"".join(parts)


HIDDEN = SECRET + b"\x00" * (-len(SECRET) % 4)


@pytest.mark.parametrize("clean, stuffed", [
    (table_16(5), table_16(5) + HIDDEN),
    (table_8(), table_8() + HIDDEN),
    (staged_table(), staged_table(gap=HIDDEN) + HIDDEN),
], ids=["16-bit", "8-bit", "staged"])
def test_a_lookup_table_keeps_its_colours_and_nothing_beside_them(clean, stuffed):
    base = icc_with(SRGB, {b"A2B0": stuffed})
    # A table is only read when the profile connects through Lab, as printers' do.
    profile = base[:20] + b"Lab " + base[24:]
    plain = plain_profile(profile)
    assert HIDDEN[:12] in profile and HIDDEN[:12] not in plain and SECRET[:12] not in plain
    image = pixels((60, 60))
    without_table = plain.replace(b"A2B0", b"A2B9")
    assert through(plain, image) == through(profile, image) != through(without_table, image)
    assert plain_profile(plain) == plain
    assert clean[32:80] in plain


@pytest.mark.parametrize("kind", [b"mft1", b"mft2", b"mAB ", b"mBA "])
def test_a_lookup_table_that_is_not_one_is_left_out(kind):
    for body in (SECRET * 20, b"\x03\x03\xff\x00" + SECRET * 20):
        plain = plain_profile(icc_with(SRGB, {b"A2B0": kind + bytes(4) + body}))
        assert plain and b"A2B0" not in plain and SECRET[:12] not in plain


def test_a_profile_too_big_for_one_jpeg_segment_survives():
    lut = table_16(29)
    raw = saved(pixels((60, 60)), "JPEG", icc_profile=icc_with(SRGB, {b"A2B0": lut}))
    assert lut in opened(full_picture(raw)).info["icc_profile"]


def test_a_picture_with_an_unreadable_profile_is_kept_without_it():
    for fmt in ("JPEG", "PNG", "WEBP"):
        raw = saved(pixels((60, 60)), fmt, icc_profile=SECRET * 20)
        full = full_picture(raw)
        assert opened(full).format == fmt and "icc_profile" not in opened(full).info
        assert SECRET not in full and same_pixels(raw, full)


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
    assert not dict(image.getexif()) and image.info["icc_profile"] == PLAIN_ICC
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
    assert opened(full).info["icc_profile"] == PLAIN_ICC
    assert (opened(full).format, opened(full).size) == ("PNG", (1290, 2796))
    assert same_pixels(raw, full)


@pytest.mark.parametrize("lossless", [False, True])
def test_a_webp_loses_its_metadata(lossless):
    raw = saved(pixels((301, 200), "RGBA"), "WEBP", lossless=lossless, exif=gps_exif(), xmp=SECRET, icc_profile=ICC)
    full = full_picture(raw)
    assert SECRET in raw and SECRET not in full
    assert "exif" not in opened(full).info and opened(full).info["icc_profile"] == PLAIN_ICC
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


def test_a_gif_keeps_no_text_beside_its_loop_count():
    frames = [Image.new("RGB", (50, 40), color) for color in ("red", "green")]
    raw = saved(frames[0], "GIF", save_all=True, append_images=frames[1:], duration=80, loop=5)
    block = bytes([len(SECRET)]) + SECRET
    loop = raw.index(b"NETSCAPE2.0") + 11 + 4
    text = b"\x21\x01" + block + b"\x00"
    crafted = raw[:loop] + block + raw[loop:loop + 1] + text + raw[loop + 1:]
    full = full_picture(crafted)
    assert SECRET in crafted and full == full_picture(raw)
    assert Image.open(io.BytesIO(full)).info["loop"] == 5


def test_a_webp_frame_keeps_no_unknown_parts():
    frames = [pixels((50, 40)), pixels((50, 40)).rotate(180)]
    raw = saved(frames[0], "WEBP", save_all=True, append_images=frames[1:], duration=80)
    at = raw.index(b"ANMF")
    size = struct.unpack_from("<I", raw, at + 4)[0]
    end = at + 8 + size + size % 2
    hidden = b"note" + struct.pack("<I", len(SECRET)) + SECRET + b"\x00" * (len(SECRET) % 2)
    frame = raw[at + 8:end] + hidden
    crafted = raw[:at + 4] + struct.pack("<I", len(frame)) + frame + raw[end:]
    crafted = crafted[:4] + struct.pack("<I", len(crafted) - 8) + crafted[8:]
    full = full_picture(crafted)
    assert SECRET in crafted and SECRET not in full and Image.open(io.BytesIO(full)).n_frames == 2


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
    assert (asset["width"], asset["height"], asset["size_bytes"]) == (small.width, small.height, small.size_bytes)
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
    # Sent by a person, the same picture is its own asset, with one.
    sent = send(client, raw)
    assert sent["asset_id"] != asset["asset_id"]
    assert opened(client.get(sent["urls"]["full"]).content).size == (2000, 1000)
    assert send(client, raw)["asset_id"] == sent["asset_id"]
    assert send(client, raw, source="agent_attachment")["asset_id"] == asset["asset_id"]
    store.delete(asset["asset_id"])
    assert opened(client.get(sent["urls"]["full"]).content).size == (2000, 1000)


def test_pictures_that_only_look_alike_when_small_stay_apart(client):
    def animation(last):
        frames = [Image.new("RGB", (50, 40), color) for color in ("red", last)]
        return saved(frames[0], "GIF", save_all=True, append_images=frames[1:], duration=80, loop=0)

    first, second = (send(client, animation(last), "image/gif", "a.gif") for last in ("green", "blue"))
    assert first["asset_id"] != second["asset_id"]
    for asset, last in ((first, "green"), (second, "blue")):
        assert client.get(asset["urls"]["full"]).content == full_picture(animation(last))
    assert send(client, animation("green"), "image/gif", "b.gif")["asset_id"] == first["asset_id"]


@pytest.mark.parametrize("fmt", ["WEBP", "JPEG"])
@pytest.mark.parametrize("size", [(600, 3000), (450, 2250)], ids=["re-encoded", "shrunk"])
def test_models_get_the_copy_the_browser_made_and_the_picture_is_kept_whole(client, store, size, fmt):
    raw = saved(pixels((600, 3000)), "PNG", exif=gps_exif())
    small = saved(pixels((600, 3000)).resize(size), fmt, quality=85)
    reply = client.post("/v1/uploads", headers=OWNER, files={
        "file": ("page.png", raw, "image/png"), "model_copy": ("page.webp", small, f"image/{fmt.lower()}")})
    asset = reply.json()
    # Exactly what sending only the small copy stored before full copies existed.
    before = IMAGE_KIND.prepare(small, f"image/{fmt.lower()}")
    assert (asset["width"], asset["height"]) == (before.width, before.height) == size
    for blob in before.blobs:
        assert store.read_variant(asset["asset_id"], blob.variant) == (blob.data, "image/webp")
    full = client.get(asset["urls"]["full"])
    assert full.headers["content-type"] == "image/png" and 'filename="page.png"' in full.headers["content-disposition"]
    assert same_pixels(full.content, raw) and SECRET not in full.content


def test_a_copy_for_models_that_is_too_big_or_unreadable_is_refused(client, monkeypatch):
    def status(small):
        return client.post("/v1/uploads", headers=OWNER, files={
            "file": ("a.png", raw, "image/png"), "model_copy": ("a.webp", small, "image/webp")}).status_code

    raw = saved(Image.new("RGB", (30, 20)), "PNG")
    assert status(b"not a picture") == 400
    monkeypatch.setattr(uploads, "MAX_RAW_UPLOAD_BYTES", len(raw))
    assert status(b"x" * (len(raw) + 1)) == 413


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
