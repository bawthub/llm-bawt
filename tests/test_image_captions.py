"""TASK-3611: image caption worker helpers and history caption lines."""

from __future__ import annotations

import base64
import io

from PIL import Image

from llm_bawt.media import captioner
from llm_bawt.media.serializers import asset_row_to_attachment_dict, build_agent_image_manifest
from llm_bawt.memory import image_captions
from llm_bawt.models.message import Message


def test_clean_caption_one_plain_line():
    assert captioner.clean_caption('  "Caption: A cat\n on a  sofa."  ') == "A cat on a sofa."
    long = captioner.clean_caption("word " * 100)
    assert len(long) <= captioner.MAX_CAPTION_CHARS and long.endswith("…")


def test_pressure_reads_avg10(tmp_path):
    (tmp_path / "cpu").write_text("some avg10=72.50 avg60=1 avg300=1 total=1\n")
    (tmp_path / "memory").write_text(
        "some avg10=0.00 avg60=0 avg300=0 total=0\nfull avg10=0.40 avg60=0 avg300=0 total=0\n")
    assert captioner.read_pressure(str(tmp_path)) == (72.5, 0.4)
    assert captioner.under_pressure(str(tmp_path)) is True
    (tmp_path / "cpu").write_text("some avg10=3.00 avg60=1 avg300=1 total=1\n")
    assert captioner.under_pressure(str(tmp_path)) is False


def test_missing_psi_is_no_pressure(tmp_path):
    assert captioner.read_pressure(str(tmp_path / "nope")) == (0.0, 0.0)


def test_webp_becomes_bounded_jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (2000, 1000), "red").save(buf, "WEBP")
    url = captioner.to_jpeg_data_url(buf.getvalue())
    assert url.startswith("data:image/jpeg;base64,")
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as im:
        assert max(im.size) == captioner.MAX_SIDE


def test_attachment_dict_carries_caption_only_when_set():
    row = {"id": "ma_1", "kind": "image", "mime_type": "image/webp", "size_bytes": 10}
    assert "caption" not in asset_row_to_attachment_dict(row)
    assert asset_row_to_attachment_dict({**row, "caption": "A red square."})["caption"] == "A red square."


def test_agent_manifest_lists_caption():
    class Store:
        def get_many(self, ids):
            return [{"id": "ma_1", "kind": "image", "mime_type": "image/webp",
                     "size_bytes": 10, "caption": "A red square."}]

    text = build_agent_image_manifest([{"asset_id": "ma_1"}], Store(), public_origin_override="")
    assert "caption:  A red square." in text


def test_append_captions_adds_lines_once(monkeypatch):
    msgs = [Message(role="user", content="look", db_id="m1"),
            Message(role="assistant", content="ok", db_id="m2"),
            Message(role="summary", content="s", db_id="m3")]
    monkeypatch.setattr(image_captions, "captions_for_rows",
                        lambda engine, table, ids: {"m1": ["A cat.", "A dog."], "m3": ["x"]})
    image_captions.append_captions(msgs, None, "t")
    assert msgs[0].content == "look\n[image: A cat.]\n[image: A dog.]"
    assert msgs[1].content == "ok"
    assert msgs[2].content == "s"
    image_captions.append_captions(msgs, None, "t")
    assert msgs[0].content.count("[image: A cat.]") == 1


def test_append_captions_survives_lookup_failure(monkeypatch):
    def boom(*a):
        raise RuntimeError("db down")

    monkeypatch.setattr(image_captions, "captions_for_rows", boom)
    msgs = [Message(role="user", content="look", db_id="m1")]
    image_captions.append_captions(msgs, None, "t")
    assert msgs[0].content == "look"
