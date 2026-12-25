"""TASK-3611: image caption worker helpers and history caption lines."""

from __future__ import annotations

import asyncio
import base64
import io
import threading
from types import SimpleNamespace

import pytest
from PIL import Image

from llm_bawt.media import captioner, model_captioner
from llm_bawt.media.serializers import asset_row_to_attachment_dict, build_agent_image_manifest
from llm_bawt.memory import image_captions
from llm_bawt.prompts.synced_defaults import shipped_body
from llm_bawt.models.message import Message
from llm_bawt.service.maintenance_health import maintenance_health
from tests.service_stub import ServiceStub


def test_clean_caption_one_plain_line():
    assert captioner.clean_caption('  "Caption: A cat\n on a  sofa."  ') == "A cat on a sofa."
    assert captioner.clean_caption('Chat showing "Rebuild prod" and "Approved"') == 'Chat showing "Rebuild prod" and "Approved"'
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


# TASK-3815: the background job model captions.

@pytest.fixture
def job_model(monkeypatch):
    """A service whose job client answers through ``state.answer(prompt)``."""
    state = SimpleNamespace(asked=[], known=None, client=True, answer=lambda prompt: "7294")

    class Client:
        def query_bounded(self, messages, **_kw):
            (message,) = messages
            assert message.content_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
            state.asked.append(message.content)
            return state.answer(message.content)

    monkeypatch.setattr(model_captioner, "_reads_images", {})
    monkeypatch.setattr(model_captioner, "_known", lambda _c, _r: state.known)
    maintenance_health().clear(model_captioner.JOB)
    state.service = SimpleNamespace(config=None, _get_background_client=lambda job: (
        (Client(), "m@key") if state.client else (None, None)))
    yield state
    maintenance_health().clear(model_captioner.JOB)


def _row():
    return next((s for s in maintenance_health().snapshot() if s.job == model_captioner.JOB), None)


def test_job_model_captions_and_is_checked_once(job_model):
    job_model.answer = lambda prompt: '"A cat."' if prompt == shipped_body("media.caption") else "It says 7294."
    for _ in range(2):
        describe, _answers = model_captioner.model_describer(job_model.service)
        assert asyncio.run(describe("data:image/jpeg;base64,xx")) == "A cat."
    assert len(job_model.asked) == 3  # one check, two captions


def test_prompts_are_read_off_the_event_loop(job_model, monkeypatch):
    job_model.known = True
    read_on = []
    monkeypatch.setattr(model_captioner, "prompt_text",
                        lambda key: read_on.append(threading.current_thread()) or key)
    describe, answers = model_captioner.model_describer(job_model.service)

    async def both():
        await describe("data:image/jpeg;base64,xx")
        await answers()

    asyncio.run(both())
    assert len(read_on) == 2 and threading.main_thread() not in read_on


def test_known_image_model_needs_no_check(job_model):
    job_model.known = True
    assert model_captioner.model_describer(job_model.service) is not None
    assert job_model.asked == []


def _raise(status):
    def answer(_prompt):
        error = RuntimeError("no")
        error.status_code = status
        raise error
    return answer


@pytest.mark.parametrize("answer", [lambda _p: "I see a red car.", _raise(400), _raise(404)])
def test_model_that_cannot_read_images_is_not_used_and_says_so(job_model, answer):
    job_model.answer = answer
    assert model_captioner.model_describer(job_model.service) is None
    assert model_captioner.model_describer(job_model.service) is None
    assert len(job_model.asked) == 1
    assert _row().attention and "can't read images" in _row().note


@pytest.mark.parametrize("status", [401, 402, 429, 503, None])
def test_provider_trouble_during_the_check_is_asked_again(job_model, status):
    job_model.answer = _raise(status)
    assert model_captioner.model_describer(job_model.service) is None
    job_model.answer = lambda _p: "7294"
    assert model_captioner.model_describer(job_model.service) is not None


def test_no_job_model_leaves_images_waiting(job_model):
    job_model.client = False
    assert model_captioner.model_describer(job_model.service) is None


@pytest.mark.parametrize("answer,up", [(lambda _p: "7294", True), (lambda _p: "", False),
                                       (_raise(429), False), (_raise(503), False), (_raise(None), False)])
def test_answers_tells_a_bad_image_from_a_provider_that_is_down(job_model, answer, up):
    job_model.known = True
    _describe, answers = model_captioner.model_describer(job_model.service)
    job_model.answer = answer
    assert asyncio.run(answers()) is up


def _step(monkeypatch, *, work=True, describer=True):
    calls = []

    async def process_one(*_a):
        calls.append("caption")

    def model_describer(_service):
        calls.append("model")
        return (object(), object()) if describer else None

    monkeypatch.setattr(captioner, "has_work", lambda _e: work)
    monkeypatch.setattr(captioner, "under_pressure", lambda: False)
    monkeypatch.setattr(captioner, "process_one", process_one)
    monkeypatch.setattr(model_captioner, "model_describer", model_describer)
    return asyncio.run(captioner.step(None, None, None)), calls


def test_step_asks_the_job_model_only_with_work_waiting(monkeypatch):
    sweep = captioner.SWEEP_SECONDS
    assert _step(monkeypatch) == (None, ["model", "caption"])
    assert _step(monkeypatch, work=False) == (sweep, [])
    assert _step(monkeypatch, describer=False) == (sweep, ["model"])


@pytest.mark.parametrize("reply,up,readable,wait,finished", [
    ("A cat.", True, True, None, ("A cat.", False)),
    (None, True, True, None, (None, False)),                        # the image's fault: attempt counts
    (None, False, True, captioner.SWEEP_SECONDS, (None, True)),     # provider down: refunded, and wait
    (None, False, False, None, (None, False)),                      # unreadable file: never asked
])
def test_only_the_images_own_failure_uses_an_attempt(monkeypatch, reply, up, readable, wait, finished):
    done = []
    monkeypatch.setattr(captioner, "claim", lambda _e: {"id": "a", "sha256": "s", "owner_user_id": None})
    monkeypatch.setattr(captioner, "existing_caption", lambda *_a: None)
    monkeypatch.setattr(captioner, "to_jpeg_data_url", lambda _d: "data:")
    monkeypatch.setattr(captioner, "finish", lambda _e, _id, caption, refund: done.append((caption, refund)))

    def read_variant(*_a):
        if not readable:
            raise OSError("gone")
        return b"", "image/png"

    async def describe(_url):
        if reply is None:
            raise RuntimeError("no")
        return reply

    async def answers():
        return up

    store = SimpleNamespace(read_variant=read_variant)
    assert asyncio.run(captioner.process_one(ServiceStub(), None, store, describe, answers)) == wait
    assert done == [finished]


def test_an_empty_queue_waits(monkeypatch):
    monkeypatch.setattr(captioner, "claim", lambda _e: None)
    assert asyncio.run(captioner.process_one(None, None, None, None, None)) == captioner.SWEEP_SECONDS
