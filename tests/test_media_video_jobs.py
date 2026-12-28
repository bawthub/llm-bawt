"""TASK-3997 (F053): a paid video survives an app restart and a flaky provider."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.media.clients.base import GenerationResult
from llm_bawt.media.clients.local_video import LocalVideoClient
from llm_bawt.service.routes import media


class Store:
    def __init__(self, *rows):
        self.rows = {row["id"]: row for row in rows}

    def get_by_id(self, gen_id):
        return self.rows.get(gen_id)

    def update(self, gen_id, updates):
        self.rows[gen_id].update(updates)

    def unfinished(self):
        return list(self.rows.values())


class Storage:
    async def write_async(self, _data, subdir, ext):
        return f"{subdir}/clip{ext}", "sha"

    async def extract_poster_frame(self, _path):
        return None


class Client:
    """Answers each check from ``script``: a status, or an exception to raise."""

    def __init__(self, *script):
        self.script = list(script)

    async def poll_status(self, job_id):
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        return GenerationResult(provider_job_id=job_id, status=step, progress=50,
                                media_url="https://example.com/clip" if step == "completed" else None,
                                error="refused" if step == "failed" else None)

    async def download(self, _url):
        return b"clip"


def _row(gen_id="g1", **over):
    return {"id": gen_id, "status": "processing", "media_type": "video", "provider": "grok",
            "provider_job_id": "job", "file_path": None, **over}


@pytest.fixture
def follow(monkeypatch):
    def start(store, client):
        pauses = []
        clock = {"now": 0.0}

        async def sleep(seconds):
            pauses.append(seconds)
            clock["now"] += seconds

        monkeypatch.setattr(media, "_get_store", lambda: store)
        monkeypatch.setattr(media, "_get_storage", Storage)
        monkeypatch.setattr(media, "_get_video_client", lambda _p: client)
        # Only this module's clock: the event loop keeps the real one.
        monkeypatch.setattr(media, "time", SimpleNamespace(monotonic=lambda: clock["now"]))
        monkeypatch.setattr(media.asyncio, "sleep", sleep)

        async def scenario():
            await media.resume_generations()
            await asyncio.gather(*media._poll_tasks.values())

        asyncio.run(scenario())
        return pauses
    return start


def test_restart_finishes_open_and_undownloaded_videos_and_closes_the_rest(follow):
    store = Store(_row("open"), _row("no-file", status="completed"),
                  _row("unsent", status="pending", provider_job_id=None),
                  _row("image", media_type="image"))
    follow(store, Client("completed"))
    assert {k: r["status"] for k, r in store.rows.items()} == {
        "open": "completed", "no-file": "completed", "unsent": "failed", "image": "failed"}
    assert store.rows["no-file"]["file_path"] == "videos/clip.mp4"
    assert media._poll_tasks == {}


def test_a_finished_clip_is_charged_to_the_private_bot_it_was_made_for(follow):
    from llm_bawt.service.usage import utility_usage

    charged = []

    class Billed(Client):
        async def poll_status(self, job_id):
            charged.append(utility_usage.calling_bot())
            return await super().poll_status(job_id)

    follow(Store(_row(private_bot_id="robin")), Billed("completed"))
    assert charged == ["robin"]


def test_a_long_provider_blip_backs_off_and_recovers(follow):
    store = Store(_row())
    pauses = follow(store, Client(*[RuntimeError("down")] * 6, "processing", "completed"))
    assert pauses == [5, 10, 20, 40, 60, 60, 60, 5]
    assert store.rows["g1"]["status"] == "completed"


def test_an_outage_past_the_deadline_fails_with_its_reason(follow):
    store = Store(_row())
    follow(store, Client(RuntimeError("provider down")))
    assert store.rows["g1"]["status"] == "failed"
    assert store.rows["g1"]["error"].startswith("Generation timed out after 10 minutes: ")


def test_a_provider_refusal_fails_at_once(follow):
    store = Store(_row())
    assert follow(store, Client("failed")) == [5]
    assert store.rows["g1"]["error"] == "refused"


def test_local_job_lost_with_its_service_is_not_retried():
    async def scenario():
        client = LocalVideoClient("http://bridge.test")
        client._client = httpx.AsyncClient(
            base_url="http://bridge.test", transport=httpx.MockTransport(lambda _r: httpx.Response(404)))
        return await client.poll_status("gone")

    assert asyncio.run(scenario()).status == "failed"
