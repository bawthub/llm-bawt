"""One-line captions for uploaded images (TASK-3611).

Uploads never wait on this. ``MediaAssetStore.insert`` marks every new image
``caption_status='pending'`` and the upload route calls :func:`wake`. This
loop, started in the app lifespan, claims one image at a time with
``FOR UPDATE SKIP LOCKED`` (newest first, so a fresh upload jumps a backlog),
asks the ``captioner`` service (llama.cpp server running a small vision model
on CPU, ``LLM_BAWT_CAPTIONER_URL``, default ``http://captioner:8080``) for one
sentence, stores it in ``media_assets.caption`` and tells the uploader's open
windows with a ``media_caption_changed`` user event.

A burst just queues: each image is one row, the worker drains them in order
and the CPU it uses is bounded by the captioner container's ``cpus`` cap.
Before each image it checks host pressure (``/proc/pressure``) and backs off
while CPU or memory is contended, so voice and the app keep priority.
Identical bytes reuse an existing caption. A failed image retries up to
``MAX_ATTEMPTS`` times, then stays ``failed``.

Where the service does not answer (public installs have none) the background
job model captions instead, when it can read images (``model_captioner``,
TASK-3815). With neither, images stay ``pending`` until one appears.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from sqlalchemy import text

log = logging.getLogger(__name__)

DEFAULT_URL = "http://captioner:8080"
#: "without guessing which app" stops small models calling every chat UI Discord.
PROMPT = (
    "Describe this image in one short sentence (max 20 words). If it is a screenshot, say what the "
    "screen is for and its main visible text, without guessing which app it is. No preamble."
)
MAX_ATTEMPTS = 3
STALE_CLAIM_MINUTES = 10
#: Re-check for missed work (retries, stale claims, service coming up).
SWEEP_SECONDS = 300
#: Host pressure ceilings (avg10, percent) above which the worker waits.
CPU_SOME_MAX = float(os.environ.get("LLM_BAWT_CAPTIONER_CPU_PSI_MAX", "50"))
MEM_FULL_MAX = float(os.environ.get("LLM_BAWT_CAPTIONER_MEM_PSI_MAX", "2"))
BACKOFF_SECONDS = 15
MAX_SIDE = 768
MAX_CAPTION_CHARS = 200

#: Image data URL in, caption out.
Describe = Callable[[str], Awaitable[str]]

_wake_event: asyncio.Event | None = None
_loop: asyncio.AbstractEventLoop | None = None


def wake() -> None:
    """Tell the worker a new image is queued. Safe from any thread; no-op if not running."""
    if _wake_event is None or _loop is None:
        return
    try:
        _loop.call_soon_threadsafe(_wake_event.set)
    except RuntimeError:
        pass


def captioner_url() -> str:
    return os.environ.get("LLM_BAWT_CAPTIONER_URL", DEFAULT_URL).rstrip("/")


def read_pressure(path: str = "/proc/pressure") -> tuple[float, float]:
    """``(cpu some avg10, memory full avg10)``; zeros when PSI is unavailable."""
    def avg10(name: str, kind: str) -> float:
        try:
            with open(f"{path}/{name}") as f:
                for line in f:
                    if line.startswith(kind):
                        return float(line.split()[1].split("=")[1])
        except (OSError, ValueError, IndexError):
            pass
        return 0.0
    return avg10("cpu", "some"), avg10("memory", "full")


def under_pressure(path: str = "/proc/pressure") -> bool:
    cpu, mem = read_pressure(path)
    return cpu > CPU_SOME_MAX or mem > MEM_FULL_MAX


def clean_caption(raw: str) -> str:
    """One plain line: no quotes, prefixes or line breaks, bounded length."""
    s = re.sub(r"\s+", " ", raw or "").strip().strip('"\'“”').strip()
    s = re.sub(r"^(caption|description)\s*:\s*", "", s, flags=re.I)
    if len(s) > MAX_CAPTION_CHARS:
        s = s[: MAX_CAPTION_CHARS - 1].rstrip() + "…"
    return s


def to_jpeg_data_url(data: bytes) -> str:
    """llama.cpp's image loader has no WebP; send a bounded JPEG."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
# Queue (media_assets rows)
# ---------------------------------------------------------------------------

_CLAIMABLE = f"""(caption_status = 'pending'
               OR (caption_status = 'running'
                   AND caption_claimed_at < NOW() - INTERVAL '{STALE_CLAIM_MINUTES} minutes'))
          AND caption_attempts < {MAX_ATTEMPTS}"""

CLAIM_SQL = text(f"""
    UPDATE media_assets SET caption_status = 'running', caption_claimed_at = NOW(),
                            caption_attempts = caption_attempts + 1
    WHERE id = (
        SELECT id FROM media_assets
        WHERE {_CLAIMABLE}
        ORDER BY created_at DESC
        LIMIT 1
        FOR UPDATE SKIP LOCKED
    )
    RETURNING id, sha256, owner_user_id
""")

GIVE_UP_SQL = text(f"""
    UPDATE media_assets SET caption_status = 'failed'
    WHERE caption_status IN ('pending', 'running') AND caption_attempts >= {MAX_ATTEMPTS}
      AND (caption_status = 'pending'
           OR caption_claimed_at < NOW() - INTERVAL '{STALE_CLAIM_MINUTES} minutes')
""")


def claim(engine: Any) -> dict | None:
    with engine.begin() as conn:
        conn.execute(GIVE_UP_SQL)
        row = conn.execute(CLAIM_SQL).mappings().first()
    return dict(row) if row else None


def has_work(engine: Any) -> bool:
    with engine.connect() as conn:
        return conn.execute(text(f"SELECT 1 FROM media_assets WHERE {_CLAIMABLE} LIMIT 1")).first() is not None


def existing_caption(engine: Any, sha256: str, asset_id: str) -> str | None:
    """A finished caption for the same bytes. Only ``done`` rows count: a requeued
    row keeps its old caption on show until the new one replaces it."""
    with engine.connect() as conn:
        return conn.execute(text("""
            SELECT caption FROM media_assets
            WHERE sha256 = :sha AND id <> :id AND caption_status = 'done' AND caption <> ''
            LIMIT 1
        """), {"sha": sha256, "id": asset_id}).scalar()


def finish(engine: Any, asset_id: str, caption: str | None) -> None:
    with engine.begin() as conn:
        if caption:
            conn.execute(text("""
                UPDATE media_assets SET caption = :c, caption_status = 'done', caption_claimed_at = NULL
                WHERE id = :id
            """), {"c": caption, "id": asset_id})
        else:
            # Back to the queue unless attempts are used up (GIVE_UP_SQL).
            conn.execute(text(f"""
                UPDATE media_assets
                SET caption_status = CASE WHEN caption_attempts >= {MAX_ATTEMPTS}
                                          THEN 'failed' ELSE 'pending' END,
                    caption_claimed_at = NULL
                WHERE id = :id
            """), {"id": asset_id})


# ---------------------------------------------------------------------------
# Model call
# ---------------------------------------------------------------------------

async def healthy(client: Any, url: str) -> bool:
    try:
        r = await client.get(f"{url}/health", timeout=3.0)
        return r.status_code == 200
    except Exception:
        return False


async def caption_image(client: Any, url: str, data_url: str) -> str:
    body = {
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": PROMPT},
        ]}],
        "max_tokens": 48,
        "temperature": 0,
    }
    r = await client.post(f"{url}/v1/chat/completions", json=body, timeout=300.0)
    r.raise_for_status()
    return clean_caption(r.json()["choices"][0]["message"]["content"])


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

async def _wait(seconds: float) -> None:
    assert _wake_event is not None
    try:
        await asyncio.wait_for(_wake_event.wait(), timeout=seconds)
    except asyncio.TimeoutError:
        pass
    _wake_event.clear()


async def _publish(service: Any, owner: str | None, asset_id: str, caption: str) -> None:
    subscriber = getattr(service, "_redis_subscriber", None)
    if subscriber is None or not owner:
        return
    try:
        await subscriber.publish_user_rows_event(owner, {
            "_type": "media_caption_changed",
            "user_id": owner,
            "asset_id": asset_id,
            "caption": caption,
            "at": int(time.time() * 1000),
        })
    except Exception:
        log.debug("captioner: caption event publish failed", exc_info=True)


async def process_one(service: Any, engine: Any, store: Any, describe: Describe) -> bool | None:
    """Caption the next queued image: True when captioned, False when it failed, None when the queue is empty."""
    job = await asyncio.to_thread(claim, engine)
    if job is None:
        return None
    aid = job["id"]
    caption: str | None = None
    started = time.monotonic()
    try:
        caption = await asyncio.to_thread(existing_caption, engine, job["sha256"], aid)
        if not caption:
            data, _mime = await asyncio.to_thread(store.read_variant, aid, "preview")
            data_url = await asyncio.to_thread(to_jpeg_data_url, data)
            caption = await describe(data_url)
    except Exception as e:
        log.warning("captioner: %s failed (%s)", aid, type(e).__name__)
        caption = None
    await asyncio.to_thread(finish, engine, aid, caption or None)
    if caption:
        log.info("captioner: %s captioned in %.1fs", aid, time.monotonic() - started)
        await _publish(service, job.get("owner_user_id"), aid, caption)
    return bool(caption)


async def step(service: Any, engine: Any, store: Any, client: Any, url: str) -> float | None:
    """One pass. Returns how long to wait for new work, or None to go straight on."""
    from ..service.maintenance_health import maintenance_health
    from .model_captioner import JOB, model_describer

    local = await healthy(client, url)
    if local:
        maintenance_health().clear(JOB)  # a stand-in's trouble is over

        async def describe(data_url: str) -> str:
            return await caption_image(client, url, data_url)
    else:
        # Asked only with an image waiting, so an install without images never
        # sends a check call or reports a missing captioner.
        if not await asyncio.to_thread(has_work, engine):
            return SWEEP_SECONDS
        describe = await asyncio.to_thread(model_describer, service)
        if describe is None:
            return SWEEP_SECONDS
    if await asyncio.to_thread(under_pressure):
        await asyncio.sleep(BACKOFF_SECONDS)
        return None
    captioned = await process_one(service, engine, store, describe)
    if captioned is None:
        return SWEEP_SECONDS
    # A provider outage or limit must not burn every image's attempts at once.
    return None if captioned or local else SWEEP_SECONDS


async def run_captioner(service: Any) -> None:
    """App-lifespan loop. Cancelled on shutdown."""
    global _wake_event, _loop
    url = captioner_url()
    if not url or os.environ.get("LLM_BAWT_CAPTIONER_DISABLED") == "1":
        log.info("captioner: disabled")
        return
    import httpx

    from .store import get_media_store

    _loop = asyncio.get_running_loop()
    _wake_event = asyncio.Event()
    store = get_media_store()
    async with httpx.AsyncClient() as client:
        while True:
            try:
                db = store.db
                wait = SWEEP_SECONDS if db is None else await step(service, db.engine, store, client, url)
                if wait is not None:
                    await _wait(wait)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("captioner: loop error")
                await asyncio.sleep(BACKOFF_SECONDS)
