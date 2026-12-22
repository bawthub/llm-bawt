"""One-line captions for uploaded images (TASK-3611).

Uploads never wait on this. ``MediaAssetStore.insert`` marks every new image
``caption_status='pending'`` and the upload route calls :func:`wake`. This
loop, started in the app lifespan, claims one image at a time with
``FOR UPDATE SKIP LOCKED`` (newest first, so a fresh upload jumps a backlog),
asks the background job model for one sentence (``model_captioner``), stores it
in ``media_assets.caption`` and tells the uploader's open windows with a
``media_caption_changed`` user event.

A burst just queues: each image is one row and the worker drains them in order.
The job model may run on this host, so before each image it checks host pressure
(``/proc/pressure``) and backs off while CPU or memory is contended.
Identical bytes reuse an existing caption. A failed image retries up to
``MAX_ATTEMPTS`` times, then stays ``failed``; a failure while the model is
unreachable or over its limit is not the image's and costs no attempt. Without a
job model that reads images, they stay ``pending`` until one appears.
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

#: "without guessing which app" stops small models calling every chat UI Discord.
PROMPT = (
    "Describe this image in one short sentence (max 20 words). If it is a screenshot, say what the "
    "screen is for and its main visible text, without guessing which app it is. No preamble."
)
MAX_ATTEMPTS = 3
STALE_CLAIM_MINUTES = 10
#: Re-check for missed work (retries, stale claims, a model coming up).
SWEEP_SECONDS = 300
#: Host pressure ceilings (avg10, percent) above which the worker waits.
CPU_SOME_MAX = float(os.environ.get("LLM_BAWT_CAPTIONER_CPU_PSI_MAX", "50"))
MEM_FULL_MAX = float(os.environ.get("LLM_BAWT_CAPTIONER_MEM_PSI_MAX", "2"))
BACKOFF_SECONDS = 15
MAX_SIDE = 768
MAX_CAPTION_CHARS = 200

#: Image data URL in, caption out.
Describe = Callable[[str], Awaitable[str]]
#: After a failure: whether the model still answers, so the image is at fault.
Answers = Callable[[], Awaitable[bool]]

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
    s = re.sub(r"\s+", " ", raw or "").strip()
    # Only quotes around the whole line: one that ends on quoted text keeps its closing quote.
    if len(s) > 1 and s[0] in "\"'“" and s[-1] in "\"'”" and not re.search(r"[\"“”]", s[1:-1]):
        s = s[1:-1].strip()
    s = re.sub(r"^(caption|description)\s*:\s*", "", s, flags=re.I)
    if len(s) > MAX_CAPTION_CHARS:
        s = s[: MAX_CAPTION_CHARS - 1].rstrip() + "…"
    return s


def to_jpeg_data_url(data: bytes) -> str:
    """Not every image model takes WebP; send a bounded JPEG."""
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


def finish(engine: Any, asset_id: str, caption: str | None, *, refund: bool = False) -> None:
    """``refund``: the failure wasn't the image's, so its attempt doesn't count."""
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
                SET caption_attempts = GREATEST(caption_attempts - :refund, 0),
                    caption_status = CASE WHEN caption_attempts - :refund >= {MAX_ATTEMPTS}
                                          THEN 'failed' ELSE 'pending' END,
                    caption_claimed_at = NULL
                WHERE id = :id
            """), {"id": asset_id, "refund": int(refund)})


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


async def process_one(service: Any, engine: Any, store: Any, describe: Describe, answers: Answers) -> float | None:
    """Caption the next queued image. Returns how long to wait, or None to go straight on."""
    job = await asyncio.to_thread(claim, engine)
    if job is None:
        return SWEEP_SECONDS
    aid = job["id"]
    caption: str | None = None
    asked = False
    started = time.monotonic()
    try:
        caption = await asyncio.to_thread(existing_caption, engine, job["sha256"], aid)
        if not caption:
            data, _mime = await asyncio.to_thread(store.read_variant, aid, "preview")
            data_url = await asyncio.to_thread(to_jpeg_data_url, data)
            asked = True
            caption = await describe(data_url)
    except Exception as e:
        log.warning("captioner: %s failed (%s)", aid, type(e).__name__)
        caption = None
    # A provider outage or limit must not use up an image's attempts.
    down = not caption and asked and not await answers()
    await asyncio.to_thread(lambda: finish(engine, aid, caption or None, refund=down))
    if caption:
        log.info("captioner: %s captioned in %.1fs", aid, time.monotonic() - started)
        await _publish(service, job.get("owner_user_id"), aid, caption)
    return SWEEP_SECONDS if down else None


async def step(service: Any, engine: Any, store: Any) -> float | None:
    """One pass. Returns how long to wait for new work, or None to go straight on."""
    from .model_captioner import model_describer

    # Asked only with an image waiting, so an install without images never
    # sends a check call or reports a model that can't read them.
    if not await asyncio.to_thread(has_work, engine):
        return SWEEP_SECONDS
    model = await asyncio.to_thread(model_describer, service)
    if model is None:
        return SWEEP_SECONDS
    if await asyncio.to_thread(under_pressure):
        await asyncio.sleep(BACKOFF_SECONDS)
        return None
    return await process_one(service, engine, store, *model)


async def run_captioner(service: Any) -> None:
    """App-lifespan loop. Cancelled on shutdown."""
    global _wake_event, _loop
    if os.environ.get("LLM_BAWT_CAPTIONER_DISABLED") == "1":
        log.info("captioner: disabled")
        return
    from .store import get_media_store

    _loop = asyncio.get_running_loop()
    _wake_event = asyncio.Event()
    store = get_media_store()
    while True:
        try:
            db = store.db
            wait = SWEEP_SECONDS if db is None else await step(service, db.engine, store)
            if wait is not None:
                await _wait(wait)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("captioner: loop error")
            await asyncio.sleep(BACKOFF_SECONDS)
