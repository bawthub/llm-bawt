"""Unified agent event stream: Redis -> SSE for BawtHub windows (``/v1/ws``)."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from typing import List

from agent_bridge.subscriber import RedisSubscriber
from agent_bridge.ui_stream import SINCE_REPLAY_TYPE

from ...campus_events import CAMPUS_FRAME_TYPES, redact_for_delivery
from ...campus_events import visibility as campus_visibility
from ..dependencies import get_service
from ..http_errors import safe_error_text
from ..logging import get_service_logger

router = APIRouter()
log = get_service_logger(__name__)


# Keep well under the bawthub client watchdog (useUnifiedEventStream.ts).
HEARTBEAT_INTERVAL_S = 15.0


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


@router.get("/v1/ws", tags=["Event Stream"])
async def event_stream(
    bot_id: List[str] = Query(None, description="Bot ID(s) to stream (repeatable)"),
    user_id: str = Query(None, description="User ID to stream"),
    consumer_id: str = Query(None, description="Consumer ID for the window's durable cursor"),
    config_only: bool = Query(False, description="Subscribe only to global configuration changes"),
    resume: str = Query(None, description="JSON {stream: last received id} from the client (TASK-2029)"),
    since: int = Query(None, description="Page load time (ms epoch) on a page's first connect (TASK-3181)"),
    rows: bool = Query(False, description="Also read user_id's row events; BawtHub sets this only for a bound user (TASK-3183)"),
):
    """Expose agent events as SSE via the Redis subscriber.

    Modes:
    - Unified: ``?bot_id=X&bot_id=Y&user_id=Z&consumer_id=UUID`` — resumable stream
      for one UI window over one or more bots. ``bot_id`` may be omitted: a
      user with no bots yet (a fresh install) still gets their system events,
      such as ops job completions.
    - Configuration only: ``?config_only=true&consumer_id=UUID`` — global profile
      updates without claiming a user identity or subscribing to any turns.
    """
    service = get_service()

    redis_sub = getattr(service, "_redis_subscriber", None)
    if redis_sub is None:
        raise HTTPException(status_code=503, detail="Agent event stream not enabled (no Redis subscriber)")

    # Each SSE connection gets its OWN dedicated Redis client (see
    # _unified_event_stream). Hand the stream the URL, not the shared
    # singleton — the singleton's pool must not absorb stranded connections
    # from every mobile reconnect.
    redis_url = redis_sub._redis_url

    if config_only:
        if not consumer_id or bot_id or user_id:
            raise HTTPException(status_code=400, detail="config_only requires consumer_id and no user or bot scope")
        bot_id, user_id = [], ""
    elif not (user_id and consumer_id):
        raise HTTPException(
            status_code=400,
            detail="Provide user_id+consumer_id (plus any bot_id), or config_only+consumer_id",
        )
    bot_id = list(bot_id or [])

    return StreamingResponse(
        _unified_event_stream(
            redis_url, bot_id, user_id, consumer_id, _parse_resume(resume),
            _accept_since(since) if user_id else None,
            include_user_rows=rows and bool(user_id),
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _parse_resume(raw: str | None) -> dict[str, str]:
    """The client's last received id per stream; malformed input is ignored."""
    if not raw or len(raw) > 16384:
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if isinstance(k, str) and isinstance(v, str)}


# How far back a page's ``since`` may reach. A page connects within a second or
# two of loading; anything older is a stale or bogus value, and the client
# falls back to a full resync when ``since_applied`` is false.
SINCE_MAX_AGE_MS = 120_000
SINCE_MAX_FUTURE_MS = 5_000


def _accept_since(since: int | None, now_ms: int | None = None) -> int | None:
    """The page load time to replay from, or ``None`` when out of range."""
    if since is None:
        return None
    if now_ms is None:
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    if now_ms - SINCE_MAX_AGE_MS <= since <= now_ms + SINCE_MAX_FUTURE_MS:
        return min(since, now_ms)
    return None


async def _unified_event_stream(
    redis_url: str, bot_ids: list[str], user_id: str, consumer_id: str,
    resume: dict[str, str] | None = None,
    since_ms: int | None = None,
    *,
    include_user_rows: bool = False,
):
    """Resumable event stream for one UI window, over one or more bots.

    Reads by the window's server-held cursor (``agent_bridge.ui_stream``): the
    newest connection for a consumer_id owns it, and an older connection that
    is still open upstream stops at its next read instead of competing for
    events (TASK-1582).

    Uses a DEDICATED RedisSubscriber per SSE connection, closed in finally.

    Why per-connection: the reader issues a blocking XREAD that
    holds a pool connection. When the client disconnects (mobile lock screen,
    tab close, network drop), Starlette cancels this task mid-read and redis-py
    strands that connection in whatever pool it was using. If that were the
    shared app singleton's pool, every reconnect would leak one connection until
    the pool exhausted (MaxConnectionsError) — hanging the app and dropping
    turn_complete events so the UI stays "in turn". A private client per
    connection confines the strand to this stream, and the finally close()
    reclaims it. Reconnects clean up instead of building up.
    """
    sub = RedisSubscriber(redis_url)
    try:
        await sub.connect()
        # Claim the cursor BEFORE announcing "hello". A stream without a stored
        # cursor resumes from its legacy group or is pinned to its current tail,
        # so every event published from this point on is delivered. A
        # downstream consumer (e.g. the bawthub chat TTS driver) can therefore
        # treat "hello" as a real "you are subscribed, safe to fire a turn"
        # signal — closing the race where a turn published between connect and
        # subscribe produced no audio. A failed claim fails closed: no hello,
        # an error frame and the subscriber closed; the client reconnects and
        # the next claim retries the migration.
        reader = sub.ui_stream(bot_ids, user_id, consumer_id, include_global=True,
                               include_system=bool(user_id), include_user_rows=include_user_rows)
        # ``since_ms`` replays everything published after the page loaded, so
        # the page's first fetches plus this stream miss nothing (TASK-3181).
        # Hello's ``since_applied`` only says the replay was set up; a later
        # ``since_replay`` frame says whether it was gapless, and only then may
        # the client skip its first-connect resync.
        await reader.claim(resume, since_ms=since_ms)
        yield _sse(
            "hello",
            {
                "bot_ids": bot_ids,
                "user_id": user_id,
                "consumer_id": consumer_id,
                "mode": "unified" if user_id else "config-only",
                "connected": True,
                "since_applied": bool(getattr(reader, "since_applied", False)),
                "ts": datetime.now(timezone.utc).isoformat(),
            },
        )

        # Named heartbeat event (not an SSE ``: comment``): EventSource never
        # surfaces comments, so only a named event lets the browser's watchdog
        # tell a live-but-quiet stream from a silently dead one (a proxy hop
        # that keeps the client socket open after the upstream died).
        last_ping = asyncio.get_running_loop().time()
        async for event_data in reader.events(timeout_s=86400):
            if event_data is not None and event_data.get("_type") == SINCE_REPLAY_TYPE:
                yield _sse("since_replay", {"covered": bool(event_data.get("covered"))})
                continue
            if event_data is not None:
                replayed = event_data.pop("_replayed", False)
                cursor = event_data.pop("_cursor", None)
                if event_data.get("_type") == "system_event":
                    # Redis can replay an event after its bot became private.
                    # Re-read the committed projection off-loop and fail closed.
                    emitter = getattr(get_service(), "_system_events", None)
                    try:
                        receipt = (await asyncio.to_thread(
                            emitter.get_user_event, user_id, int(event_data["id"])
                        ) if emitter is not None else None)
                    except Exception:
                        log.exception("System event visibility check failed")
                        receipt = None
                    if receipt is None:
                        continue
                    event_data = receipt
                elif event_data.get("_type") in CAMPUS_FRAME_TYPES:
                    # TASK-2120: same rule for Campus frames, re-read at delivery.
                    try:
                        shown = await asyncio.to_thread(campus_visibility, get_service().config)
                    except Exception:
                        log.exception("Campus visibility check failed")
                        shown = None
                    event_data = redact_for_delivery(event_data, shown)
                    if event_data is None:
                        continue
                yield _sse("event", {**event_data, "replayed": replayed, **({"cursor": cursor} if cursor else {})})

            now = asyncio.get_running_loop().time()
            if now - last_ping >= HEARTBEAT_INTERVAL_S:
                yield _sse("heartbeat", {"ts": datetime.now(timezone.utc).isoformat()})
                last_ping = now
    except asyncio.CancelledError:
        raise
    except Exception as e:
        log.exception("/v1/ws unified stream error")
        yield _sse("error", {"error": safe_error_text(e, "Event stream failed")})
    finally:
        await sub.close()
