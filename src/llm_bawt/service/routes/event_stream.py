"""Unified agent event stream: Redis -> SSE for BawtHub windows (``/v1/ws``)."""

from __future__ import annotations

import asyncio
import json
import secrets
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from typing import List

from agent_bridge.publisher import UNIFIED_EVENTS_PREFIX
from agent_bridge.subscriber import RedisSubscriber
from agent_bridge.ui_stream import SINCE_REPLAY_TYPE

from ...campus_events import CAMPUS_FRAME_TYPES, redact_for_delivery
from ...campus_events import visibility as campus_visibility
from ...media.assets import LIBRARY_EVENT, shown_to
from ..dependencies import get_service
from ..http_errors import safe_error_text
from ..logging import get_service_logger
from ..viewer.projection import HIDDEN, for_viewer
from .bot_visibility import EVERY_BOT, BotView, SeenBots
from .service_auth import LimitedTo, media_admin
from ...media import get_media_store as media_store
from ...media.assets import bot_owner, is_listed
from fastapi import Depends
from typing import Annotated
from .task_events import health_for_viewer

router = APIRouter()
log = get_service_logger(__name__)


# Keep well under the bawthub client watchdog (useUnifiedEventStream.ts).
HEARTBEAT_INTERVAL_S = 15.0
# How long a non-admin's window reuses one read of which bots are private.
VIEW_MAX_AGE_S = 5.0


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


# TASK-3497 lite mode: per-turn transcript frames a window skips for bots it
# doesn't show. Everything else (lifecycle, approvals, relays, questions,
# deliveries) still passes, so badges, prompts and relays keep working.
LITE_DROPPED_TYPES = frozenset({
    "text_delta", "reasoning_delta", "tool_event", "file_changed",
    "subagent_started", "subagent_progress", "subagent_done", "subagent_model",
    "llm_response", "upstream_status", "steer_message", "response_audio", "turn_usage",
})
CURSOR_CHECKPOINT_TYPE = "cursor_checkpoint"


class LiteFilter:
    """Drops heavy frames of unfocused bots and owes the client a cursor checkpoint.

    The reader's cursor moves past a dropped frame, so the client is told the
    newest dropped id (``cursor_checkpoint``) before the next frame on that
    stream or at the next heartbeat. Its resume cursor then never lags what the
    server skipped, and a reconnect can't rewind into dropped frames.
    """

    def __init__(self, focus: list[str] | None) -> None:
        self.enabled = focus is not None
        self.focus = frozenset(focus or [])
        self._owed: dict[str, tuple[str, str]] = {}  # stream -> its bot, newest dropped id

    def drops(self, event: dict, cursor: list | None) -> bool:
        if not self.enabled or event.get("_type") not in LITE_DROPPED_TYPES:
            return False
        bot = event.get("bot_id")
        if not bot or bot in self.focus:
            return False
        if cursor and len(cursor) == 2:
            self._owed[str(cursor[0])] = (str(bot), str(cursor[1]))
        return True

    @staticmethod
    def _checkpoint(stream: str, bot: str, last: str) -> dict:
        # The stream is named after its bot, which ``bot_id`` tells the viewer's projection.
        return {"_type": CURSOR_CHECKPOINT_TYPE, "bot_id": bot, "cursor": [stream, last]}

    def checkpoint_before(self, cursor: list | None) -> dict | None:
        """A checkpoint owed on this frame's stream, to send just before it."""
        if not cursor or len(cursor) != 2:
            return None
        owed = self._owed.pop(str(cursor[0]), None)
        return self._checkpoint(str(cursor[0]), *owed) if owed else None

    def flush(self) -> list[dict]:
        """Every owed checkpoint, sent at an idle heartbeat."""
        out = [self._checkpoint(stream, *owed) for stream, owed in self._owed.items()]
        self._owed.clear()
        return out


def lite_watermarks(positions: dict[str, str], focus: list[str], user_id: str) -> dict[str, str]:
    """Effective read position of each focused bot's stream, for hello (TASK-3497)."""
    out = {}
    for bot in focus:
        key = f"{UNIFIED_EVENTS_PREFIX}{bot}:{user_id}"
        if key in positions:
            out[key] = positions[key]
    return out


# TASK-3691: fixed for this app process; hello reports it.
APP_BOOT_ID = secrets.token_hex(8)


@router.get("/v1/ws", tags=["Event Stream"])
async def event_stream(
    bot_id: List[str] = Query(None, description="Bot ID(s) to stream (repeatable)"),
    user_id: str = Query(None, description="User ID to stream"),
    consumer_id: str = Query(None, description="Consumer ID for the window's durable cursor"),
    config_only: bool = Query(False, description="Subscribe only to global configuration changes"),
    resume: str = Query(None, description="JSON {stream: last received id} from the client (TASK-2029)"),
    since: int = Query(None, description="Page load time (ms epoch) on a page's first connect (TASK-3181)"),
    rows: bool = Query(False, description="Also read user_id's row events; BawtHub sets this only for a bound user (TASK-3183)"),
    lite: bool = Query(False, description="Lite mode: drop transcript frames of bots not in lite_focus (TASK-3497)"),
    lite_focus: List[str] = Query(None, description="Bots this window shows in lite mode (repeatable)"),
    limited: LimitedTo = None,
    bots: SeenBots = EVERY_BOT,
    library_admin: Annotated[str | None, Depends(media_admin)] = None,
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

    redis_sub = service._redis_subscriber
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
    bot_id = await asyncio.to_thread(lambda: [bot for bot in bot_id or [] if bots.sees(bot)])

    return StreamingResponse(
        _unified_event_stream(
            redis_url, bot_id, user_id, consumer_id, _parse_resume(resume),
            _accept_since(since) if user_id else None,
            include_user_rows=rows and bool(user_id),
            lite_focus=[b for b in (lite_focus or []) if b in bot_id] if lite and user_id else None,
            # A window that named no user can't be told from a non-admin's.
            admin_health=limited is None and bool(user_id),
            person=limited,
            bot_media=bool(library_admin and library_admin == user_id),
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
    lite_focus: list[str] | None = None,
    admin_health: bool = False,
    bot_media: bool = False,
    person: str | None = None,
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
    bots, bots_read = BotView(person), asyncio.get_running_loop().time()

    async def as_seen(event: dict):
        """``event`` as this window may see it, or ``HIDDEN``: every frame about a bot goes through here."""
        nonlocal bots, bots_read
        if person is None:
            return event
        # A bot can become private while this window is open.
        if asyncio.get_running_loop().time() - bots_read >= VIEW_MAX_AGE_S:
            bots, bots_read = BotView(person), asyncio.get_running_loop().time()
        return await asyncio.to_thread(for_viewer, event, bots)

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
        # TASK-3691: every connection gets the verdict, so a covered reconnect
        # needs no client resync either.
        await reader.claim(resume, since_ms=since_ms, replay_verdict=bool(user_id))
        lite = LiteFilter(lite_focus)
        lite_hello = {}
        if lite.enabled:
            positions = reader.read_positions() if hasattr(reader, "read_positions") else {}
            lite_hello = {"lite_focus": sorted(lite.focus),
                          "watermarks": lite_watermarks(positions, sorted(lite.focus), user_id)}
        yield _sse(
            "hello",
            {
                **lite_hello,
                "bot_ids": bot_ids,
                "user_id": user_id,
                "consumer_id": consumer_id,
                "mode": "unified" if user_id else "config-only",
                "connected": True,
                "since_applied": bool(getattr(reader, "since_applied", False)),
                # TASK-3691: a ``since_replay`` verdict follows on this connection.
                "replay_verdict": bool(getattr(reader, "replay_verdict", False)),
                # TASK-3691: a changed boot id tells a reconnecting page the app
                # restarted, so it does its one authoritative read even when the
                # Redis replay is gapless. ``positions`` seeds the page's resume
                # cursor for every stream, including ones that never sent it an event.
                "boot_id": APP_BOOT_ID,
                "positions": reader.read_positions() if hasattr(reader, "read_positions") else {},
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
                if lite.drops(event_data, cursor):
                    event_data = None
                else:
                    owed = lite.checkpoint_before(cursor)
                    if owed and (owed := await as_seen(owed)) is not HIDDEN:
                        yield _sse("event", owed)
            if event_data is not None:
                if event_data.get("_type") == LIBRARY_EVENT:
                    item = event_data["item"]
                    if not is_listed(item):
                        continue
                    if not shown_to(item, user_id):
                        # Check at delivery: a replayed slug may now belong to a person.
                        if not bot_media or not await asyncio.to_thread(
                            lambda: bot_owner(media_store().db.engine, item.get("owner_user_id"))
                        ):
                            continue
                        event_data = {**event_data, "item": {**item, "can_delete": True}}
                if event_data.get("_type") == "health_changed":
                    event_data = health_for_viewer(event_data, admin=admin_health)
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
                event_data = await as_seen(event_data)
                if event_data is HIDDEN:
                    continue
                yield _sse("event", {**event_data, "replayed": replayed, **({"cursor": cursor} if cursor else {})})

            now = asyncio.get_running_loop().time()
            if now - last_ping >= HEARTBEAT_INTERVAL_S:
                for owed in lite.flush():
                    if (owed := await as_seen(owed)) is not HIDDEN:
                        yield _sse("event", owed)
                yield _sse("heartbeat", {"ts": datetime.now(timezone.utc).isoformat()})
                last_ping = now
    except asyncio.CancelledError:
        raise
    except Exception as e:
        log.exception("/v1/ws unified stream error")
        yield _sse("error", {"error": safe_error_text(e, "Event stream failed")})
    finally:
        await sub.close()
