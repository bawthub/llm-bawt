"""Per-window UI fan-out of the unified event streams (TASK-1582).

Each browser window holds one SSE connection identified by its ``consumer_id``.
A window reads its streams with plain ``XREAD`` from a cursor the server keeps
in the Redis hash ``ui:cursor:{consumer_id}`` (one field per stream key, the
last id delivered), so a reconnect resumes where the previous connection left
off, including events published while no connection was open.

The hash's ``owner`` field fences the cursor. Each connection claims it with a
fresh random token at connect; the newest connection always wins. Every cursor
write is a compare-and-set on that token, so an older connection that is still
alive upstream (a frozen mobile socket, a proxy hop that never closed) cannot
move the cursor. It sees the refusal, stops yielding and exits. ``XREAD`` is
non-destructive, so a lingering connection takes nothing from the live one.

This replaced per-window consumer groups (``ui:{consumer_id}`` with one fixed
consumer name). With groups, a lingering connection kept competing for the
group's messages, and the live connection received about half of them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from typing import Any, AsyncIterator, Iterable

from redis.exceptions import ResponseError

from .consumer_group import is_missing_group
from .publisher import GLOBAL_CONFIG_STREAM, SYSTEM_EVENTS_PREFIX, UNIFIED_EVENTS_PREFIX, USER_ROWS_PREFIX

logger = logging.getLogger(__name__)

UI_CURSOR_PREFIX = "ui:cursor:"
# Resume window. A window away longer than this reconnects at the stream tail;
# the client's long-gap history reconcile covers what it missed. Matches the
# idle limit the retired consumer groups were swept at.
UI_CURSOR_TTL_S = 1800
# How often an idle connection confirms it still owns the cursor (and refreshes
# the TTL). A superseded idle connection exits within this interval.
OWNER_CHECK_INTERVAL_S = 5.0
# Consumer-group prefix of the retired per-window groups. Each is destroyed by
# its own window once migrated into the cursor; nothing sweeps them.
LEGACY_UI_GROUP_PREFIX = "ui:"

READ_COUNT = 100
READ_BLOCK_MS = 2000
_EMPTY_STREAM_ID = "0-0"

# KEYS[1] = cursor hash; ARGV[1] = token; ARGV[2] = ttl seconds.
# Takes ownership and returns the stored fields (including the new owner).
CLAIM_SCRIPT = """
redis.call('HSET', KEYS[1], 'owner', ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[2])
return redis.call('HGETALL', KEYS[1])
"""

# KEYS[1] = cursor hash; ARGV[1] = token; ARGV[2] = ttl seconds;
# ARGV[3..] = stream_key, id pairs. Writes only while the token owns the hash.
# With no pairs it is the owner check / TTL refresh. Returns 1 or 0 (superseded).
ADVANCE_SCRIPT = """
if redis.call('HGET', KEYS[1], 'owner') ~= ARGV[1] then return 0 end
for i = 3, #ARGV, 2 do redis.call('HSET', KEYS[1], ARGV[i], ARGV[i + 1]) end
redis.call('EXPIRE', KEYS[1], ARGV[2])
return 1
"""

# Same arguments as ADVANCE_SCRIPT, but only sets fields that are absent, so
# seeding a start point never moves a cursor that is already set. Returns the
# resulting fields, or 0 when superseded.
SEED_SCRIPT = """
if redis.call('HGET', KEYS[1], 'owner') ~= ARGV[1] then return 0 end
for i = 3, #ARGV, 2 do redis.call('HSETNX', KEYS[1], ARGV[i], ARGV[i + 1]) end
redis.call('EXPIRE', KEYS[1], ARGV[2])
return redis.call('HGETALL', KEYS[1])
"""

_OWNER_FIELD = "owner"
_MAX_SEQ = 18446744073709551615


def unified_stream_keys(
    bot_ids: Iterable[str],
    user_id: str,
    *,
    include_global: bool = False,
    include_system: bool = False,
    include_user_rows: bool = False,
) -> dict[str, str]:
    """Map window streams; durable system events use a separate namespace."""
    keys = {f"{UNIFIED_EVENTS_PREFIX}{bid}:{user_id}": bid for bid in bot_ids}
    if include_global:
        keys[GLOBAL_CONFIG_STREAM] = "system"
    if include_system and user_id:
        keys[f"{SYSTEM_EVENTS_PREFIX}{user_id}"] = "system_event"
    # TASK-3183: row events carry entry text, so only a window whose user the
    # caller proved (BawtHub's proxy sets ``rows`` only for a bound user) reads them.
    if include_user_rows and user_id:
        keys[f"{USER_ROWS_PREFIX}{user_id}"] = "user_rows"
    return keys


def stream_id_key(stream_id: str) -> tuple[int, int]:
    """Order Redis stream ids numerically (``ms-seq``), not as strings."""
    ms, _, seq = stream_id.partition("-")
    return int(ms), int(seq or 0)


def stream_id_before(stream_id: str) -> str:
    """The largest stream id strictly below ``stream_id`` (an XREAD start point)."""
    ms, seq = stream_id_key(stream_id)
    if seq:
        return f"{ms}-{seq - 1}"
    if ms:
        return f"{ms - 1}-{_MAX_SEQ}"
    return _EMPTY_STREAM_ID


# Reader item (TASK-3181) reporting whether a ``since`` replay was gapless.
SINCE_REPLAY_TYPE = "_since_replay"


class UiStreamReader:
    """One SSE connection's read of its window's unified streams."""

    def __init__(
        self,
        redis: Any,
        consumer_id: str,
        stream_keys: Iterable[str],
        *,
        cursor_ttl_s: int = UI_CURSOR_TTL_S,
        owner_check_s: float = OWNER_CHECK_INTERVAL_S,
        token: str | None = None,
    ) -> None:
        self._redis = redis
        self.cursor_key = f"{UI_CURSOR_PREFIX}{consumer_id}"
        self._legacy_group = f"{LEGACY_UI_GROUP_PREFIX}{consumer_id}"
        self._streams = list(dict.fromkeys(stream_keys))
        self._ttl_s = int(cursor_ttl_s)
        self._owner_check_s = owner_check_s
        self.token = token or secrets.token_hex(16)
        self._cursors: dict[str, str] = {}
        self._catchup_until: dict[str, tuple[int, int]] = {}
        self.superseded = False
        self.since_applied = False
        # TASK-3691: set by ``claim``; a ``_since_replay`` verdict follows on
        # every connection, not only a first connect with ``since``.
        self.replay_verdict = False
        # TASK-3181: streams still replaying the window after ``since``, the
        # floor itself, and whether every read so far was gapless.
        self._since_open: set[str] = set()
        self._since_floor: str | None = None
        self._since_covered = True

    def read_positions(self) -> dict[str, str]:
        """The effective read position per stream (after ``claim`` applied any client resume)."""
        return dict(self._cursors)

    async def claim(
        self, resume: dict[str, str] | None = None, *, since_ms: int | None = None,
        replay_verdict: bool = False,
    ) -> None:
        """Take the cursor from any older connection and load the resume point.

        A stream with no stored cursor resumes from the window's retired
        consumer group when one exists (its oldest unacked entry, else its
        last-delivered id), and otherwise starts at the current tail. The start
        point is persisted at once, so every event published after ``claim``
        returns is delivered, even across a reconnect before the first event.

        ``resume`` is the client's own last *received* id per stream (TASK-2029).
        The stored cursor advances when an event is handed to the socket, so a
        frozen mobile page whose old connection stayed open loses everything the
        server wrote into buffers it never read. A client resume id earlier than
        the stored cursor rewinds this connection to it; it never moves forward.

        ``replay_verdict`` (TASK-3691) asks for the same gapless verdict on a
        reconnect without ``since``: ``events()`` then yields one
        ``_since_replay`` item once every stream has replayed from its cursor.

        ``since_ms`` (TASK-3181) is a page's load time on its first connect. Every
        stream is also read from just before it, so events published between
        the page's initial fetches and this subscription are replayed instead of
        needing a second round of fetches. Like ``resume`` it only rewinds this
        connection; the persisted start point stays as above.
        """
        floor = stream_id_before(f"{since_ms}-0") if since_ms is not None and since_ms > 0 else None
        resume = {sk: v for sk, v in (resume or {}).items() if _valid_stream_id(v)}
        raw = await self._redis.eval(CLAIM_SCRIPT, 1, self.cursor_key, self.token, self._ttl_s)
        stored = dict(zip(raw[::2], raw[1::2])) if raw else {}
        stored.pop(_OWNER_FIELD, None)
        seeds: dict[str, str] = {}
        migrated: list[str] = []
        for sk in self._streams:
            tail = await self._tail(sk)
            self._catchup_until[sk] = stream_id_key(tail)
            if sk in stored:
                cursor = stored[sk]
                client = resume.get(sk)
                if client is not None and stream_id_key(client) < stream_id_key(cursor):
                    cursor = client
                self._cursors[sk] = cursor
                continue
            legacy = await self._legacy_resume_point(sk)
            if legacy is not None:
                migrated.append(sk)
            seeds[sk] = legacy if legacy is not None else tail
        if seeds:
            raw = await self._redis.eval(
                SEED_SCRIPT, 1, self.cursor_key, self.token, self._ttl_s, *_pairs(seeds),
            )
            if not isinstance(raw, list):
                self._mark_superseded()
                return
            current = dict(zip(raw[::2], raw[1::2]))
            for sk, seed in seeds.items():
                self._cursors[sk] = current.get(sk, seed)
        if floor is not None:
            for sk, cursor in self._cursors.items():
                if stream_id_key(floor) < stream_id_key(cursor):
                    self._cursors[sk] = floor
                if stream_id_key(self._cursors[sk]) < self._catchup_until[sk]:
                    self._since_open.add(sk)
            # Coverage is only proven while reading (events() reports it in a
            # ``_since_replay`` item): MAXLEN can trim at any moment until then.
            self._since_floor = floor
            self.since_applied = True
        elif replay_verdict:
            # TASK-3691: a reconnect gets the same gapless proof. Each stream
            # replays from its cursor; the verdict says whether MAXLEN trimmed
            # anything after it. A stream with no stored cursor (expired, or
            # new to this window) started at its tail, so what it missed before
            # this connect is unknown: not covered. So is a stream the client
            # sent no position for: the stored cursor advances on socket write,
            # so it can sit past an event a frozen page never processed (the
            # client seeds every stream's position from hello's ``positions``).
            for sk, cursor in self._cursors.items():
                if sk in seeds or sk not in resume:
                    self._since_covered = False
                elif stream_id_key(cursor) < self._catchup_until[sk]:
                    self._since_open.add(sk)
        self.replay_verdict = replay_verdict
        for sk in migrated:
            try:
                await self._redis.xgroup_destroy(sk, self._legacy_group)
            except Exception:
                logger.debug("Failed to retire group %s on %s", self._legacy_group, sk)

    async def _legacy_resume_point(self, stream_key: str) -> str | None:
        """Where the retired ``ui:{consumer_id}`` group would have resumed.

        ``None`` only when the stream or the group is proven absent. Any other
        failure raises, so ``claim`` fails closed: nothing is seeded and the
        group is kept, and the next connect retries the migration.
        """
        try:
            groups = await self._redis.xinfo_groups(stream_key)
        except ResponseError as exc:
            if is_missing_group(exc):
                return None
            raise
        for group in groups:
            if group.get("name") != self._legacy_group:
                continue
            if int(group.get("pending") or 0):
                try:
                    summary = await self._redis.xpending(stream_key, self._legacy_group)
                except ResponseError as exc:
                    if is_missing_group(exc):
                        return None
                    raise
                oldest = (summary or {}).get("min")
                if not oldest:
                    raise RuntimeError(
                        f"legacy group {self._legacy_group} on {stream_key} reports pending "
                        "entries without an oldest id"
                    )
                return stream_id_before(oldest)
            return group.get("last-delivered-id") or _EMPTY_STREAM_ID
        return None

    async def events(self, *, timeout_s: float = 86400) -> AsyncIterator[dict | None]:
        """Yield events in id order; ``None`` on an idle read (heartbeat tick).

        Ends when superseded by a newer connection for the same consumer_id,
        or after ``timeout_s`` without an event.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        next_owner_check = loop.time() + self._owner_check_s
        since_pending = self.since_applied or self.replay_verdict
        if since_pending and not self._since_open:
            since_pending = False
            yield {"_type": SINCE_REPLAY_TYPE, "covered": self._since_covered}
        while not self.superseded:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return
            read_from = dict(self._cursors)
            try:
                results = await self._redis.xread(
                    dict(self._cursors),
                    count=READ_COUNT,
                    block=max(1, min(int(remaining * 1000), READ_BLOCK_MS)),
                )
            except Exception:
                logger.exception("Redis XREAD error on %s", self._streams)
                await asyncio.sleep(1)
                continue

            if since_pending:
                returned = {stream_name for stream_name, messages in results or [] if messages}
                await self._check_since_read(read_from, returned)

            if not results:
                if since_pending and not self._since_open:
                    since_pending = False
                    yield {"_type": SINCE_REPLAY_TYPE, "covered": self._since_covered}
                if loop.time() >= next_owner_check:
                    next_owner_check = loop.time() + self._owner_check_s
                    if not await self._advance({}):
                        return
                yield None
                continue

            # Confirm ownership before handing a batch downstream, so a
            # superseded connection never emits another event.
            if not await self._advance({}):
                return
            next_owner_check = loop.time() + self._owner_check_s

            batch = [
                (msg_id, stream_name, fields)
                for stream_name, messages in results
                for msg_id, fields in messages
            ]
            batch.sort(key=lambda m: stream_id_key(m[0]))
            for msg_id, stream_name, fields in batch:
                deadline = loop.time() + timeout_s
                payload_str = fields.get("payload", "{}")
                try:
                    data = json.loads(payload_str)
                except Exception:
                    data = {"raw": payload_str}
                catchup = self._catchup_until.get(stream_name)
                data["_replayed"] = catchup is not None and stream_id_key(msg_id) <= catchup
                data["_cursor"] = [stream_name, msg_id]
                yield data
                # Persist only after the event was handed off, like the old XACK.
                self._cursors[stream_name] = msg_id
                if not await self._advance({stream_name: msg_id}):
                    return
            if since_pending:
                for sk in list(self._since_open):
                    if stream_id_key(self._cursors[sk]) >= self._catchup_until[sk]:
                        self._since_open.discard(sk)
                if not self._since_open:
                    since_pending = False
                    yield {"_type": SINCE_REPLAY_TYPE, "covered": self._since_covered}

    async def _check_since_read(self, read_from: dict[str, str], returned: set[str]) -> None:
        """Prove the XREAD just done saw every entry after its start point.

        MAXLEN trims only the oldest end, so the oldest entry still at or
        before the read's start point *after* the read proves nothing after it
        was trimmed before the read. Entries before the page-load floor don't
        count. A stream that returned nothing has been read to its end.
        """
        floor = self._since_floor or _EMPTY_STREAM_ID
        for sk in list(self._since_open):
            start = max(read_from[sk], floor, key=stream_id_key)
            first = await self._redis.xrange(sk, count=1)
            if first and stream_id_key(first[0][0]) > stream_id_key(start):
                self._since_covered = False
            if sk not in returned:
                self._since_open.discard(sk)

    async def _tail(self, stream_key: str) -> str:
        last = await self._redis.xrevrange(stream_key, count=1)
        return last[0][0] if last else _EMPTY_STREAM_ID

    async def _advance(self, cursors: dict[str, str]) -> bool:
        ok = await self._redis.eval(
            ADVANCE_SCRIPT, 1, self.cursor_key, self.token, self._ttl_s, *_pairs(cursors),
        )
        if not int(ok or 0):
            self._mark_superseded()
            return False
        return True

    def _mark_superseded(self) -> None:
        if not self.superseded:
            logger.info("UI stream %s superseded by a newer connection", self.cursor_key)
        self.superseded = True


def _valid_stream_id(value: object) -> bool:
    """A Redis stream id ``<ms>-<seq>`` (client input; anything else is ignored)."""
    if not isinstance(value, str) or len(value) > 48:
        return False
    ms, sep, seq = value.partition("-")
    return bool(sep) and ms.isdigit() and seq.isdigit()


def _pairs(cursors: dict[str, str]) -> list[str]:
    return [x for sk, msg_id in cursors.items() for x in (sk, msg_id)]
