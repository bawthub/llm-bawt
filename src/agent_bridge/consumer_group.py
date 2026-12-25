"""Redis consumer-group reads that survive the group disappearing (TASK-684).

Listeners used to create their group once at startup and then loop on
XREADGROUP. If the group (or the whole stream) vanished, every read raised
NOGROUP, the loop logged and slept, and it never recovered: tens of
thousands of errors until someone restarted the bridge.

``GroupReader`` recreates the group when Redis says it is gone and resumes
from the last entry this reader saw, so it neither replays the stream's
history nor skips entries added after that point. Entries that were
delivered but unacked when the group vanished are lost with the group; that
is Redis' state, not something a reader can rebuild.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from redis.exceptions import ResponseError

logger = logging.getLogger(__name__)


def is_missing_group(exc: BaseException) -> bool:
    """Redis proved the stream (``no such key``) or group (``NOGROUP``) absent."""
    if not isinstance(exc, ResponseError):
        return False
    msg = str(exc)
    return "no such key" in msg.lower() or msg.startswith("NOGROUP")


# The per-window groups ui_stream's cursors replaced.
RETIRED_UI_GROUP_PREFIX = "ui:"


async def ensure_group(redis: Any, stream: str, group: str, *, start_id: str) -> bool:
    """Create ``group`` on ``stream`` (and the stream) unless it already exists.

    Returns whether it was created.

    Refuses ``ui:*`` names: the per-window groups are retired (TASK-1582), and a
    recreating reader must not bring them back.
    """
    if group.startswith(RETIRED_UI_GROUP_PREFIX):
        raise ValueError(f"refusing to create retired UI consumer group {group!r}")
    try:
        await redis.xgroup_create(stream, group, id=start_id, mkstream=True)
        return True
    except ResponseError as exc:
        if not str(exc).startswith("BUSYGROUP"):
            raise
        return False


ACK_ATTEMPTS = 3
ACK_TIMEOUT_S = 5.0


async def ack_command(redis: Any, stream: str, group: str, msg_id: str) -> None:
    """XACK a finished command, retrying a Redis blip; never raises for one.

    A lost ack only leaves a stale pending entry: bridges read new commands
    and never re-read pending ones, so the command can't run twice.
    """
    try:
        async with asyncio.timeout(ACK_TIMEOUT_S):
            for attempt in range(1, ACK_ATTEMPTS + 1):
                try:
                    await redis.xack(stream, group, msg_id)
                    return
                except Exception:
                    if attempt == ACK_ATTEMPTS:
                        raise
                await asyncio.sleep(0.2 * attempt)
    except Exception:
        logger.warning("Could not ack %s on %s for %s", msg_id, stream, group, exc_info=True)


class GroupReader:
    """XREADGROUP ``>`` on a set of streams, recreating a vanished group.

    ``initial_id`` applies only when the group is first created at startup
    (``"0"`` consumes existing entries, ``"$"`` only new ones). The reader keeps
    a concrete boundary per stream: the group's last-delivered id, read right
    after the group is ensured, then advanced by every delivered entry. A
    recreation resumes from that boundary, so it neither replays entries the
    group already delivered nor skips ones published while it was missing, even
    for an idle reader. Only if no boundary was ever readable (startup creation
    failed) does recreation fall back to ``"$"``.

    ``recreate_streams=False`` drops a stream that was deleted instead of
    bringing it back empty (a deleted bot's); ``follow`` picks it up again if
    something writes to it.
    """

    def __init__(
        self,
        redis: Any,
        group: str,
        consumer: str,
        streams: list[str],
        *,
        initial_id: str,
        recreate_streams: bool = True,
    ) -> None:
        self._redis = redis
        self._recreate_streams = recreate_streams
        self.group = group
        self.consumer = consumer
        self.streams = list(streams)
        self._initial_id = initial_id
        self._last_ids: dict[str, str] = {}
        self.recreations = 0

    async def follow(self, streams: list[str]) -> None:
        """Read exactly ``streams`` from now on; create the group on new ones.

        Raises, changing nothing, if a new stream's group can't be created, so
        the retry still starts it from ``initial_id``.
        """
        await self.ensure([s for s in streams if s not in self.streams], strict=True)
        self._last_ids = {s: i for s, i in self._last_ids.items() if s in streams}
        self.streams = list(streams)

    async def ensure(self, streams: list[str] | None = None, *, strict: bool = False) -> None:
        """Startup creation; an existing group keeps its own position.

        Best-effort by default. Startup retry owners use ``strict=True`` so
        failed creation retries with initial_id rather than skipping backlog
        via the steady-state missing-group fallback.
        """
        for stream in self.streams if streams is None else streams:
            try:
                await ensure_group(self._redis, stream, self.group, start_id=self._initial_id)
            except Exception:
                if strict:
                    raise
                logger.warning("Could not create consumer group %s on %s", self.group, stream,
                               exc_info=True)
                continue
            await self._record_boundary(stream)

    async def _record_boundary(self, stream: str) -> None:
        """Remember the group's last-delivered id unless a delivery already set it."""
        if stream in self._last_ids:
            return
        try:
            groups = await self._redis.xinfo_groups(stream)
        except Exception:
            logger.warning("Could not read consumer group %s position on %s", self.group, stream,
                           exc_info=True)
            return
        for info in groups:
            if info.get("name") == self.group and info.get("last-delivered-id"):
                self._last_ids[stream] = info["last-delivered-id"]
                return

    async def read(self, *, count: int, block: int) -> list:
        """One XREADGROUP; on a vanished group, recreate it and return ``[]``."""
        try:
            results = await self._redis.xreadgroup(
                self.group, self.consumer, {s: ">" for s in self.streams},
                count=count, block=block,
            )
        except ResponseError as exc:
            if not is_missing_group(exc):
                raise
            await self._recreate(exc)
            return []
        for stream, messages in results or []:
            if messages:
                self._last_ids[stream] = messages[-1][0]
        return results or []

    async def _recreate(self, exc: ResponseError) -> None:
        """Restore what is really gone; one missing stream fails the whole read."""
        self.recreations += 1
        if not self._recreate_streams:
            present = [s for s in self.streams if await self._redis.exists(s)]
            gone = [s for s in self.streams if s not in present]
            await self.follow(present)
            if gone:
                logger.info("Consumer group %s stopped reading deleted streams: %s",
                            self.group, ", ".join(gone))
        recreated = []
        for stream in self.streams:
            start_id = self._last_ids.get(stream, "$")
            if await ensure_group(self._redis, stream, self.group, start_id=start_id):
                recreated.append(f"{stream} from {start_id}")
            await self._record_boundary(stream)
        if recreated:
            logger.warning("Consumer group %s was missing (%s); recreated on %s",
                           self.group, exc, ", ".join(recreated))
