"""Tell open UIs when shared state changed, instead of having them poll (TASK-2109).

One closed browser event, ``{"_type": "state_changed", "topics": [...]}``, goes
out on the global config stream (the one ``task_changed`` uses). It carries
topic names only, never content: the UI refetches what it shows.

Most of this state is written outside the app process (the ops-reconciler
container, the MCP subprocess, the local video server), so the app cannot
publish at each write. Instead those writers queue a commit notify on the
commit-wake channel (:mod:`.commit_wake`), and one app loop, the
:class:`StateWatcher`, re-reads a small fingerprint per topic on each wake and
publishes only the topics whose fingerprint moved. Writers the watcher cannot
fingerprint cheaply (maintenance job runs, 200k+ rows) ``mark`` their topic
directly. The watcher's backstop timer only repairs a missed notification.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Any, Callable, Iterable

from sqlalchemy import text as sa_text

from ..utils import commit_wake
from ..utils.background_loops import LoopHealth, this_loop
from . import coming_up

log = logging.getLogger(__name__)

EVENT_TYPE = "state_changed"

OPS_JOBS = "ops_jobs"
GPU = "gpu"
QUEUE_HOLD = "queue_hold"
APPROVAL_POLICIES = "approval_policies"
MEDIA = "media"
SCHEDULES = "schedules"
MAINTENANCE_JOBS = "maintenance_jobs"
#: A user-authored fan-out row moved. Its lifecycle frame goes to the sender
#: bot's stream (``unknown`` for the dashboard), which no browser reads.
DELIVERIES = "deliveries"
#: TASK-1183: an entry reached the BawtHub bell (marked by the ops bell pump
#: after BawtHub stored it).
NOTIFICATIONS = "notifications"
#: TASK-1184: an operator freeze was placed or thawed (marked by the admin
#: gates route, the only writer). Expiry is time-based; clients re-read then.
FREEZE = "freeze"
#: TASK-1184: an operation-catalog row was created, edited, disabled or deleted.
OPS_CATALOG = "ops_catalog"
#: TASK-3183: a bot proposed a catalog edit batch, or one was decided or went
#: stale. Topic only: the batches carry full diffs, an admin-only read.
OPS_CATALOG_PROPOSALS = "ops_catalog_proposals"
#: TASK-1184: a Playground artifact arrived or its mailbox state moved (any
#: client, bot send or purge).
PLAYGROUND = "playground"
#: TASK-1184: a utility-model call recorded a usage row (inside or outside a turn).
UTILITY_USAGE = "utility_usage"
#: TASK-1085: a Nextcloud Talk binding or its delivery health moved
#: (reconnect, disconnect, webhook/outbox health notes).
NEXTCLOUD_TALK = "nextcloud_talk"
#: TASK-893: a user guidance proposal was decided.
GUIDANCE = "guidance"
#: A profile summary was saved. The event carries no profile identity or content.
PROFILE_SUMMARY = "profile_summary"
#: TASK-2664: BawtHub's voice service changed its cloning setup (token saved or
#: removed, model download progress, ready or failed). Marked over HTTP by that
#: service, the only writer; the UI refetches its cloning status.
VOICE_CLONING = "voice_cloning"
#: TASK-2532: BawtHub's release check found a new result (and possibly stored
#: a bell entry). Marked over HTTP by the BawtHub server, the only writer.
RELEASE_UPDATES = "release_updates"
#: TASK-4948: a helper PC was added, changed or removed, or the ops service saw
#: it come, go, or start or finish a run. The rows follow in ``helper_pcs``.
HELPER_PCS = "helper_pcs"
#: TASK-4919: bug reports arrived, were sorted or reviewed. Topic only: they are an admin's to read.
BUG_REPORTS = "bug_reports"

#: Every topic a browser may receive. Closed: the client ignores anything else.
TOPICS = frozenset({OPS_JOBS, GPU, QUEUE_HOLD, APPROVAL_POLICIES, MEDIA, SCHEDULES,
                    MAINTENANCE_JOBS, DELIVERIES, NOTIFICATIONS, FREEZE, OPS_CATALOG,
                    OPS_CATALOG_PROPOSALS, PLAYGROUND,
                    UTILITY_USAGE, NEXTCLOUD_TALK, GUIDANCE, PROFILE_SUMMARY,
                    VOICE_CLONING, RELEASE_UPDATES, BUG_REPORTS, HELPER_PCS})

#: Bursts of commits inside this window produce one fingerprint pass.
MIN_INTERVAL_SECONDS = 1.0

# One read per topic; each returns a row tuple that changes exactly when the
# UI's view of that topic does. Ledgers that only grow (ops_jobs) are read
# through their indexes: one aggregate with a FILTER reads every wide row.
_FINGERPRINTS: dict[str, str] = {
    OPS_JOBS: (
        "SELECT (SELECT count(*) FROM ops_jobs), (SELECT max(finished_at) FROM ops_jobs),"
        # A running release job's summary moves with each step of the release,
        # and a queued job's progress says what it waits for.
        " (SELECT md5(coalesce(string_agg(id || ':' || state || CASE WHEN host_unit_name LIKE 'release:%'"
        "  OR state = 'queued' THEN coalesce(progress_json, '') ELSE '' END, ',' ORDER BY id), ''))"
        "  FROM ops_jobs WHERE finished_at IS NULL)"
    ),
    GPU: (
        "SELECT (SELECT md5(coalesce(string_agg(s::text, ','), '')) FROM gpu_handoff_state s),"
        " (SELECT count(*) FROM gpu_handoff_video_jobs),"
        " (SELECT md5(coalesce(string_agg(c::text, ','), '')) FROM gpu_video_calibrations c)"
    ),
    APPROVAL_POLICIES: "SELECT count(*), coalesce(sum(version), 0), max(updated_at) FROM tool_approval_policies",
    MEDIA: (
        "SELECT count(*), max(completed_at),"
        " md5(coalesce(string_agg(id || ':' || status || ':' || coalesce(progress::text, ''), ','"
        "  ORDER BY id) FILTER (WHERE completed_at IS NULL), ''))"
        " FROM media_generations"
    ),
    SCHEDULES: (
        "SELECT count(*), md5(coalesce(string_agg(run_id || ':' || state, ',' ORDER BY run_id)"
        "  FILTER (WHERE state IN ('pending', 'queued', 'running')), ''))"
        " FROM prompt_occurrences"
    ),
    # Edits bump version; create and hard delete move the count.
    OPS_CATALOG: "SELECT count(*), coalesce(sum(version), 0), max(updated_at) FROM ops_operations",
    OPS_CATALOG_PROPOSALS: (
        "SELECT count(*), md5(coalesce(string_agg(id || ':' || status, ',' ORDER BY id), ''))"
        " FROM ops_catalog_proposals"
    ),
    HELPER_PCS: "SELECT count(*), max(id), max(updated_at) FROM ops_helper_pcs",
    PLAYGROUND: (
        "SELECT count(*), md5(coalesce(string_agg(id || ':' || coalesce(opened_at::text, '')"
        "  || ':' || coalesce(archived_at::text, '') || ':' || coalesce(trashed_at::text, '')"
        "  || ':' || coalesce(expired_at::text, '') || ':' || coalesce(revision, 1)::text,"
        "  ',' ORDER BY id), ''))"
        " FROM playground_artifacts"
    ),
    # Append-only; the primary key index answers this without a scan.
    UTILITY_USAGE: "SELECT max(id) FROM utility_usage",
    NEXTCLOUD_TALK: (
        "SELECT (SELECT md5(coalesce(string_agg(key || ':' || value_json, ',' ORDER BY key), ''))"
        "  FROM runtime_settings WHERE scope_type = 'global' AND key LIKE 'nextcloud_talk_health:%'),"
        " (SELECT md5(coalesce(string_agg(slug || ':' || nextcloud_config::text, ',' ORDER BY slug), ''))"
        "  FROM bot_profiles WHERE nextcloud_config IS NOT NULL)"
    ),
}


def state_changed_event(topics: Iterable[str]) -> dict | None:
    """The closed event for ``topics`` (unknown ones dropped); None when empty."""
    known = sorted(set(topics) & TOPICS)
    return {"_type": EVENT_TYPE, "topics": known} if known else None


async def publish_state_changed(service: Any, topics: Iterable[str]) -> bool:
    """Publish on the global config stream. Never raises; False when not sent."""
    event = state_changed_event(topics)
    subscriber = service._redis_subscriber
    if event is None or subscriber is None:
        return False
    try:
        return await subscriber.publish_global_config_event(event) is not None
    except Exception:  # noqa: BLE001 - UIs reconcile on reconnect and on their slow timer
        log.warning("state_changed publish failed for %s", event["topics"], exc_info=True)
        return False


#: TASK-3183: topics that move the live ops-job list.
LIVE_JOB_TOPICS = frozenset({OPS_JOBS})
LIVE_JOBS_EVENT_TYPE = "ops_jobs_live"
#: A larger live list goes out as ``jobs: null``: clients reload it instead.
MAX_LIVE_JOBS_IN_EVENT = 300


def _read_live_jobs(service: Any) -> list[dict] | None:
    from ..ops.live_jobs import live_jobs_snapshot
    from .dependencies import get_ops_store

    store = get_ops_store(service.config)
    if store.engine is None:
        return None
    return live_jobs_snapshot(store)


def live_jobs_event(jobs: list[dict] | None, as_of: int) -> dict:
    """``{"_type": "ops_jobs_live", "as_of": ms, "jobs": [...] | null}``.

    The same rows ``GET /v1/ops/jobs/live`` returns, which every client may
    already read; null means "too many or unreadable, reload".
    """
    if jobs is not None and len(jobs) > MAX_LIVE_JOBS_IN_EVENT:
        jobs = None
    return {"_type": LIVE_JOBS_EVENT_TYPE, "as_of": as_of, "jobs": jobs}


async def publish_live_jobs(service: Any) -> bool:
    """Publish the live job list on the global stream. Never raises."""
    subscriber = service._redis_subscriber
    if subscriber is None:
        return False
    as_of = int(time.time() * 1000)
    try:
        jobs = await asyncio.to_thread(_read_live_jobs, service)
    except Exception:  # noqa: BLE001 - clients reload on null
        log.warning("live ops jobs read failed; sending a reload hint", exc_info=True)
        jobs = None
    try:
        return await subscriber.publish_global_config_event(live_jobs_event(jobs, as_of)) is not None
    except Exception:  # noqa: BLE001 - clients reconcile on resync
        log.warning("ops_jobs_live publish failed", exc_info=True)
        return False


HELPER_PCS_EVENT_TYPE = "helper_pcs"


def _read_helper_pcs(service: Any) -> list[dict]:
    from ..ops.helper_pcs import list_helpers
    from .dependencies import get_ops_store

    return list_helpers(get_ops_store(service.config).engine)


async def publish_helper_pcs(service: Any) -> bool:
    """Publish ``{"_type": "helper_pcs", "as_of": ms, "helpers": [...] | null}``,
    the rows ``GET /v1/ops/helper-pcs`` returns; null means reload. Never raises."""
    subscriber = service._redis_subscriber
    if subscriber is None:
        return False
    as_of = int(time.time() * 1000)
    try:
        helpers = await asyncio.to_thread(_read_helper_pcs, service)
    except Exception:  # noqa: BLE001 - clients reload on null
        log.warning("helper PCs read failed; sending a reload hint", exc_info=True)
        helpers = None
    try:
        return await subscriber.publish_global_config_event(
            {"_type": HELPER_PCS_EVENT_TYPE, "as_of": as_of, "helpers": helpers}) is not None
    except Exception:  # noqa: BLE001 - clients reconcile on resync
        log.warning("helper_pcs publish failed", exc_info=True)
        return False


def read_fingerprints(engine: Any, extra: dict[str, Callable[[Any], Any]] | None = None) -> dict[str, Any]:
    """Each topic's current fingerprint; a topic whose read fails is omitted."""
    result: dict[str, Any] = {}
    with engine.connect() as conn:
        for topic, sql in _FINGERPRINTS.items():
            try:
                with conn.begin_nested():
                    result[topic] = tuple(conn.execute(sa_text(sql)).first() or ())
            except Exception:  # noqa: BLE001 - a missing table just isn't watched
                log.debug("state fingerprint %s unavailable", topic, exc_info=True)
        for topic, read in (extra or {}).items():
            try:
                with conn.begin_nested():
                    result[topic] = read(conn)
            except Exception:  # noqa: BLE001
                log.debug("state fingerprint %s unavailable", topic, exc_info=True)
    return result


def _queue_hold_fingerprint(conn) -> tuple:
    from ..delivery.user_stop_hold import live_hold_counts

    return live_hold_counts(conn)


#: Not a browser topic: a moved path gets its ``provider_usage`` report pushed.
_BACKGROUND_SPEND = "background_spend"


def _background_spend_fingerprint(conn) -> dict:
    from .usage.background_spend import recent_background_spend

    return recent_background_spend(conn)


class StateWatcher:
    """Publish ``state_changed`` for topics whose fingerprint moved since the last pass."""

    def __init__(self, service: Any, engine: Any, *, min_interval: float = MIN_INTERVAL_SECONDS):
        self.service = service
        self.engine = engine
        self.min_interval = min_interval
        self._loop: asyncio.AbstractEventLoop | None = None
        self._event: asyncio.Event | None = None
        self._marked: set[str] = set()
        self._lock = threading.Lock()
        self._last: dict[str, Any] = {}
        self.passes = 0
        self.health = LoopHealth()

    # Thread-safe: called from routes' threadpool, the scheduler and other loops.
    def nudge(self) -> None:
        """Re-read the fingerprints soon (state changed without a commit notify)."""
        loop, event = self._loop, self._event
        if loop is None or event is None:
            return
        try:
            loop.call_soon_threadsafe(event.set)
        except RuntimeError:  # loop closed (shutdown)
            pass

    def mark(self, *topics: str) -> None:
        """Publish these topics on the next pass even if no fingerprint moved."""
        with self._lock:
            self._marked.update(topics)
        self.nudge()

    def _take_marked(self) -> set[str]:
        with self._lock:
            marked, self._marked = self._marked, set()
        return marked

    def _read(self) -> dict[str, Any]:
        return read_fingerprints(self.engine, {
            QUEUE_HOLD: _queue_hold_fingerprint, _BACKGROUND_SPEND: _background_spend_fingerprint})

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self.health = this_loop()
        self._event = commit_wake.subscribe(self.service) or asyncio.Event()
        try:
            self._last = await asyncio.to_thread(self._read)
        except Exception:  # noqa: BLE001 - the first pass sets the baseline instead
            log.warning("state watcher baseline read failed", exc_info=True)
        last_pass = time.monotonic()
        while True:
            await commit_wake.wait_for_wake(self._event, commit_wake.backstop(self.service, commit_wake.BACKSTOP_SECONDS))
            # Coalesce a burst of commits into one pass.
            delay = self.min_interval - (time.monotonic() - last_pass)
            if delay > 0:
                await asyncio.sleep(delay)
            self._event.clear()
            last_pass = time.monotonic()
            await self.check()

    async def check(self) -> set[str]:
        """One pass: read, diff against the last pass, publish; returns the changed topics."""
        self.passes += 1
        try:
            current = await asyncio.to_thread(self._read)
        except Exception as exc:  # noqa: BLE001 - the next wake retries
            self.health.failed(exc)
            return set()
        self.health.succeeded()
        last = self._last
        changed = {topic for topic, value in current.items() if topic in last and last[topic] != value}
        # A topic that only now became readable has no baseline: not a change.
        changed |= self._take_marked()
        self._last = {**last, **current}
        if _BACKGROUND_SPEND in changed:
            from .usage.usage_push import request_usage_push

            changed.remove(_BACKGROUND_SPEND)
            for path, at in current[_BACKGROUND_SPEND].items():
                if last[_BACKGROUND_SPEND].get(path) != at:
                    request_usage_push(path)
        if changed and not await publish_state_changed(self.service, changed):
            # Keep them for the next pass rather than losing the change.
            with self._lock:
                self._marked |= changed
            return changed
        if changed & LIVE_JOB_TOPICS:
            await publish_live_jobs(self.service)
        if HELPER_PCS in changed:
            await publish_helper_pcs(self.service)
        if SCHEDULES in changed:
            await asyncio.to_thread(coming_up.publish_all, self.engine)
        return changed


def watcher_of(service: Any) -> StateWatcher | None:
    return service._state_watcher


def mark(service: Any, *topics: str) -> None:
    watcher = watcher_of(service)
    if watcher is not None:
        watcher.mark(*topics)


async def run_state_watcher(service: Any, engine: Any) -> str:
    """The app loop. PostgreSQL only: fingerprints and commit notifies need it."""
    if engine is None or engine.dialect.name != "postgresql":
        return "no PostgreSQL"
    watcher = StateWatcher(service, engine)
    service._state_watcher = watcher
    await watcher.run()


__all__ = ["APPROVAL_POLICIES", "EVENT_TYPE", "LIVE_JOBS_EVENT_TYPE", "LIVE_JOB_TOPICS", "FREEZE", "GPU", "MAINTENANCE_JOBS", "MEDIA", "NOTIFICATIONS", "OPS_CATALOG", "OPS_CATALOG_PROPOSALS", "OPS_JOBS",
           "PLAYGROUND", "QUEUE_HOLD", "SCHEDULES", "UTILITY_USAGE", "NEXTCLOUD_TALK", "StateWatcher", "TOPICS", "mark", "publish_state_changed",
           "read_fingerprints", "run_state_watcher", "state_changed_event", "watcher_of"]
