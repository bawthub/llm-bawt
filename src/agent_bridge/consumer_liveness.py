"""Is anything reading the mansion command stream for a backend? (TASK-2692)

Each harness bridge reads ``agent:commands`` through its own consumer group and
re-reads at least every few seconds (blocking XREADGROUP). A turn published for
a backend whose group has no recently active consumer reaches nobody and would
only fail at the run's inactivity timeout, ten minutes later. This check reads
``XINFO CONSUMERS`` (no RPC, nothing published) so the app can refuse such a
turn, or stop offering the harness, within seconds.

Housed bridges read their house streams instead; house routing has its own
lease check (:mod:`agent_bridge.houses`), so this covers only the mansion.
"""

from __future__ import annotations

import time
from typing import Any

from .publisher import MANSION_COMMANDS_STREAM

#: The consumer group each bridged backend reads the mansion stream with.
BACKEND_GROUPS: dict[str, str] = {
    "claude-code": "claude-code-bridge",
    "codex": "codex-bridge",
    "local": "local-model-bridge",
}
#: A live bridge re-reads every 5 s; a consumer silent for longer than this is gone.
MAX_IDLE_MS = 60_000
#: A live answer is reused this long so busy bots don't query Redis every turn.
LIVE_CACHE_S = 30.0

BACKEND_LABELS = {"claude-code": "Claude Code", "codex": "Codex", "local": "local model"}

_live_until: dict[str, float] = {}


class BridgeUnavailable(RuntimeError):
    """No bridge is running for this backend, so a turn would reach nobody."""


def unavailable_message(backend: str) -> str:
    label = BACKEND_LABELS.get(backend, backend)
    return (
        f"Nothing on this install runs the {label} harness, so this bot can't answer. "
        f"Pick another harness in the bot's settings."
    )


def _field(info: Any, name: str) -> Any:
    if isinstance(info, dict):
        if name in info:
            return info[name]
        return info.get(name.encode())
    return None


async def mansion_consumer_live(redis: Any, backend: str, *, now: float | None = None) -> bool | None:
    """True when *backend*'s mansion group has a consumer active within MAX_IDLE_MS.

    None means "can't tell" (unknown backend or Redis error); callers then let
    the turn through, as before. False means no group or only stale consumers.
    """
    group = BACKEND_GROUPS.get(backend)
    reader = getattr(redis, "xinfo_consumers", None)
    if group is None or not callable(reader):
        return None
    clock = time.monotonic() if now is None else now
    if _live_until.get(backend, 0.0) > clock:
        return True
    try:
        consumers = await reader(MANSION_COMMANDS_STREAM, group)
    except Exception as exc:
        text = str(exc)
        if "NOGROUP" in text or "no such key" in text.lower():
            return False
        return None
    if not isinstance(consumers, (list, tuple)):
        return None
    for info in consumers:
        idle = _field(info, "idle")
        try:
            if idle is not None and int(idle) <= MAX_IDLE_MS:
                _live_until[backend] = clock + LIVE_CACHE_S
                return True
        except (TypeError, ValueError):
            continue
    return False


async def backend_runnable(redis_url: str | None, backend: str) -> bool:
    """False only when Redis answers and nothing reads *backend*'s mansion group."""
    if not (redis_url or "").strip() or backend not in BACKEND_GROUPS:
        return True
    import redis.asyncio as aioredis

    client = aioredis.from_url(redis_url, decode_responses=True,
                               socket_timeout=2.0, socket_connect_timeout=2.0)
    try:
        return await mansion_consumer_live(client, backend) is not False
    except Exception:
        return True
    finally:
        try:
            await client.aclose()
        except Exception:
            pass


def reset_cache() -> None:
    _live_until.clear()
