"""A bot moves itself into a free house, or out of its own (TASK-2118).

Tenancy is the existing ``bot_profiles.house`` field; routing, leases and
fencing are unchanged (``agent_bridge.houses``). This module only decides who
may take which house:

* The caller is always the bot named by its signed turn; there is no target
  argument, so a bot can never set or clear another bot's house here.
* Eligibility is the bot's runtime (an agent on a backend in
  :data:`SELF_MOVE_BACKENDS`), never its name, model or provider.
* Move-in takes only a ``free`` house: one in the deployment's configured pool
  for the bot's harness, holding a live lease for it, not asked to recycle at
  that lease's epoch, with no tenant, no admitted turn still running there and
  no send on its stream unread or unacked (a released bot's work finishes where
  it was sent). Anything else is refused; there is no force path.
* A tenant that did not pin its house keeps it only while in use: when a bot
  wants a house and none is free, one whose tenants have all been idle for
  :data:`IDLE_TENANT_S` is released and recycled, and the caller retries once it
  is back (TASK-5143). Nothing is released until somebody asks.
* Recycling an emptied house rechecks for tenants and sets its marker under the
  same lock (:func:`llm_bawt.houses.lease.request_recycle`), so a claim either
  lands first and the recycle is skipped, or sees ``recycling`` and is refused.
* A bot already housed elsewhere is refused (``already_housed``) and keeps its
  house: it moves out first, so a failed move never strands it.
* A bot may pin or unpin its own tenancy, while moving in or later
  (TASK-4150). Without a pin, ``/new`` and idling vacate the house;
  moving in again never drops a pin. Moving out ends the tenancy and its pin.
* With computer access off every turn runs in the workspace, so a house would
  do nothing: moving in and pinning are refused (TASK-5091). A tenant keeps its
  house, and may still unpin it or leave.

Every write of ``bot_profiles.house`` (self-moves here, a profile PATCH, the
``/new`` eviction, an idle release) takes :data:`HOUSE_LOCK_SQL` inside
:meth:`BotProfileStore.upsert`, and a self-move takes it before reading, so
two bots racing for one house get one winner and one ``occupied`` refusal. The
write goes through ``upsert`` with ``expected_fields``, which audits it.

A move takes effect at the bot's next turn; the current turn finishes where it
was admitted. After a move-in the route queues that next turn itself and the
current one ends (:mod:`llm_bawt.delivery.house_continuation`).
"""
from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import DateTime, text

from agent_bridge.houses import commands_stream, normalize_house

logger = logging.getLogger(__name__)

#: Harnesses whose bridges run in houses today. Other agent backends are
#: refused with :data:`UNSUPPORTED_MESSAGE` until their house bridge exists.
SELF_MOVE_BACKENDS = frozenset({"claude-code"})
UNSUPPORTED_MESSAGE = ("houses support claude-code bots only for now; "
                       "this bot's harness ({backend}) stays in the mansion")
ACCESS_OFF_MESSAGE = ("Houses need computer access, which is off; "
                      "you already have your own space in the workspace.")

#: One lock for every house assignment write; reentrant within a transaction.
HOUSE_LOCK_SQL = text("SELECT pg_advisory_xact_lock(2118, 1)")
RECYCLE_MARKER_TTL_S = 300
_HOUSED_SQL = text(
    "SELECT slug, house, house_pinned FROM bot_profiles "
    "WHERE house IS NOT NULL AND house <> '' ORDER BY slug")
PRIVATE_TENANT = "(private)"

#: An unpinned tenant quiet for this long gives its house up to a bot that asks.
IDLE_TENANT_S = 300
_LAST_TURN_SQL = text("""
    SELECT MAX(ended_at) AS last_ended,
           COUNT(*) FILTER (WHERE ended_at IS NULL) AS running,
           (SELECT COUNT(*) FROM inter_bot_deliveries
            WHERE target_bot_id = :bot AND status = 'QUEUED') AS queued
    FROM turn_logs WHERE bot_id = :bot
""").columns(last_ended=DateTime(timezone=True))


def recycle_marker_key(house: str, backend: str) -> str:
    """Set to the lease epoch when the app asks that house to recycle."""
    return f"agent:house:{house}:recycle:{backend}"


def lock_house_assignments(conn: Any) -> None:
    if conn.dialect.name == "postgresql":
        conn.execute(HOUSE_LOCK_SQL)


@dataclass(frozen=True)
class HouseState:
    """One read of the configured pool and the routing state in Redis."""

    #: ``{house: {backend: epoch}}`` for every live lease.
    leases: dict[str, dict[str, str]] = field(default_factory=dict)
    #: ``{(house, backend): epoch}`` a recycle was requested at.
    recycling: dict[tuple[str, str], str] = field(default_factory=dict)
    #: Command streams with a turn running, or a send unread or unacked.
    busy_streams: frozenset[str] = frozenset()
    #: ``{house: harness}`` from the deployment's pool; None when none is configured.
    pool: dict[str, str] | None = None
    #: Durable reservations for removal, read under the assignment lock.
    retiring: frozenset[str] = frozenset()
    #: Advertised preview origins from the same pool snapshot as ``pool``.
    preview_hosts: dict[str, str] = field(default_factory=dict)
    #: ``(house, backend)`` whose live bridge started before the mansion's
    #: (TASK-3069): it may still run code the mansion has moved past.
    stale: frozenset[tuple[str, str]] = frozenset()

    def status(self, house: str, backend: str, tenants: list) -> str:
        """``free`` | ``occupied`` | ``unconfigured`` | ``incompatible`` | ``down``
        | ``recycling`` | ``draining`` | ``retiring`` | ``stale``."""
        if tenants:
            return "occupied"
        if house in self.retiring:
            return "retiring"
        if self.pool is None or house not in self.pool:
            return "unconfigured"
        if self.pool[house] != backend:
            return "incompatible"
        epoch = self.leases.get(house, {}).get(backend)
        if not epoch:
            return "down"
        if self.recycling.get((house, backend)) == epoch:
            return "recycling"
        if commands_stream(house) in self.busy_streams:
            return "draining"
        if (house, backend) in self.stale:
            return "stale"
        return "free"


def _house_part(key: str, kind: str) -> tuple[str, str] | None:
    parts = str(key).split(":")  # agent:house:<id>:<kind>:<backend>
    if len(parts) != 5 or parts[3] != kind or not parts[4]:
        return None
    try:
        house = normalize_house(parts[2])
    except ValueError:
        return None
    return (house, parts[4]) if house else None


def _stream_busy(client: Any, stream: str) -> bool:
    """A send nobody has read, or read but not acked (no turn record yet), holds the house.

    Same rule as the ops house guard: lag Redis can't compute is never drained.
    """
    if not client.exists(stream):
        return False
    groups = client.xinfo_groups(stream)
    if not groups:
        return True  # without a consumer group, acknowledged progress is unknown
    for group in groups:
        lag = group.get("lag")
        if lag is None or int(lag) > 0 or int(group.get("pending") or 0) > 0:
            return True
    return False


def read_house_state(client: Any, pool: list[dict] | None = None) -> HouseState:
    """Pool, leases, recycle markers and stream occupancy; raises if Redis is unreadable."""
    leases: dict[str, dict[str, str]] = {}
    recycling: dict[tuple[str, str], str] = {}
    for key in client.scan_iter(match="agent:house:*:lease:*"):
        part = _house_part(key, "lease")
        epoch = client.get(key) if part else None
        if part and epoch:
            leases.setdefault(part[0], {})[part[1]] = str(epoch)
    for key in client.scan_iter(match="agent:house:*:recycle:*"):
        part = _house_part(key, "recycle")
        epoch = client.get(key) if part else None
        if part and epoch:
            recycling[part] = str(epoch)
    busy = set()
    for key in client.scan_iter(match="agent:turn:req:*"):
        stream = client.get(key)
        if stream:
            busy.add(str(stream))
    streams = {commands_stream(house) for house in leases}
    # Stopped houses lose their lease, not their unread/unacked deliveries.
    streams.update(str(key) for key in client.scan_iter(match="agent:commands:house:*"))
    for stream in streams:
        if stream not in busy and _stream_busy(client, stream):
            busy.add(stream)
    configured = None if pool is None else {h["id"]: h["harness"] for h in pool}
    preview_hosts = {h["id"]: h["preview_host"] for h in (pool or [])
                     if h.get("preview_host")}
    return HouseState(leases, recycling, frozenset(busy), configured,
                      preview_hosts=preview_hosts, stale=_stale_houses(client, leases))


def _started(raw: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(json.loads(raw)["versions"]["started_at"])
    except Exception:
        return None


def _stale_houses(client: Any, leases: dict[str, dict[str, str]]) -> frozenset[tuple[str, str]]:
    """Live houses whose bridge started before the mansion bridge (TASK-3069).

    Bridge source is bind-mounted and loaded at process start, so a house that
    started before the mansion's last restart can be running code the mansion
    has replaced (an account-2 bot then fails on an old route table). Either
    start time unknown: not stale; the existing routing stays as it was.
    """
    from agent_bridge.versions import house_versions_key, mansion_versions_key

    stale = set()
    mansion: dict[str, datetime | None] = {}
    for house, backends in leases.items():
        for backend, epoch in backends.items():
            if backend not in mansion:
                mansion[backend] = _started(client.get(mansion_versions_key(backend)))
            raw = client.get(house_versions_key(house, backend))
            try:
                same_epoch = raw is not None and str(json.loads(raw).get("epoch")) == str(epoch)
            except Exception:
                same_epoch = False
            started = _started(raw) if same_epoch else None
            if started and mansion[backend] and started < mansion[backend]:
                stale.add((house, backend))
    return frozenset(stale)


StateReader = Callable[[], HouseState]


class HouseMoveRefused(Exception):
    """A self-move was refused; nothing was written."""

    def __init__(self, code: str, message: str, status_code: int = 409, **extra: Any):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.extra = extra

    def detail(self) -> dict[str, Any]:
        return {"code": self.code, "message": str(self), **self.extra}


@dataclass(frozen=True)
class MoveResult:
    bot: str
    house: str | None
    changed: bool
    vacated: str | None = None
    #: The vacated house has no tenant left, so it may recycle.
    vacated_empty: bool = False
    #: Whether the tenancy is pinned now, and whether this call changed that.
    pinned: bool = False
    pin_changed: bool = False

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"bot": self.bot, "house": self.house, "changed": self.changed}
        if self.house:
            out["pinned"] = self.pinned
        if self.pin_changed:
            out["pin_changed"] = True
        if self.vacated:
            out["vacated"] = self.vacated
        if self.changed:
            out["effective"] = "next turn; this turn finishes where it is"
        return out


def continues_in(house: str) -> dict[str, Any]:
    """The move-in result once a turn in ``house`` is queued (TASK-3935).

    ``end_turn`` is what the Claude bridge's PostToolUse hook acts on.
    """
    return {"end_turn": True, "effective": (
        f"Stop now: this turn ends here, and a new turn starts by itself in {house} to carry on "
        "this work. Don't schedule a wake-up or start anything else first. If another message "
        f"starts your next turn instead, it runs in {house} too: handle it, then carry on.")}


def _tenants(conn: Any) -> dict[str, list[tuple[str, bool]]]:
    out: dict[str, list[tuple[str, bool]]] = {}
    for slug, house, pinned in conn.execute(_HOUSED_SQL):
        out.setdefault(str(house), []).append((str(slug), bool(pinned)))
    return out


def _caller_row(store: Any, slug: str) -> Any:
    row = store.get(slug)
    if row is None:
        raise HouseMoveRefused("not_found", f"bot {slug!r} has no profile", status_code=404)
    return row


def _backend(row: Any) -> str:
    backend = (getattr(row, "agent_backend", None) or "").strip().lower()
    if getattr(row, "bot_type", None) != "agent" or backend not in SELF_MOVE_BACKENDS:
        raise HouseMoveRefused(
            "unsupported_harness",
            UNSUPPORTED_MESSAGE.format(backend=backend or getattr(row, "bot_type", None) or "chat"),
            status_code=403)
    return backend


def _computer_allowed(conn: Any) -> bool:
    from ..computer_access import read  # here, so the ops service doesn't load it

    return read(conn)["allowed"]


def _require_computer(conn: Any) -> None:
    if not _computer_allowed(conn):
        raise HouseMoveRefused("computer_access_off", ACCESS_OFF_MESSAGE)


def _private_bots(store: Any) -> frozenset[str]:
    from ..bot_tags import BotTags

    return BotTags(store.engine).snapshot().private_bots  # unavailable: everyone private


def list_houses(store: Any, slug: str, read_state: StateReader,
                private_bots: frozenset[str] | None = None) -> dict[str, Any]:
    """Every known house: live harnesses, tenants, and its status for ``slug``'s harness."""
    row = _caller_row(store, slug)
    backend = (getattr(row, "agent_backend", None) or "").strip().lower()
    state = read_state()
    with store.engine.connect() as conn:
        tenants = _tenants(conn)
        from .retirement import reservations
        state = replace(state, retiring=frozenset(reservations(conn)))
        access_off = not _computer_allowed(conn)
    hidden = _private_bots(store) if private_bots is None else private_bots
    houses = []
    for house in sorted(set(state.pool or ()) | set(state.leases) | set(tenants) | state.retiring):
        held = tenants.get(house, [])
        houses.append({
            "house": house,
            "configured": state.pool is not None and house in state.pool,
            "harness": (state.pool or {}).get(house),
            "live": sorted(state.leases.get(house, {})),
            "tenants": [{"bot": s if s == slug or s not in hidden else PRIVATE_TENANT,
                         **({"pinned": True} if p else {})} for s, p in held],
            "status": state.status(house, backend, held),
        })
    try:
        _backend(row)
        eligible: dict[str, Any] = ({"eligible": False, "reason": ACCESS_OFF_MESSAGE}
                                    if access_off else {"eligible": True})
    except HouseMoveRefused as refused:
        eligible = {"eligible": False, "reason": str(refused)}
    if access_off and row.house:
        eligible["note"] = (f"You keep {row.house}, but it isn't used while computer access is off: "
                            "your turns run in the workspace.")
    return {"you": {"bot": row.slug, "house": row.house or None,
                    **({"pinned": True} if row.house_pinned else {}), **eligible},
            "pool_configured": state.pool is not None,
            "houses": houses}


def _idle_since(conn: Any, slug: str, now: datetime) -> datetime | None:
    """When ``slug`` last finished work, or None unless it is idle with nothing waiting."""
    row = conn.execute(_LAST_TURN_SQL, {"bot": slug}).one()
    if row.running or row.queued or row.last_ended is None:
        return None
    last = row.last_ended if row.last_ended.tzinfo else row.last_ended.replace(tzinfo=timezone.utc)
    return last if now - last >= timedelta(seconds=IDLE_TENANT_S) else None


def _release_idle(store: Any, session: Any, state: HouseState, backend: str,
                  tenants: dict[str, list[tuple[str, bool]]], houses: list[str]) -> None:
    """Empty the longest-idle of ``houses`` and refuse with it, recycling, for a retry.

    The caller holds the house lock. Returns when none can be released. A tenant's
    turn that starts meanwhile is safe: the recycling house drains it first.
    """
    from ..bot_tags import BotTags

    conn, now = session.connection(), datetime.now(timezone.utc)
    tags = BotTags(store.engine)
    found: list[tuple[datetime, str]] = []
    for house in houses:
        held = tenants.get(house, [])
        if (not held or state.status(house, backend, []) not in {"free", "stale"}
                or any(pinned or tags.excluded_reason(slug) for slug, pinned in held)):
            continue
        idle = [_idle_since(conn, slug, now) for slug, _ in held]
        if all(idle):
            found.append((max(idle), house))
    if not found:
        return
    house = min(found)[1]
    released = [slug for slug, _ in tenants[house]]
    for slug in released:
        store.upsert({
            "slug": slug, "house": None, "house_pinned": False,
            "_location_reason": "idle_evict",
            "expected_fields": {"house": house, "house_pinned": False},
            "_changed_by": "system:house-lease",
            "change_note": "idle; another bot asked for its house",
        }, session=session, require_existing=True)
    session.commit()
    logger.info("released idle house %s from %s", house, ", ".join(released))
    raise HouseMoveRefused("recycling", _REFUSALS["recycling"].format(house=house, backend=backend),
                           house=house, recycle=[house], released=released)


_REFUSALS = {
    "occupied": "{house} is occupied by a bot that is using it or has pinned it",
    "unconfigured": "{house} is not in the configured house pool",
    "incompatible": "{house} is configured for another harness than {backend}",
    "down": "{house} has no live {backend} bridge; pick a free house from the list",
    "recycling": "{house} is restarting for a fresh container; try again shortly or pick another",
    "draining": "{house} is still finishing a turn; try again shortly or pick another",
    "retiring": "{house} is reserved for removal; choose another house",
    "stale": ("{house} runs bridge code older than the mansion; it is restarting "
              "onto current code, try again shortly or pick another"),
}


def _write_pin(store: Any, session: Any, row: Any, house: str, pinned: bool) -> MoveResult:
    """Set the pin on ``row``'s tenancy of ``house``; the caller holds the house lock."""
    if bool(row.house_pinned) == pinned:
        return MoveResult(row.slug, house, changed=False, pinned=pinned)
    store.upsert({
        "slug": row.slug, "house": house, "house_pinned": pinned,
        "expected_fields": {"house": row.house, "house_pinned": bool(row.house_pinned)},
        "_changed_by": f"bot:{row.slug}",
        "change_note": f"{'pinned' if pinned else 'unpinned'} its own house",
    }, session=session, require_existing=True)
    session.commit()
    logger.info("bot %s %s its house %s", row.slug, "pinned" if pinned else "unpinned", house)
    return MoveResult(row.slug, house, changed=False, pinned=pinned, pin_changed=True)


def set_pin(store: Any, slug: str, pinned: bool) -> MoveResult:
    """Pin or unpin ``slug``'s own house; idempotent, and it never moves the bot."""
    from sqlmodel import Session

    with Session(store.engine) as session:
        lock_house_assignments(session.connection())
        row = _caller_row(store, slug)
        _backend(row)
        if pinned:
            _require_computer(session.connection())
        current = (row.house or "").strip() or None
        if not current:
            if not pinned:
                return MoveResult(slug, None, changed=False)
            raise HouseMoveRefused(
                "not_housed", "you have no house to pin; use move_in with pin=true")
        return _write_pin(store, session, row, current, pinned)


def move_in(store: Any, slug: str, house: str | None, read_state: StateReader,
            pin: bool = False) -> MoveResult:
    """Claim ``house`` (or any free one) for ``slug``; refuse anything not free or idle.

    ``pin`` keeps it through ``/new`` and idling, and also pins a house the bot
    already lives in; without it an existing pin is left alone.
    """
    from sqlmodel import Session

    try:
        wanted = normalize_house(house)
    except ValueError as exc:
        raise HouseMoveRefused("invalid_house", str(exc), status_code=400) from exc
    _backend(_caller_row(store, slug))  # refuse early, before taking the lock
    with Session(store.engine) as session:
        conn = session.connection()
        lock_house_assignments(conn)
        row = _caller_row(store, slug)  # reread under the lock
        backend = _backend(row)
        _require_computer(conn)
        current = (row.house or "").strip() or None
        if current and (not wanted or wanted == current):
            return _write_pin(store, session, row, current, pin or bool(row.house_pinned))
        if current:
            raise HouseMoveRefused(
                "already_housed", f"you live in {current}; move out first", house=current)
        tenants = _tenants(conn)
        state = read_state()
        from .retirement import reservations
        state = replace(state, retiring=frozenset(reservations(conn)))
        if state.pool is None:
            raise HouseMoveRefused("no_pool", "no house pool is configured; nothing to move into",
                                   status_code=503)
        if wanted:
            status = state.status(wanted, backend, tenants.get(wanted, []))
            if status == "occupied":
                _release_idle(store, session, state, backend, tenants, [wanted])
            if status != "free":
                raise HouseMoveRefused(
                    "house_unavailable" if status == "down" else status,
                    _REFUSALS[status].format(house=wanted, backend=backend), house=wanted,
                    **({"recycle": [wanted]} if status == "stale" else {}))
            target = wanted
        else:
            statuses = {h: state.status(h, backend, tenants.get(h, [])) for h in state.pool}
            free = sorted(h for h, st in statuses.items() if st == "free")
            if not free:
                stale = sorted(h for h, st in statuses.items() if st == "stale")
                if not stale:
                    _release_idle(store, session, state, backend, tenants, sorted(state.pool))
                raise HouseMoveRefused(
                    "no_free_house", f"no {backend} house is free right now"
                    + ("; stale houses are restarting onto current code, try again shortly"
                       if stale else ""),
                    **({"recycle": stale} if stale else {}))
            target = free[0]
        store.upsert({
            "slug": slug, "house": target, "house_pinned": pin,
            "expected_fields": {"house": row.house},
            "_changed_by": f"bot:{slug}", "change_note": "moved itself into a free house" + (" and pinned it" if pin else ""),
        }, session=session, require_existing=True)
        session.commit()
    logger.info("bot %s moved itself into house %s", slug, target)
    return MoveResult(slug, target, changed=True, pinned=pin, pin_changed=pin)


def move_out(store: Any, slug: str) -> MoveResult:
    """Vacate ``slug``'s own house (and the pin bound to it); idempotent in the mansion."""
    from sqlmodel import Session

    with Session(store.engine) as session:
        conn = session.connection()
        lock_house_assignments(conn)
        row = _caller_row(store, slug)
        _backend(row)  # same eligibility as move-in; others' tenancy is a coordinator's
        current = (row.house or "").strip() or None
        if not current:
            return MoveResult(slug, None, changed=False)
        # Leaving voluntarily ends the tenancy and the pin bound to it, as any
        # move out of a house already does; nobody else's pin is touched.
        store.upsert({
            "slug": slug, "house": None, "house_pinned": False,
            "expected_fields": {"house": current, "house_pinned": bool(row.house_pinned)},
            "_changed_by": f"bot:{slug}", "change_note": "moved itself out of its house",
        }, session=session, require_existing=True)
        remaining = [s for s, _ in _tenants(conn).get(current, []) if s != slug]
        session.commit()
    logger.info("bot %s moved itself out of house %s", slug, current)
    return MoveResult(slug, None, changed=True, vacated=current, vacated_empty=not remaining)
