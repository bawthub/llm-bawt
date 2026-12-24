"""System gates: the hold/deny primitive shared by freeze and quiesce (TASK-1233).

One gate row per owner activation (``system_gates``), never overwritten. The
row id IS the generation. A gate is live while ``released_at IS NULL AND
expires_at > now()`` on the database clock, so the app and the ops reconciler
share one time source. Gates from several owners coexist; an owner releases
only its own.

``gate_blocks`` is the one predicate every admission edge asks. The caller
holds ``turn_admission.lock_target(conn, bot_id)`` and evaluates it in the
same transaction, so each check is linearized with ``activate_hold`` (which
takes the same per-bot locks before it inserts the gate): either the producer
commits first and the roster captures its row, or the gate commits first and
the producer sees it.

Scope is stored as a predicate and resolved at check time against the bot's
current profile (S3): a bot that moves onto a held backend is held, one that
moves off is released. Only agent bots are ever gated; chat bots never
are. Gates are PostgreSQL-only, like the lock that linearizes them.

``turn_admission`` imports this module; never the reverse.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from typing import Any, Mapping

from sqlalchemy import text as sa_text

from ..bot_types import normalize_bot_type
from ..utils.schema import SchemaBootstrapGuard, drop_columns, ensure_columns, ensure_relations

#: The ops reconciler's wake channel (``ops.store.JOB_CREATED_CHANNEL``).
OPS_WAKE_CHANNEL = "ops_job_created"

logger = logging.getLogger(__name__)

HOLD = "hold"
DENY = "deny"
GATE_MODES = frozenset({HOLD, DENY})

OWNER_JOB = "job"
OWNER_OPERATOR = "operator"
OWNER_KINDS = frozenset({OWNER_JOB, OWNER_OPERATOR})

# The closed set of admission edges that ask a gate.
ACTOR_KINDS = frozenset({"reserve", "save_turn", "enqueue", "delivery_claim", "schedule", "steer"})
# Edges that may re-attach to a run already accepted before the gate (C1).
_REATTACH_ACTORS = frozenset({"delivery_claim", "save_turn"})

# Roster dispositions, assigned by ``activate_hold`` (B4).
REVOKED_UNSTARTED = "revoked_unstarted"  # reservation revoked; counts as drained
ACCEPTED = "accepted"  # reserved with execution evidence; drains on exit
RUNNING = "running"  # pending / streaming / cancelling
DISPOSITIONS = frozenset({REVOKED_UNSTARTED, ACCEPTED, RUNNING})

# Control states on a member row (the control lane, B3).
CONTROL_STATES = frozenset({
    "pending", "steering", "steered", "unsupported", "not_needed", "self", "unconfirmed", "cancelled",
})


class GateScopeError(ValueError):
    """A gate scope or spec that cannot be stored."""


@dataclass(frozen=True)
class GateScope:
    """Which agent bots a gate covers, as a predicate evaluated at check time.

    Exactly one of: every agent bot, agent bots on the named backends, or the
    named agent bots. Chat bots are never covered. ``except_bots`` (TASK-2852)
    leaves the named bots out of a covering scope, so a bot that froze the
    fleet can still be woken by its op result and do the work it froze for.
    """

    all_agents: bool = False
    backends: frozenset[str] = frozenset()
    bots: frozenset[str] = frozenset()
    except_bots: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if sum((bool(self.all_agents), bool(self.backends), bool(self.bots))) != 1:
            raise GateScopeError("a gate scope names exactly one of all_agents, backends or bots")

    @classmethod
    def every_agent(cls) -> "GateScope":
        return cls(all_agents=True)

    @classmethod
    def on_backends(cls, *backends: str) -> "GateScope":
        return cls(backends=frozenset(b.strip().lower() for b in backends if b and b.strip()))

    @classmethod
    def for_bots(cls, *bots: str) -> "GateScope":
        return cls(bots=frozenset(b.strip().lower() for b in bots if b and b.strip()))

    def excluding(self, *bots: str) -> "GateScope":
        names = frozenset(b.strip().lower() for b in bots if b and b.strip())
        return replace(self, except_bots=self.except_bots | names) if names else self

    def covers(self, bot_id: str, *, bot_type: str | None, agent_backend: str | None) -> bool:
        if normalize_bot_type(bot_type, agent_backend) != "agent":
            return False
        slug = bot_id.strip().lower()
        if slug in self.except_bots:
            return False
        if self.all_agents:
            return True
        if self.backends:
            return (agent_backend or "").strip().lower() in self.backends
        return slug in self.bots

    def to_json(self) -> str:
        if self.all_agents:
            data: dict[str, Any] = {"all_agents": True}
        elif self.backends:
            data = {"backends": sorted(self.backends)}
        else:
            data = {"bots": sorted(self.bots)}
        if self.except_bots:
            data["except_bots"] = sorted(self.except_bots)
        return json.dumps(data)

    @classmethod
    def from_json(cls, raw: Any) -> "GateScope":
        data = json.loads(raw) if isinstance(raw, str) else raw
        if not isinstance(data, Mapping):
            raise GateScopeError(f"unreadable gate scope: {raw!r}")
        if data.get("all_agents"):
            scope = cls.every_agent()
        elif data.get("backends"):
            scope = cls.on_backends(*data["backends"])
        else:
            scope = cls.for_bots(*(data.get("bots") or ()))
        return scope.excluding(*(data.get("except_bots") or ()))


@dataclass(frozen=True)
class GateActor:
    """Which admission edge is asking, and for which turn (no authority of its own)."""

    kind: str
    turn_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ACTOR_KINDS:
            raise ValueError(f"unknown gate actor kind {self.kind!r}")


@dataclass(frozen=True)
class GateBlock:
    """The live gate that refused an admission. ``id`` is the generation."""

    id: int
    mode: str
    owner_kind: str
    owner_id: str
    reason: str | None
    expires_at: datetime
    # TASK-3295: the bots a bot-scoped gate names; empty for a fleet or
    # backend-wide gate, so wording can say "<bot> is held", not "system frozen".
    held_bots: frozenset[str] = frozenset()

    @property
    def refusal(self) -> str:
        """The wire code: a deny gate freezes (503), a hold gate holds (409)."""
        return "system_frozen" if self.mode == DENY else "system_held"


@dataclass(frozen=True)
class GateSpec:
    """What ``activate_hold`` inserts. ``ttl_seconds`` is added to the DB clock."""

    owner_kind: str
    owner_id: str
    mode: str
    scope: GateScope
    ttl_seconds: float
    reason: str | None = None
    allow_actors: frozenset[str] = field(default_factory=frozenset)
    # TASK-1692 "in the room": an operator deny gate that still lets the user's
    # own chat through (as a gate-scoped Send now) and holds, rather than
    # refuses, every other producer at enqueue.
    admit_user: bool = False

    def __post_init__(self) -> None:
        if self.admit_user and (self.owner_kind != OWNER_OPERATOR or self.mode != DENY):
            raise GateScopeError("admit_user is only for an operator deny gate")
        if self.owner_kind not in OWNER_KINDS:
            raise GateScopeError(f"unknown gate owner kind {self.owner_kind!r}")
        if not (self.owner_id or "").strip():
            raise GateScopeError("a gate needs an owner_id")
        if self.mode not in GATE_MODES:
            raise GateScopeError(f"unknown gate mode {self.mode!r}")
        if not self.ttl_seconds or self.ttl_seconds <= 0:
            raise GateScopeError("a gate needs a positive ttl")
        unknown = set(self.allow_actors) - ACTOR_KINDS
        if unknown:
            raise GateScopeError(f"unknown allow_actors: {sorted(unknown)}")


_schema_guard = SchemaBootstrapGuard()


GATE_SCHEMA_REVISION = "0004_gates"


def ensure_gate_schema(engine) -> None:
    """Create the gate tables once per engine (PostgreSQL only)."""
    if not _is_postgres(engine):
        return
    from ..utils.alembic_state import owns

    if owns(engine, GATE_SCHEMA_REVISION):
        return  # TASK-631: revision 0004_gates owns this DDL
    _schema_guard.run(engine, "system-gates", bootstrap_gate_schema)


def bootstrap_gate_schema(conn) -> None:
    """Idempotent DDL for the gate tables; shared by the runtime path and 0004."""
    ensure_relations(conn, _GATE_RELATIONS)
    ensure_columns(conn, "system_gates", _GATE_ADDED_COLUMNS)
    ensure_columns(conn, "gate_members", _MEMBER_ADDED_COLUMNS)
    ensure_relations(conn, _MEMBER_ADDED_RELATIONS)
    drop_columns(conn, "gate_members", _MEMBER_RETIRED_COLUMNS)


# Created only when the catalog lacks them (``ensure_relations``): even a no-op
# ``CREATE INDEX IF NOT EXISTS`` takes SHARE on its table and would queue every
# writer (binds pin members, ``pin_member_request``) behind an open transaction.
_GATE_RELATIONS = {
    "system_gates": """
        CREATE TABLE IF NOT EXISTS system_gates (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            owner_kind VARCHAR(16) NOT NULL CHECK (owner_kind IN ('job','operator')),
            owner_id VARCHAR(128) NOT NULL,
            mode VARCHAR(8) NOT NULL CHECK (mode IN ('hold','deny')),
            scope JSONB NOT NULL,
            reason TEXT,
            allow_actors JSONB NOT NULL DEFAULT '[]'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            expires_at TIMESTAMPTZ NOT NULL,
            released_at TIMESTAMPTZ
        )
    """,
    "ix_system_gates_unreleased": """
        CREATE INDEX IF NOT EXISTS ix_system_gates_unreleased
        ON system_gates (expires_at) WHERE released_at IS NULL
    """,
    "ix_system_gates_owner": """
        CREATE INDEX IF NOT EXISTS ix_system_gates_owner ON system_gates (owner_id)
    """,
    "gate_members": """
        CREATE TABLE IF NOT EXISTS gate_members (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            gate_id BIGINT NOT NULL REFERENCES system_gates(id),
            bot_id VARCHAR(128) NOT NULL,
            turn_id VARCHAR(128) NOT NULL,
            turn_status VARCHAR(32) NOT NULL,
            disposition VARCHAR(24) NOT NULL
              CHECK (disposition IN ('revoked_unstarted','accepted','running')),
            backend VARCHAR(64),
            agent_session_key VARCHAR(128),
            agent_request_id VARCHAR(128),
            producer_kind VARCHAR(16) NOT NULL DEFAULT 'ordinary',
            producer_id VARCHAR(128),
            producer_claim VARCHAR(128),
            control_state VARCHAR(16) NOT NULL DEFAULT 'pending'
              CHECK (control_state IN ('pending','steering','steered','unsupported',
                                       'not_needed','self','unconfirmed','cancelled')),
            control_error TEXT,
            ack_status VARCHAR(32),
            ack_note TEXT,
            acked_at TIMESTAMPTZ,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (gate_id, turn_id)
        )
    """,
    "ix_gate_members_turn": """
        CREATE INDEX IF NOT EXISTS ix_gate_members_turn ON gate_members (turn_id)
    """,
    # TASK-1749/1748: every steer let past or pushed through a live gate, one
    # row per (gate, kind, subject) (``gate_steer_escalation``).
    "gate_escalations": """
        CREATE TABLE IF NOT EXISTS gate_escalations (
            id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            gate_id BIGINT NOT NULL REFERENCES system_gates(id) ON DELETE CASCADE,
            bot_id VARCHAR(128) NOT NULL,
            kind VARCHAR(32) NOT NULL,
            subject VARCHAR(128) NOT NULL,
            actor VARCHAR(160) NOT NULL,
            turn_id VARCHAR(128),
            outcome TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (gate_id, kind, subject)
        )
    """,
    # TASK-1798: what a quiesce job's end sent each bot it held. One row per
    # (job, bot, kind); ``kind='done'`` with bot ``*`` marks the job finished.
    "ops_resume_notices": """
        CREATE TABLE IF NOT EXISTS ops_resume_notices (
            job_id VARCHAR(64) NOT NULL,
            bot_id VARCHAR(128) NOT NULL,
            kind VARCHAR(16) NOT NULL CHECK (kind IN ('resume','escalation','done')),
            delivery_id VARCHAR(96),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (job_id, bot_id, kind)
        )
    """,
}

# Every gate_members column added after the table shipped; ``ensure_columns``
# alters only what the catalog lacks, so a migrated schema takes no lock.
_GATE_ADDED_COLUMNS = {
    # TASK-1692: "in the room" freeze (``GateSpec.admit_user``). NULL on rows
    # from before the column reads as false.
    "admit_user": ("BOOLEAN", "false"),
}

_MEMBER_ADDED_COLUMNS = {
    # (f): when control_state last changed. Every UPDATE that changes it sets
    # it in the same statement (no trigger). NULL on pre-existing rows, never
    # the migration's own time; readers use COALESCE(control_changed_at, created_at).
    "control_changed_at": ("TIMESTAMPTZ", "now()"),
    # test_Z (b): the exit evidence home when the member's turn row is gone
    # (``stamp_member_exit``); the same record shape as the turn-row stamp.
    "execution_exit": ("JSONB", None),
    # TASK-1431: the control-lane delivery that asks this member's pinned run.
    # Authority is this link, read at claim and at grant; never a ref stored
    # on the delivery.
    "control_delivery_id": ("VARCHAR(96)", None),
    # TASK-1243: the pinned run's steer capabilities, copied from the turn row
    # with ``agent_request_id`` (capture and pin-at-bind). NULL = legacy row.
    "agent_steer_caps": ("VARCHAR(64)", None),
}

# The TASK-1233 B3 pump's own claim, lease, retry and generation, retired by
# the TASK-1431 control lane (S3: the delivery dispatcher owns retry and the
# member's link is ``control_delivery_id``). Dropped once a build that no longer
# reads them was loaded and verified (S4). An already-contracted table takes no
# ALTER. Rolling back past S3 needs these columns back: re-add them first.
_MEMBER_RETIRED_COLUMNS = (
    "control_request_id",
    "control_claim_token",
    "control_lease_expires_at",
    "control_attempts",
    "control_next_attempt_at",
    "control_generation",
)

# Indexes over added columns, created after ``_MEMBER_ADDED_COLUMNS``.
_MEMBER_ADDED_RELATIONS = {
    "ix_gate_members_control_delivery": """
        CREATE INDEX IF NOT EXISTS ix_gate_members_control_delivery
        ON gate_members (control_delivery_id) WHERE control_delivery_id IS NOT NULL
    """,
}


def _is_postgres(conn) -> bool:
    return getattr(getattr(conn, "dialect", None), "name", None) == "postgresql"


def _clock(fresh: bool) -> str:
    """The DB clock a gate decision reads.

    ``now()`` is the transaction start. A decision taken after waiting on a
    target lock passes ``fresh=True`` to read the wall clock instead
    (``clock_timestamp()``), so an expiry that passed during the wait counts
    (TASK-1327 IR1). Every other gate keeps the transaction-start clock.
    """
    return "clock_timestamp()" if fresh else "now()"


def _live(*, fresh: bool = False) -> str:
    return f"released_at IS NULL AND expires_at > {_clock(fresh)}"


_LIVE = _live()


def live_condition(*, fresh: bool = False) -> str:
    """The SQL predicate for a live ``system_gates`` row (unreleased, unexpired)."""
    return _live(fresh=fresh)

_GATE_COLUMNS = "id, mode, owner_kind, owner_id, reason, expires_at"


def _live_gates(conn) -> list[Mapping[str, Any]]:
    return conn.execute(sa_text(
        f"SELECT {_GATE_COLUMNS}, scope, allow_actors, COALESCE(admit_user, false) AS admit_user"
        f" FROM system_gates WHERE {_LIVE}"
    )).mappings().all()


def room_gate_ids(conn, bot_id: str) -> frozenset[int]:
    """Live "in the room" gates (``admit_user``) covering ``bot_id`` (TASK-1692).

    Call after ``lock_target(conn, bot_id)``. Empty off PostgreSQL or for a
    bot that is not an agent.
    """
    if not _is_postgres(conn):
        return frozenset()
    rooms = [row for row in _live_gates(conn) if row["admit_user"] and row["mode"] == DENY]
    if not rooms:
        return frozenset()
    profile = _bot_profile(conn, bot_id)
    if profile is None:
        return frozenset()
    return frozenset(
        int(row["id"]) for row in rooms
        if GateScope.from_json(row["scope"]).covers(
            bot_id, bot_type=profile["bot_type"], agent_backend=profile["agent_backend"]))


def job_hold_gate_ids(conn) -> frozenset[int]:
    """Live hold gates owned by an ops job, i.e. quiesces (TASK-2853).

    The user's own steer into a running turn passes these; call after
    ``lock_target``. Empty off PostgreSQL.
    """
    if not _is_postgres(conn):
        return frozenset()
    return frozenset(int(row["id"]) for row in _live_gates(conn)
                     if row["mode"] == HOLD and row["owner_kind"] == "job")


def _bot_profile(conn, bot_id: str) -> Mapping[str, Any] | None:
    return conn.execute(sa_text(
        "SELECT bot_type, agent_backend FROM bot_profiles WHERE slug=:bot"
    ), {"bot": bot_id}).mappings().first()


def _jsonb(raw: Any) -> Any:
    return json.loads(raw) if isinstance(raw, str) else raw


def _block(row: Mapping[str, Any]) -> GateBlock:
    raw_scope = row.get("scope")
    held = GateScope.from_json(raw_scope).bots if raw_scope is not None else frozenset()
    return GateBlock(
        id=int(row["id"]), mode=row["mode"], owner_kind=row["owner_kind"],
        owner_id=row["owner_id"], reason=row["reason"], expires_at=row["expires_at"],
        held_bots=held,
    )


def gate_blocks(
    conn, bot_id: str, actor: GateActor, *, exclude_owner_id: str | None = None,
    exclude_gate_ids: frozenset[int] = frozenset(),
) -> GateBlock | None:
    """The strictest live gate refusing ``actor`` on ``bot_id``, else None.

    Call after ``lock_target(conn, bot_id)`` in the admission's transaction.
    A gate does not block when: it doesn't cover the bot (scope resolved now,
    agent bots only); ``actor.kind`` is in its ``allow_actors``; or the actor
    re-attaches (``delivery_claim``/``save_turn``) to a turn that gate's
    roster recorded as ``accepted`` (C1). Strictest: deny before hold, then
    the latest ``expires_at``. Always None off PostgreSQL.

    ``exclude_owner_id`` drops that exact owner's gates BEFORE the strictest
    choice, so every other gate is still evaluated in full (the TASK-1327
    user-Stop bypass asks "does anything else block?"). ``exclude_gate_ids``
    drops exact generations the same way (TASK-1749 Send now names the gates
    the user forced past; a later generation still holds).
    """
    if not _is_postgres(conn):
        return None
    gates = [row for row in _live_gates(conn)
             if row["owner_id"] != exclude_owner_id and int(row["id"]) not in exclude_gate_ids]
    if not gates:
        return None
    profile = _bot_profile(conn, bot_id)
    if profile is None:
        return None  # not a known bot, so not an agent bot
    blocking = []
    for row in gates:
        scope = GateScope.from_json(row["scope"])
        if not scope.covers(bot_id, bot_type=profile["bot_type"], agent_backend=profile["agent_backend"]):
            continue
        if actor.kind in set(_jsonb(row["allow_actors"]) or ()):
            continue
        if actor.kind in _REATTACH_ACTORS and actor.turn_id and _accepted_member(conn, row["id"], actor.turn_id):
            continue
        blocking.append(row)
    return _strictest(blocking)


def _strictest(rows) -> GateBlock | None:
    """Deny before hold, then the latest ``expires_at`` (then the newest id)."""
    if not rows:
        return None
    return _block(max(rows, key=lambda row: (row["mode"] == DENY, row["expires_at"], row["id"])))


def covering_gates(conn, profiles: Mapping[str, tuple[str | None, str | None]]) -> dict[str, GateBlock]:
    """The strictest live gate covering each bot, in one query (TASK-1400).

    ``profiles`` maps bot slug → ``(bot_type, agent_backend)``. A readout, not
    an admission: actor allowances and re-attach exemptions are ignored, so a
    covered bot is reported held even where one admission edge may still pass.
    Bots no gate covers are absent. Always empty off PostgreSQL.
    """
    if not _is_postgres(conn) or not profiles:
        return {}
    gates = [(row, GateScope.from_json(row["scope"])) for row in _live_gates(conn)]
    covered: dict[str, GateBlock] = {}
    for bot_id, (bot_type, agent_backend) in profiles.items():
        rows = [row for row, scope in gates
                if scope.covers(bot_id, bot_type=bot_type, agent_backend=agent_backend)]
        block = _strictest(rows)
        if block is not None:
            covered[bot_id] = block
    return covered


def _accepted_member(conn, gate_id: int, turn_id: str) -> bool:
    return conn.execute(sa_text(
        "SELECT 1 FROM gate_members WHERE gate_id=:gate AND turn_id=:turn AND disposition='accepted'"
    ), {"gate": gate_id, "turn": turn_id}).first() is not None


def gate_is_live(conn, gate_id: int, *, fresh: bool = False) -> bool:
    """Is generation ``gate_id`` unreleased and unexpired on the DB clock (``_clock``)?"""
    if not _is_postgres(conn):
        return False
    return conn.execute(sa_text(
        f"SELECT 1 FROM system_gates WHERE id=:id AND {_live(fresh=fresh)}"
    ), {"id": gate_id}).first() is not None


def live_gate_for_owner(conn, owner_id: str, *, fresh: bool = False) -> GateBlock | None:
    """``owner_id``'s live gate (exact match), the latest-expiring if several, else None."""
    if not _is_postgres(conn):
        return None
    row = conn.execute(sa_text(
        f"SELECT {_GATE_COLUMNS} FROM system_gates WHERE owner_id=:owner AND {_live(fresh=fresh)}"
        " ORDER BY expires_at DESC, id DESC LIMIT 1"
    ), {"owner": owner_id}).mappings().first()
    return _block(row) if row is not None else None


def extend_gate(conn, gate_id: int, *, owner_id: str, ttl_seconds: float, fresh: bool = False) -> bool:
    """Renew a live gate's lease; extends only, never shortens.

    False when the gate is released, already expired, or not ``owner_id``'s:
    a lapsed gate is never revived (the caller opens a new generation).
    ``fresh`` reads both the liveness and the new lease from the wall clock.
    """
    return bool(conn.execute(sa_text(f"""
        UPDATE system_gates
        SET expires_at=GREATEST(expires_at, {_clock(fresh)} + (:ttl * interval '1 second'))
        WHERE id=:id AND owner_id=:owner AND {_live(fresh=fresh)}
    """), {"id": gate_id, "owner": owner_id, "ttl": float(ttl_seconds)}).rowcount)


def release_gates(conn, *, owner_id: str, gate_id: int | None = None) -> list[int]:
    """Release ``owner_id``'s unreleased gates (one generation, or all of them).

    Owner-matched: no owner can release another owner's gate. Releasing an
    expired gate still stamps ``released_at`` (idempotent). Returns the ids
    released by this call.
    """
    clause = " AND id=:id" if gate_id is not None else ""
    rows = conn.execute(sa_text(
        "UPDATE system_gates SET released_at=now()"
        f" WHERE owner_id=:owner AND released_at IS NULL{clause} RETURNING id"
    ), {"owner": owner_id, "id": gate_id}).all()
    released = sorted(int(row[0]) for row in rows)
    for released_id in released:
        notify_gate_change(conn, released_id)
    return released


GATE_CHANGED_CHANNEL = "system_gate_changed"


def notify_gate_change(conn, gate_id: int) -> None:
    """Tell listeners a gate opened or released (TASK-1676), on commit.

    Postgres delivers a NOTIFY only if the writing transaction commits, so a
    rolled-back gate is never announced. Payload: the gate id.
    """
    if _is_postgres(conn):
        conn.execute(sa_text("SELECT pg_notify(:channel, :gate)"),
                     {"channel": GATE_CHANGED_CHANNEL, "gate": str(gate_id)})


def has_execution_evidence(turn: Mapping[str, Any]) -> bool:
    """May this reserved turn already be executing at a bridge? (C1)

    ``agent_request_id`` is bound before every chat.send publish, and the
    expired-lease re-arm keeps it, so its absence proves nothing was sent.
    A crash between bind and publish over-counts, the conservative direction.
    """
    return bool(turn.get("agent_request_id"))


# B1: the execution_exit record, a top-level per-attempt key of a turn's
# request_json (turn_termination.ATTEMPT_KEYS): late writes keep it, a re-arm drops it.
EXECUTION_EXIT_KEY = "execution_exit"
EXIT_SOURCES = frozenset({"a", "b", "c"})


def execution_exit_record(*, source: str, request_id: str, backend: str, boot_id: str,
                          exited: bool | None, at: datetime | None = None) -> dict[str, Any]:
    """The one constructor of a B1 ``execution_exit`` record, for every source and both homes.

    ``boot_id`` names the bridge boot that produced the evidence. Anything the
    drain rule could misread is refused here rather than stored.
    """
    if source not in EXIT_SOURCES:
        raise ValueError(f"unknown exit source {source!r}")
    for name, value in (("request_id", request_id), ("backend", backend), ("boot_id", boot_id)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if exited is not None and not isinstance(exited, bool):
        raise ValueError("exited must be a bool or None")
    if at is not None and at.tzinfo is None:
        raise ValueError("at must be timezone-aware")
    return {"backend": backend, "request_id": request_id, "boot_id": boot_id, "source": source,
            "exited": exited, "at": (at or datetime.now(timezone.utc)).isoformat()}


def _replaces(existing: Any, record: Mapping[str, Any]) -> bool:
    """A record never replaces a confirmed exit of the same request (idempotent per request_id).

    A late ``exited=false`` cannot undo a proof, and a repeated stamp is a no-op.
    """
    return not (isinstance(existing, Mapping) and existing.get("exited") is True
                and existing.get("request_id") == record.get("request_id"))


def stamp_turn_exit(conn, turn_id: str, record: Mapping[str, Any]) -> bool:
    """B1 source (a)'s writer: stamp ``record`` as the turn row's ``execution_exit``.

    Only for the request the row is bound to, from its backend when the row
    has one, and never over a confirmed exit (``_replaces``). Locks only the
    turn row. The key is a per-attempt key: later turn writes keep it and a
    re-arm drops it (``turn_termination.ATTEMPT_KEYS``). A refused stamp is
    logged (a drifted backend name would otherwise disable every source (a)
    stamp silently); the idempotent ``_replaces`` no-op is not.
    """
    if not _is_postgres(conn):
        return False
    from ..service.turn_termination import dump_payload, turn_payload  # keeps this module's import closure DB-only

    row = conn.execute(sa_text(
        "SELECT request_json, agent_request_id, agent_backend FROM turn_logs WHERE id=:id FOR NO KEY UPDATE"
    ), {"id": turn_id}).mappings().first()
    if row is None or not row["agent_request_id"] or row["agent_request_id"] != record.get("request_id") or (
            row["agent_backend"] and str(record.get("backend") or "").lower() != row["agent_backend"].lower()):
        logger.warning(
            "execution_exit not stamped on turn %s: record request=%s backend=%s, row %s",
            turn_id, record.get("request_id"), record.get("backend"),
            "missing" if row is None else f"request={row['agent_request_id']} backend={row['agent_backend']}")
        return False
    payload = turn_payload(row["request_json"])
    if not _replaces(payload.get(EXECUTION_EXIT_KEY), record):
        return False
    payload[EXECUTION_EXIT_KEY] = dict(record)
    conn.execute(sa_text("UPDATE turn_logs SET request_json=:json WHERE id=:id"),
                 {"json": dump_payload(payload), "id": turn_id})
    # A gate member's exit may drain its gate: wake the ops reconciler on commit.
    conn.execute(sa_text(
        "SELECT pg_notify(:channel, 'drain:' || m.gate_id) FROM gate_members m WHERE m.turn_id=:id LIMIT 1"
    ), {"channel": OPS_WAKE_CHANNEL, "id": turn_id})
    return True


@dataclass(frozen=True)
class DrainStatus:
    """Is one roster member drained? ``reason`` names the evidence or the blocker."""

    member_id: int
    turn_id: str
    drained: bool
    reason: str


def execution_exit_drains(record: Any, *, request_id: str | None, backend: str | None) -> tuple[bool, str]:
    """The one B1 drain rule for an ``execution_exit`` record.

    Drained only on ``exited is True`` from a known source, for exactly this
    request id (a null id never matches) and, when the member has one, its
    backend. Everything else is a named blocker, never a guess.
    """
    if not request_id:
        return False, "no_request_id"
    if not isinstance(record, Mapping):
        return False, "no_execution_exit"
    if record.get("request_id") != request_id:
        return False, "request_mismatch"
    if backend and str(record.get("backend") or "").lower() != backend.lower():
        return False, "backend_mismatch"
    if record.get("source") not in EXIT_SOURCES:
        return False, "unknown_exit_source"
    if record.get("exited") is not True:
        return False, "exit_unconfirmed"
    return True, f"execution_exit:{record['source']}"


def _pinned_request(row: Mapping[str, Any]) -> str | None:
    """A member's request: the roster's pin, else the one its turn bound after capture (same attempt)."""
    return row["agent_request_id"] or row["turn_request_id"]


def _pinned_caps(row: Mapping[str, Any]) -> str | None:
    """The steer capabilities of ``_pinned_request``'s run (TASK-1243)."""
    return row["agent_steer_caps"] if row["agent_request_id"] else row["turn_steer_caps"]


def _drain_status(row: Mapping[str, Any]) -> DrainStatus:
    from ..service.turn_termination import turn_payload  # keeps this module's import closure DB-only

    if row["disposition"] == REVOKED_UNSTARTED:
        drained, reason = True, REVOKED_UNSTARTED
    elif row["turn_present"] is None:
        # test_Z: the turn row is gone, so the member row is the evidence home.
        # A request id is bound (and pinned here, ``pin_member_request``)
        # before every publish, so a member that never got one never ran.
        if not row["agent_request_id"]:
            drained, reason = True, "never_bound"
        else:
            drained, reason = execution_exit_drains(
                row["member_exit"], request_id=row["agent_request_id"], backend=row["backend"])
            reason = reason if drained else f"turn_missing:{reason}"
    else:
        drained, reason = execution_exit_drains(
            turn_payload(row["request_json"]).get(EXECUTION_EXIT_KEY),
            request_id=_pinned_request(row),
            backend=row["backend"],
        )
    return DrainStatus(int(row["id"]), row["turn_id"], drained, reason)


_DRAIN_ROWS = """
    SELECT m.id, m.turn_id, m.disposition, m.backend, m.agent_request_id,
           m.execution_exit AS member_exit, t.id AS turn_present, t.agent_request_id AS turn_request_id, t.request_json
    FROM gate_members m LEFT JOIN turn_logs t ON t.id = m.turn_id
    WHERE m.gate_id = :gate {extra} ORDER BY m.id
"""


def gate_drain_status(conn, gate_id: int) -> list[DrainStatus]:
    """Every member of generation ``gate_id`` with its drain verdict, in one query."""
    rows = conn.execute(sa_text(_DRAIN_ROWS.format(extra="")), {"gate": gate_id}).mappings().all()
    return [_drain_status(row) for row in rows]


def member_drained(conn, gate_id: int, turn_id: str) -> DrainStatus | None:
    """One member's drain verdict; None when ``turn_id`` is not a member of ``gate_id``."""
    row = conn.execute(sa_text(_DRAIN_ROWS.format(extra="AND m.turn_id = :turn")),
                       {"gate": gate_id, "turn": turn_id}).mappings().first()
    return _drain_status(row) if row is not None else None


def pin_member_request(conn, turn_id: str, request_id: str, steer_caps: str | None = None) -> int:
    """test_Z (a) pin-at-bind: record a newly bound request on every member row of the turn.

    The binder calls this in its own transaction, after it has locked the turn
    row; ``activate_hold`` locks the captured turn rows too, so a bind racing a
    capture is either read by the capture or pins the committed member. Only an
    unpinned member is filled: the roster's pinned request decides (B1). Every
    gate, live or not (review z-r1): ``never_bound`` is sound only if every bind
    pins, and a member of a lost generation may still be carried. The run's
    ``steer_caps`` (TASK-1243) are pinned with its request.
    """
    if not _is_postgres(conn):
        return 0
    return conn.execute(sa_text(
        "UPDATE gate_members SET agent_request_id=:request, agent_steer_caps=:caps"
        " WHERE turn_id=:turn AND agent_request_id IS NULL"
    ), {"turn": turn_id, "request": request_id, "caps": steer_caps}).rowcount


def stamp_member_exit(conn, member_id: int, record: Mapping[str, Any]) -> bool:
    """test_Z (b): stamp exit evidence on a member whose turn row is gone.

    ``record`` (``execution_exit_record``) is judged by the same
    ``execution_exit_drains``. While the turn row exists it stays the one
    evidence home, so this writes nothing and returns False; it never replaces
    a confirmed exit either (``_replaces``).
    """
    existing = conn.execute(sa_text(
        "SELECT m.execution_exit FROM gate_members m WHERE m.id=:id"
        " AND NOT EXISTS (SELECT 1 FROM turn_logs t WHERE t.id = m.turn_id) FOR UPDATE OF m"
    ), {"id": member_id}).first()
    if existing is None or not _replaces(existing[0], record):
        return False
    conn.execute(sa_text("UPDATE gate_members SET execution_exit=CAST(:record AS jsonb) WHERE id=:id"),
                 {"id": member_id, "record": json.dumps(dict(record), default=str)})
    conn.execute(sa_text("SELECT pg_notify(:channel, 'drain:' || gate_id) FROM gate_members WHERE id=:id"),
                 {"channel": OPS_WAKE_CHANNEL, "id": member_id})
    return True


def bots_in_scope(conn, scope: GateScope) -> list[str]:
    """Every agent bot the scope covers right now, in lock order (sorted)."""
    rows = conn.execute(sa_text("SELECT slug, bot_type, agent_backend FROM bot_profiles")).mappings().all()
    return sorted(
        row["slug"] for row in rows
        if scope.covers(row["slug"], bot_type=row["bot_type"], agent_backend=row["agent_backend"])
    )


def insert_gate(conn, spec: GateSpec, *, fresh: bool = False) -> GateBlock:
    """Insert one gate row (``activate_hold`` calls this under the target locks).

    ``fresh`` starts the lease on the wall clock rather than the transaction start.
    """
    row = conn.execute(sa_text(f"""
        INSERT INTO system_gates (owner_kind, owner_id, mode, scope, reason, allow_actors,
                                  admit_user, expires_at)
        VALUES (:owner_kind, :owner_id, :mode, CAST(:scope AS jsonb), :reason,
                CAST(:allow AS jsonb), :admit_user, {_clock(fresh)} + (:ttl * interval '1 second'))
        RETURNING {_GATE_COLUMNS}
    """), {
        "owner_kind": spec.owner_kind, "owner_id": spec.owner_id, "mode": spec.mode,
        "scope": spec.scope.to_json(), "reason": spec.reason, "admit_user": spec.admit_user,
        "allow": json.dumps(sorted(spec.allow_actors)), "ttl": float(spec.ttl_seconds),
    }).mappings().one()
    notify_gate_change(conn, int(row["id"]))
    return _block(row)


@dataclass(frozen=True)
class GateMember:
    """One roster row: an open turn captured at activation, with its disposition."""

    gate_id: int
    bot_id: str
    turn_id: str
    turn_status: str
    disposition: str
    backend: str | None = None
    agent_session_key: str | None = None
    agent_request_id: str | None = None
    agent_steer_caps: str | None = None
    producer_kind: str = "ordinary"
    producer_id: str | None = None
    producer_claim: str | None = None
    control_state: str = "pending"

    def __post_init__(self) -> None:
        if self.disposition not in DISPOSITIONS:
            raise ValueError(f"unknown disposition {self.disposition!r}")
        if self.control_state not in CONTROL_STATES:
            raise ValueError(f"unknown control state {self.control_state!r}")


def initial_control_state(owner_kind: str, disposition: str) -> str:
    """Only a job-owned gate steers its members, and never a revoked one (nothing runs)."""
    return "pending" if owner_kind == OWNER_JOB and disposition != REVOKED_UNSTARTED else "not_needed"


_MEMBER_FIELDS = tuple(f.name for f in fields(GateMember))
_MEMBER_COLUMNS = ", ".join(_MEMBER_FIELDS)


def insert_member(conn, member: GateMember, *, skip_existing: bool = False) -> bool:
    """Write one roster row. ``skip_existing`` (carry-forward only) yields to a fresh row."""
    conflict = " ON CONFLICT (gate_id, turn_id) DO NOTHING" if skip_existing else ""
    return bool(conn.execute(sa_text(
        f"INSERT INTO gate_members ({_MEMBER_COLUMNS})"
        f" VALUES ({', '.join(':' + name for name in _MEMBER_FIELDS)}){conflict}"
    ), vars(member)).rowcount)


def carry_forward(conn, *, predecessor: int, gate: GateBlock) -> list[GateMember]:
    """Carry ``predecessor``'s undrained members into ``gate`` (fresh roster already written).

    A fresh capture sees only open rows, but a member whose row ended without
    a confirmed exit (B1) may still be running; dropping it on a rebuild would
    let the action kill it. It is carried as ``running``, exit-tracked only.
    Scope governs admission only (``gate_blocks``); the roster governs drain.
    Carried members are kept regardless of current scope (r2 S3): a bot that
    left the scope is admitted again, but its old run still sits on the held
    backend and must drain. Over-waiting is bounded by the quiesce timeout. A
    turn the fresh capture already has keeps the fresh row (UNIQUE(gate_id,
    turn_id)); acknowledgements carry onto it either way, so a rebuild never
    erases a bot's ack. A member-row ``execution_exit`` is not carried: one that
    drains is never carried, and the exit sweep stamps the live generation.

    A carried member takes ``_pinned_request``, the drain's own rule: a second
    guard behind pin-at-bind for a request bound without ``bind_agent_bridge``
    (test_Z z-r1). Runs in the caller's transaction.
    """
    undrained = [status.member_id for status in gate_drain_status(conn, predecessor) if not status.drained]
    rows = conn.execute(sa_text(
        f"SELECT {', '.join('m.' + name for name in _MEMBER_FIELDS)}, t.status AS current_status,"
        " t.agent_request_id AS turn_request_id, t.agent_steer_caps AS turn_steer_caps"
        " FROM gate_members m LEFT JOIN turn_logs t ON t.id = m.turn_id"
        " WHERE m.gate_id = :old AND m.id = ANY(:ids) ORDER BY m.id"
    ), {"old": predecessor, "ids": undrained}).mappings().all() if undrained else []
    carried: list[GateMember] = []
    for row in rows:
        # Never ``accepted``: its row is no longer an open reservation, and the
        # C1 re-attach exemption must not let a re-armed retry start under hold.
        member = GateMember(**{**{name: row[name] for name in _MEMBER_FIELDS}, "gate_id": gate.id,
                               "turn_status": row["current_status"] or row["turn_status"],
                               "agent_request_id": _pinned_request(row),
                               "agent_steer_caps": _pinned_caps(row),
                               "disposition": RUNNING,
                               "control_state": initial_control_state(gate.owner_kind, RUNNING)})
        if insert_member(conn, member, skip_existing=True):
            carried.append(member)
    # One ack carry for the whole new roster, fresh rows and carried rows alike.
    conn.execute(sa_text("""
        UPDATE gate_members AS fresh
        SET ack_status = prior.ack_status, ack_note = prior.ack_note, acked_at = prior.acked_at
        FROM gate_members AS prior
        WHERE fresh.gate_id = :new AND prior.gate_id = :old AND prior.turn_id = fresh.turn_id
          AND prior.ack_status IS NOT NULL
    """), {"new": gate.id, "old": predecessor})
    _carry_control_links(conn, predecessor=predecessor, gate_id=gate.id)
    return carried


def _carry_control_links(conn, *, predecessor: int, gate_id: int) -> None:
    """Keep a rebuilt run's in-flight control ask (TASK-1431 §3, r2 R1b).

    A fresh member of the same turn and pinned request, not linked yet,
    inherits its predecessor's link while that row still absorbs, read
    ``FOR SHARE``. This only narrows a race: ``activate_hold`` does not hold
    the producer's ``lock_target``, so a claim can still settle the row dead
    in parallel, and the producer re-links any member whose row is dead
    (r2 R1a). No turn row is locked.
    """
    from .control_lane import ABSORBING_SQL

    if conn.execute(sa_text("SELECT to_regclass('inter_bot_deliveries')")).scalar() is None:
        return  # no delivery store on this database: nothing was ever linked
    links = conn.execute(sa_text(f"""
        SELECT prior.turn_id, prior.agent_request_id, prior.control_delivery_id
        FROM gate_members prior
        JOIN inter_bot_deliveries d ON d.id = prior.control_delivery_id
        WHERE prior.gate_id = :old AND prior.control_state = 'steering' AND {ABSORBING_SQL}
        ORDER BY prior.id
        FOR SHARE OF d
    """), {"old": predecessor}).mappings().all()
    for link in links:
        conn.execute(sa_text("""
            UPDATE gate_members SET control_delivery_id = :delivery, control_state = 'steering',
                control_changed_at = now()
            WHERE gate_id = :new AND turn_id = :turn AND agent_request_id = :request
              AND control_state = 'pending' AND control_delivery_id IS NULL
        """), {"new": gate_id, "turn": link["turn_id"], "request": link["agent_request_id"],
               "delivery": link["control_delivery_id"]})


__all__ = [
    "ACCEPTED",
    "ACTOR_KINDS",
    "job_hold_gate_ids",
    "room_gate_ids",
    "DENY",
    "DISPOSITIONS",
    "DrainStatus",
    "EXECUTION_EXIT_KEY",
    "EXIT_SOURCES",
    "GateActor",
    "GateBlock",
    "GateMember",
    "GateScope",
    "GateScopeError",
    "GateSpec",
    "HOLD",
    "OWNER_JOB",
    "OWNER_OPERATOR",
    "REVOKED_UNSTARTED",
    "RUNNING",
    "bots_in_scope",
    "carry_forward",
    "ensure_gate_schema",
    "execution_exit_drains",
    "execution_exit_record",
    "extend_gate",
    "gate_blocks",
    "gate_drain_status",
    "gate_is_live",
    "has_execution_evidence",
    "initial_control_state",
    "insert_gate",
    "insert_member",
    "live_gate_for_owner",
    "member_drained",
    "pin_member_request",
    "release_gates",
    "stamp_member_exit",
    "stamp_turn_exit",
]
