"""A system gate's refusal as a typed, definite answer (TASK-2853).

``SystemGateRefused`` reaches HTTP edges as ``system_frozen: <reason> (until
<iso>)``. That string is kept for existing readers; this module adds the
structured form a bot can act on without guessing: the code, reason, who owns
the gate, when it lapses, and a one-line instruction. A refusal is always a
definite non-dispatch: nothing was written, so there is nothing to reattach.
"""
from __future__ import annotations

from datetime import timezone
from typing import Any

from sqlalchemy import text as sa_text

from .turn_admission import SystemGateRefused
from .turn_gates import GateBlock

GATE_REFUSAL_CODES = frozenset({"system_frozen", "system_held"})
_OPS_FREEZE_PREFIX = "freeze:ops:job-"
_FREEZE_PREFIX = "freeze:"


def gate_owner_label(conn, block: GateBlock) -> str:
    """Who owns the gate, in words: the bot behind an ops freeze job, else its owner id."""
    owner = block.owner_id or ""
    if owner.startswith(_OPS_FREEZE_PREFIX):
        job_id = owner.removeprefix(_OPS_FREEZE_PREFIX)
        bot = None
        if conn is not None:
            try:
                bot = conn.execute(sa_text("SELECT caller_bot_id FROM ops_jobs WHERE id=:id"),
                                   {"id": job_id}).scalar()
            except Exception:  # a label, never a reason to fail the refusal
                bot = None
        return f"{bot} (ops freeze job {job_id[:8]})" if bot else f"ops freeze job {job_id[:8]}"
    if owner.startswith(_FREEZE_PREFIX):
        return owner.removeprefix(_FREEZE_PREFIX)
    if block.owner_kind == "job":
        return f"ops job {owner[:8]}"
    return owner or "unknown"


def _until(block: GateBlock) -> str:
    return block.expires_at.astimezone(timezone.utc).isoformat()


def _clock(block: GateBlock) -> str:
    return block.expires_at.astimezone(timezone.utc).strftime("%H:%M UTC")


def refusal_detail(refused: SystemGateRefused, *, owner: str | None = None) -> dict[str, Any]:
    """The HTTP ``detail`` for a gate refusal: typed fields plus the legacy string."""
    block = refused.block
    who = owner or block.owner_id or "unknown"
    if refused.code == "system_frozen" and block.held_bots:
        # A gate on named bots only: the rest of the system is running.
        advice = (f"{', '.join(sorted(block.held_bots))} is held by {who} until {_clock(block)}; "
                  "the rest of the system is running. Your message was not sent and nothing "
                  f"was queued; send it again after {_clock(block)} or once the hold is lifted.")
    elif refused.code == "system_frozen":
        advice = (f"System frozen by {who} until {_clock(block)}. Your message was not sent "
                  f"and nothing was queued; send it again after {_clock(block)} or once the "
                  "freeze is thawed.")
    else:
        advice = (f"System held by {who} until {_clock(block)}. Your message was not sent; "
                  "try again shortly.")
    return {
        "error": refused.code,
        "message": advice,
        "detail": str(refused),
        "reason": block.reason,
        "owner": who,
        "gate_id": block.id,
        "until": _until(block),
        "dispatched": False,
    }


def refusal_detail_for(conn, refused: SystemGateRefused) -> dict[str, Any]:
    """``refusal_detail`` with the owner resolved through ``conn`` (best effort)."""
    return refusal_detail(refused, owner=gate_owner_label(conn, refused.block))
