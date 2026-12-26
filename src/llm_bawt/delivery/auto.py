"""``auto`` deliveries: steer only into a turn on the same card (TASK-2773).

A bot-to-bot send that names no delivery mode is ``auto``. It is stored as a
steer row (``prefer_steer`` true) carrying :data:`AUTO_KEY`. At claim time,
under the target lock, the dispatcher decides:

* target idle: start one turn, exactly like any other row;
* target running a turn the app attributes to the same task as the row's
  ``task_id`` (``turn_task.resolve_turn_tasks``, the same attribution the
  fleet chips show as "busy TASK-N"): steer that turn;
* anything else (another card, no attributed card, an untagged message):
  the row becomes a plain wait-for-turn-end row for good, so it starts the
  target's next turn after the current one ends and keeps FIFO order with
  other waiting rows.

A card has two names (``TASK-N`` and its canonical id), and either may be on
the row or the turn. The send route resolves the row's ``task_id`` to both
before enqueue (:func:`resolve_task_aliases`, outside any lock) and stores
them as :data:`ALIASES_KEY`; the claim never does network I/O. An unresolved
name only matches itself, so an unknown mapping waits.

A row already pinned to a steer target keeps it only while its current RPC
generation may have reached the bridge (an ambiguous replay must reuse the
same target and id). A generation the bridge definitively rejected was never
sent, so that row is re-checked like a new one (:func:`unsent_steer`). So is
a first attempt the app refused before publishing any RPC (run not ready, or
a system gate): the dispatcher hands that generation back (:func:`unclaim`).

The conversion is permanent on purpose: once a message has been held for the
next turn, a later re-attribution of the running turn does not pull it back
in. Explicit ``steer_or_idle``, ``steer_only`` and ``when_idle`` rows never
carry the key and are untouched. The receipt keeps reporting ``auto``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Mapping

from sqlalchemy import text

logger = logging.getLogger(__name__)

AUTO = "auto"
AUTO_KEY = "steer_same_task"  # the stored payload flag; "held" once converted
ALIASES_KEY = "task_aliases"  # every name of the row's card, resolved at send
# Claim metadata: the steer generation last moved to STEERING (possibly sent).
CLAIMED_GENERATION_KEY = "steer_claimed_generation"
PRIOR_CLAIM_KEY = "steer_prior_claimed_generation"  # before the current attempt


def is_auto(payload: Mapping[str, Any] | None) -> bool:
    payload = payload or {}
    return bool(payload.get(AUTO_KEY)) and payload.get("prefer_steer", True) is not False


def requested_auto(payload: Mapping[str, Any] | None) -> bool:
    """The sender asked for auto, whether or not the row is held now."""
    return bool((payload or {}).get(AUTO_KEY))


def _metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    meta = row.get("metadata_json") or {}
    if isinstance(meta, str):
        meta = json.loads(meta)
    return meta if isinstance(meta, dict) else {}


def unsent_steer(row: Mapping[str, Any]) -> bool:
    """A steer row whose current generation never went out (definitive rejection)."""
    if row.get("delivery_mode") != "steer":
        return False
    meta = _metadata(row)
    claimed = meta.get(CLAIMED_GENERATION_KEY)
    if claimed is None:
        return False  # claimed before this field existed: treat as ambiguous
    try:
        return int(meta.get("steer_generation") or 0) > int(claimed)
    except (TypeError, ValueError):
        return False


def claimed_generation(row: Mapping[str, Any]) -> dict[str, Any]:
    """Metadata merge for a claim that moves the row to STEERING.

    Also keeps what was claimed before this attempt (:data:`PRIOR_CLAIM_KEY`)
    so a refusal before any RPC can hand the generation back
    (:func:`unclaim`). ``-1`` means never claimed; ``None`` means unknown (a
    steer row claimed before this field existed), which stays ambiguous.
    """
    meta = _metadata(row)
    try:
        generation = max(0, int(meta.get("steer_generation") or 0))
    except (TypeError, ValueError):
        generation = 0
    if CLAIMED_GENERATION_KEY in meta:
        prior = meta.get(CLAIMED_GENERATION_KEY)
    else:
        prior = None if row.get("delivery_mode") == "steer" else -1
    return {CLAIMED_GENERATION_KEY: generation, PRIOR_CLAIM_KEY: prior}


def unclaim(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Metadata merge for a steer refused before any RPC was published.

    This attempt sent nothing, so the generation returns to what was claimed
    before it. When an earlier attempt already claimed the same generation
    (it may have reached the bridge), or that is unknown, nothing changes and
    the row stays an ambiguous replay.
    """
    meta = metadata or {}
    prior, claimed = meta.get(PRIOR_CLAIM_KEY), meta.get(CLAIMED_GENERATION_KEY)
    try:
        if prior is None or claimed is None or int(prior) >= int(claimed):
            return {}
    except (TypeError, ValueError):
        return {}
    return {CLAIMED_GENERATION_KEY: int(prior)}


def card_names(payload: Mapping[str, Any] | None, task_id: Any) -> set[str]:
    from ..turn_task import normalize_task_ref

    names = {normalize_task_ref(task_id)}
    aliases = (payload or {}).get(ALIASES_KEY)
    if isinstance(aliases, list):
        names.update(normalize_task_ref(alias) for alias in aliases)
    names.discard(None)
    return names  # type: ignore[return-value]


def on_same_card(conn, active: Mapping[str, Any] | None, task_id: Any,
                 payload: Mapping[str, Any] | None = None) -> bool:
    """True when the running turn is attributed to the row's task."""
    from ..turn_task import normalize_task_ref, resolve_turn_tasks

    wanted = card_names(payload, task_id)
    if active is None or not wanted:
        return False
    found = resolve_turn_tasks(conn, turn_ids=[str(active["id"])])
    return bool(found) and normalize_task_ref(found[0].task_ref) in wanted


# Repeats the predicate of ix_inter_bot_delivery_task_aliases, so it is used.
NAMES_CARD = (f"payload_json ? '{ALIASES_KEY}'"
              f" AND payload_json->'{ALIASES_KEY}' ?| CAST(:refs AS text[])")


def recorded_aliases(conn, task_ref: str) -> list[str]:
    """The card's names as an ``auto`` row of the last week recorded them, else ``[]``."""
    ref = task_ref.strip()
    found = conn.execute(text(f"""
        SELECT payload_json->'{ALIASES_KEY}' FROM inter_bot_deliveries
        WHERE created_at > now() - interval '7 days' AND {NAMES_CARD}
        ORDER BY created_at DESC LIMIT 1
    """), {"refs": [ref, ref.upper(), ref.lower()]}).scalar()
    return [name.strip() for name in found or [] if isinstance(name, str) and name.strip()]


def _read_recorded(engine, ref: str) -> list[str]:
    try:
        with engine.connect() as conn:
            return recorded_aliases(conn, ref)
    except Exception:
        logger.warning("auto delivery: could not read recorded card names for %s", ref, exc_info=True)
        return []


async def resolve_task_aliases(
    task_id: str | None, *, engine: Any = None, timeout: float = 0.5,
) -> list[str]:
    """``[shortId, id]`` for the card; ``[]`` when unknown.

    A card's names never change, so with an ``engine`` the names an earlier
    delivery recorded are used, and BawtHub is asked only about a card with
    none: its web server can take longer than ``timeout`` when busy
    (TASK-4353). Called by the send route before enqueue, never under a lock.
    A failure leaves the row matching its own name only (it then waits, never
    steers).
    """
    ref = (task_id or "").strip()
    if not ref:
        return []
    if engine is not None:
        recorded = await asyncio.to_thread(_read_recorded, engine, ref)
        if len(recorded) > 1:
            return recorded
    try:
        import httpx
        from agent_bridge.shared_tls import shared_tls

        from ..bawthub_auth import service_auth
        from ..bawthub_auth.task_api import API_PREFIX
        from ..service_urls import web_url

        async with asyncio.timeout(timeout):
            async with httpx.AsyncClient(verify=shared_tls(), base_url=web_url(), timeout=timeout,
                                         auth=service_auth()) as client:
                response = await client.get(f"{API_PREFIX}/refs", params={"ref": ref})
                response.raise_for_status()
                match = (response.json().get("tasks") or {}).get(ref)
    except Exception:
        logger.warning("auto delivery: could not resolve card names for %s", ref, exc_info=True)
        return []
    if not isinstance(match, dict):
        return []
    return [str(name) for name in (match.get("shortId"), match.get("id")) if name]


def hold_for_next_turn(conn, head: Mapping[str, Any]) -> dict[str, Any] | None:
    """Turn an ``auto`` row into a wait-for-turn-end row; return the locked row.

    An unsent steer also drops its stale steer target, as the dispatcher's
    own fallback requeue does; its generation counter is kept, so a later
    steer never reuses a rejected RPC id.
    """
    payload = head.get("payload_json") or {}
    if isinstance(payload, str):
        payload = json.loads(payload)
    payload = {**payload, "prefer_steer": False, AUTO_KEY: "held"}
    clear = (", delivery_mode=NULL, target_turn_id=NULL, transport_accepted_at=NULL"
             if unsent_steer(head) else "")
    row = conn.execute(text(f"""
        UPDATE inter_bot_deliveries SET payload_json=CAST(:payload AS jsonb),
            updated_at=CURRENT_TIMESTAMP{clear}
        WHERE id=:id AND status='QUEUED' RETURNING *
    """), {"id": head["id"], "payload": json.dumps(payload)}).mappings().first()
    return dict(row) if row is not None else None
