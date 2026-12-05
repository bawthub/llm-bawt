"""Carry a quota-fallback follow-up back to the primary (TASK-2836 path C).

The follow-up runs in an isolated Claude session, so the primary's own
transcript never sees it. When the follow-up completes, a bounded digest is
stored on the failed primary turn's row. The next primary turn for the same
(bot, user) on the same canonical thread claims every unclaimed digest,
oldest first, and gets them on its user message, each under a stable
``fallback-<failed turn id>`` label. The claim is consumed once the claimant's
input is acknowledged: it succeeded, or it produced any reply text or tool
call. Only a claimant that failed with no such evidence releases it.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy import text

from .quota_fallback import METADATA_KEY, _tool_lines

log = logging.getLogger(__name__)

PRIMARY_HARNESS = "codex"
_MAX_REPLY_CHARS = 4000
_MAX_USER_CHARS = 2000
_MAX_DIGESTS = 5
_SUCCEEDED = ("completed", "ok")
_RELEASED = ("error", "cancelled", "aborted", "timeout")


def build_digest(*, user_prompt: str, reply: str, tool_details: Any) -> dict:
    return {
        "user": (user_prompt or "").strip()[:_MAX_USER_CHARS],
        "reply": (reply or "").strip()[:_MAX_REPLY_CHARS],
        "tools": _tool_lines(tool_details),
    }


def render_digests(digests: list[dict]) -> str:
    parts = ["[System] While your primary model was at its usage limit, your secondary "
             "model handled the following in a separate session. Treat it as your own "
             "earlier work. Each has a stable ID; if you have already seen an ID, "
             "ignore the repeat."]
    for digest in digests:
        label = digest.get("id") or "fallback"
        block = [f"[{label}] The user asked:\n{digest.get('user') or '(not recorded)'}"]
        if digest.get("tools"):
            block.append("Tools it used:\n" + "\n".join(digest["tools"]))
        block.append(f"It replied:\n{digest.get('reply') or '(no reply text)'}")
        parts.append("\n".join(block))
    return "\n\n".join(parts)


def _fallback_of(ctx) -> str | None:
    delivery_id = getattr(getattr(ctx, "request", None), "inter_bot_delivery_id", None)
    dispatcher = getattr(ctx.svc, "_inter_bot_dispatcher", None)
    if not delivery_id or dispatcher is None:
        return None
    record = dispatcher.store.get(delivery_id)
    failed = (getattr(record, "metadata", None) or {}).get(METADATA_KEY) if record else None
    return str(failed) if failed else None


def write_digest(store, *, failed_turn_id: str, followup_row: Any,
                 reply: str | None = None, tool_details: Any = None) -> bool:
    """Store the digest of a finished follow-up on its failed primary turn.

    Shared by the finalizer and the leader sweep; idempotent (first write wins).
    """
    # The durable terminal protocol stores success as "ok"; the legacy
    # finalizer stores "completed". Both are a finished follow-up.
    if getattr(followup_row, "status", None) not in _SUCCEEDED:
        return False
    if tool_details is None:
        raw = getattr(followup_row, "tool_calls_json", None)
        try:
            tool_details = json.loads(raw) if raw else []
        except (TypeError, ValueError):
            tool_details = []
    if reply is None:
        reply = str(getattr(followup_row, "response_text", "") or "")
    failed = store.get_turn(failed_turn_id)
    digest = build_digest(
        user_prompt=str(getattr(failed, "user_prompt", "") or ""),
        reply=reply, tool_details=tool_details,
    )
    with store.engine.begin() as conn:
        conn.execute(
            text("UPDATE turn_logs SET fallback_digest_json=:d WHERE id=:id"
                 " AND fallback_digest_json IS NULL"),
            {"d": json.dumps(digest), "id": failed_turn_id},
        )
    return True


def record_after_followup(ctx) -> bool:
    """Finalizer hook for a completed follow-up; best effort, never raises."""
    try:
        failed_turn_id = _fallback_of(ctx)
        if not failed_turn_id:
            return False
        store = ctx.svc._turn_log_store
        return write_digest(store, failed_turn_id=failed_turn_id,
                            followup_row=store.get_turn(ctx.turn_log_id),
                            reply=str(ctx.full_response_holder[0] or ""),
                            tool_details=ctx.tool_call_details_holder)
    except Exception:
        log.exception("Quota fallback digest failed for %s", getattr(ctx, "turn_log_id", "?"))
        return False


_ACKED = """(c.status = ANY(:succeeded) OR COALESCE(c.response_text, '') <> ''
              OR COALESCE(c.tool_calls_json, '') NOT IN ('', '[]', 'null'))"""


def claim_digests(engine, *, bot_id: str, user_id: str, thread_id: str,
                  turn_id: str) -> list[dict]:
    """Claim pending digests for this primary turn's thread, oldest first."""
    with engine.begin() as conn:
        rows = conn.execute(
            text(f"""
                SELECT f.id, f.fallback_digest_json FROM turn_logs f
                LEFT JOIN turn_logs c ON c.id = f.fallback_digest_claimed_by
                WHERE f.bot_id=:bot AND f.user_id=:user AND f.history_session_id=:thread
                  AND f.fallback_digest_json IS NOT NULL
                  AND (f.fallback_digest_claimed_by IS NULL
                       OR (c.status = ANY(:released) AND NOT {_ACKED}))
                ORDER BY f.created_at ASC LIMIT :lim
                FOR UPDATE OF f SKIP LOCKED
            """),
            {"bot": bot_id, "user": user_id, "thread": thread_id,
             "released": list(_RELEASED), "succeeded": list(_SUCCEEDED), "lim": _MAX_DIGESTS},
        ).all()
        if not rows:
            return []
        conn.execute(
            text("UPDATE turn_logs SET fallback_digest_claimed_by=:turn WHERE id = ANY(:ids)"),
            {"turn": turn_id, "ids": [row[0] for row in rows]},
        )
    out = []
    for failed_id, raw in rows:
        try:
            digest = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if isinstance(digest, dict):
            out.append({**digest, "id": f"fallback-{failed_id}"})
    return out


def apply_fallback_digests(ctx, bot, messages: list) -> list:
    """``messages`` with pending fallback digests on a primary turn. Never raises."""
    if getattr(bot, "harness", None) != PRIMARY_HARNESS:
        return messages
    try:
        from ..working_memory.turn import append_to_last_user, is_maintenance_command

        if is_maintenance_command(ctx.user_prompt):
            return messages
        engine = ctx.svc._turn_log_store.engine
        if engine is None:
            return messages
        thread_id = str((getattr(ctx, "thread_binding", None) or {})
                        .get("thread_session_id") or "").strip()
        if not thread_id:
            return messages
        digests = claim_digests(engine, bot_id=ctx.bot_id, user_id=str(ctx.user_id or ""),
                                thread_id=thread_id, turn_id=ctx.turn_log_id)
        return append_to_last_user(messages, render_digests(digests)) if digests else messages
    except Exception:
        log.warning("Quota fallback digest claim failed for %s", ctx.turn_log_id, exc_info=True)
        return messages
