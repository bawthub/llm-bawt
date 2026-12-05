"""Path C of the per-bot quota fallback (TASK-2836).

A Codex-primary turn that ends on a usage-exhaustion error is left to finish
as an ordinary failed turn. Once it is terminal, the finalizer enqueues one
system follow-up delivery to the same bot, keyed ``fallback:<failed_turn_id>``
so a replayed finalizer can never submit a second one. The executor runs that
follow-up on the bot's Claude secondary in an isolated fallback session.

Never enqueued without positive ``execution_exit`` proof for the turn's exact
bound request and backend, nor when any started tool call lacks a result
(its effect is unknown, so a retry could repeat a write). Never enqueued for
a cancelled or stopped turn, a turn without the structured
``usage_exhausted`` code, or a bot without a secondary endpoint.
"""
from __future__ import annotations

import logging
from typing import Any

from ..bot_identities import SYSTEM_BOT_ID

log = logging.getLogger(__name__)

USAGE_EXHAUSTED = "usage_exhausted"
MESSAGE_KIND = "QUOTA_FALLBACK"
METADATA_KEY = "quota_fallback_of"
_MAX_TOOLS = 20
_MAX_ARG_CHARS = 200


def fallback_key(failed_turn_id: str) -> str:
    return f"fallback:{failed_turn_id}"


def _tool_lines(details: Any) -> list[str]:
    """Started tool calls, bounded. A call with no recorded result is unknown."""
    lines: list[str] = []
    for item in list(details or [])[:_MAX_TOOLS]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("tool") or "tool")
        args = str(item.get("arguments") or item.get("input") or "")[:_MAX_ARG_CHARS]
        has_result = item.get("result") is not None or item.get("output") is not None
        state = "completed" if has_result else "outcome unknown: check before redoing it"
        lines.append(f"- {name}({args}): {state}")
    extra = len(list(details or [])) - _MAX_TOOLS
    if extra > 0:
        lines.append(f"- ... and {extra} more tool calls")
    return lines


def build_prompt(*, user_prompt: str, tool_details: Any) -> str:
    parts = [
        "[System] Your primary model hit its usage limit partway through the previous turn, "
        "so this follow-up runs on your secondary model. That failure already happened; "
        "pick up where it left off and answer the user's message below.",
    ]
    tools = _tool_lines(tool_details)
    if tools:
        parts.append("Tool calls the failed turn already started:\n" + "\n".join(tools))
    parts.append("The user's message:\n" + (user_prompt or "").strip())
    return "\n\n".join(parts)


def _has_unknown_tool(details: Any) -> bool:
    """Any started tool call without a recorded result: its effect is unknown."""
    for item in list(details or []):
        if not isinstance(item, dict):
            return True
        if item.get("result") is None and item.get("output") is None:
            return True
    return False


def exit_proven(row: Any) -> tuple[bool, str]:
    """Positive exit for the exact bound request and backend (turn_gates' fenced rule).

    A missing, mismatched or unconfirmed ``execution_exit`` stamp is no proof:
    the turn then gets the ordinary failure notice, never a follow-up.
    """
    from .turn_gates import EXECUTION_EXIT_KEY, execution_exit_drains
    from .turn_termination import turn_payload

    record = turn_payload(getattr(row, "request_json", None)).get(EXECUTION_EXIT_KEY)
    return execution_exit_drains(record, request_id=getattr(row, "agent_request_id", None),
                                 backend=getattr(row, "agent_backend", None))


def should_enqueue(*, error_code: str | None, cancelled: bool, status: str | None,
                   secondary_endpoint_id: Any, harness: str | None) -> bool:
    # Claude primaries flip inside the bridge (path B); a usage error that
    # still ends their turn means the secondary failed too. Never loop.
    return (
        harness == "codex"
        and error_code == USAGE_EXHAUSTED
        and not cancelled
        and status == "error"
        and secondary_endpoint_id is not None
    )


def load_tool_details(engine: Any, turn_id: str) -> list:
    """A turn's tool calls from ``tool_call_records`` (turn_logs.tool_calls_json is retired).

    A call with no ``ended_at`` has an unknown outcome (``result`` None). Any
    read failure is one unknown entry, so callers fail closed.
    """
    from sqlalchemy import text as sa_text

    if engine is None or not turn_id:
        return [None]
    try:
        with engine.connect() as conn:
            rows = conn.execute(sa_text(
                "SELECT tool_name, arguments_json, result_text, ended_at"
                " FROM tool_call_records WHERE turn_id=:t ORDER BY id"
            ), {"t": turn_id}).all()
    except Exception:
        log.warning("Quota fallback could not read tool calls for %s", turn_id, exc_info=True)
        return [None]
    return [
        {"name": name, "arguments": args,
         "result": (result or "") if ended is not None else None}
        for name, args, result, ended in rows
    ]


def resolve_bundle(bot_id: str, config: Any) -> tuple[int, str] | None:
    """The bot's current secondary endpoint id and its resolved Claude ref."""
    from ..bots import get_bot

    bot = get_bot(bot_id)
    secondary = getattr(bot, "secondary_endpoint_id", None)
    if secondary is None:
        return None
    catalog = config.ensure_model_catalog()
    if catalog is None:
        return None
    return secondary, catalog.resolve_endpoint(secondary, harness="claude-code").ref


def enqueue_for_turn(row: Any, *, dispatcher: Any, config: Any, tool_details: Any = None,
                     cancelled: bool = False, engine: Any = None) -> Any:
    """Enqueue the follow-up for one committed failed turn row, or None.

    Shared by the finalizer and the durable sweep, so a crash between the
    terminal commit and this enqueue is reconciled from the row alone.
    """
    if row is None or getattr(row, "ended_at", True) is None:
        return None
    turn_id = str(row.id)
    if not should_enqueue(error_code=getattr(row, "error_code", None), cancelled=cancelled,
                          status=getattr(row, "status", None), secondary_endpoint_id=0,
                          # The row's own backend: a fallback turn runs as
                          # claude-code, so its failure never re-enqueues.
                          harness=getattr(row, "agent_backend", None)):
        return None
    proven, why = exit_proven(row)
    if not proven:
        log.info("Quota fallback for %s not yet admitted: no exit proof (%s)", turn_id, why)
        return None
    details = (tool_details if tool_details is not None
               else load_tool_details(engine, turn_id))
    if _has_unknown_tool(details):
        log.info("Quota fallback for %s refused: a tool call has no recorded result", turn_id)
        return None
    if dispatcher is None or getattr(dispatcher.store, "engine", None) is None:
        log.warning("Quota fallback for %s skipped: no delivery store", turn_id)
        return None
    bundle = resolve_bundle(row.bot_id, config)
    if bundle is None:
        return None
    secondary, ref = bundle
    prompt = build_prompt(user_prompt=str(getattr(row, "user_prompt", "") or ""),
                          tool_details=details)
    record, duplicate = dispatcher.store.enqueue(
        sender_bot_id=SYSTEM_BOT_ID, target_bot_id=row.bot_id, message=prompt,
        idempotency_key=fallback_key(turn_id), message_kind=MESSAGE_KIND,
        on_gate="hold",
        # The admitted dispatch bundle: the executor runs exactly this
        # endpoint, never whatever the bot's secondary is at dequeue time.
        metadata={METADATA_KEY: turn_id, "secondary_endpoint_id": secondary,
                  "secondary_endpoint_ref": ref,
                  "history_session_id": getattr(row, "history_session_id", None)},
        payload={
            "bot_id": row.bot_id, "user": row.user_id,
            # Pinned to the failed turn's canonical thread, not whichever
            # thread is active when the delivery runs.
            "session_id": getattr(row, "history_session_id", None) or None,
            "messages": [{"role": "user", "content": prompt}],
            "prefer_steer": False, "reply_mode": "async", "stream": True,
            "extract_memory": False, "augment_memory": True,
        },
    )
    try:
        if duplicate:
            dispatcher.wake(record.target_bot_id)
        else:
            dispatcher.announce_admitted(record)
    except Exception:  # durable row; the dispatcher sweep still finds it
        log.warning("Quota fallback announce failed for %s", turn_id)
    return record


def enqueue_after_failed_turn(ctx, *, cancelled: bool) -> Any:
    """Finalizer hook; best effort, never raises into finalization.

    Returns None when exit proof has not landed yet; the leader sweep
    (``FallbackReconcilePump``) admits it once proof arrives.
    """
    try:
        if getattr(ctx, "terminal_error_code", None) != USAGE_EXHAUSTED or cancelled:
            return None
        svc = ctx.svc
        row = svc._turn_log_store.get_turn(ctx.turn_log_id)
        return enqueue_for_turn(row, dispatcher=getattr(svc, "_inter_bot_dispatcher", None),
                                config=svc.config, tool_details=ctx.tool_call_details_holder,
                                cancelled=cancelled,
                                engine=getattr(svc._turn_log_store, "engine", None))
    except Exception:
        log.exception("Quota fallback enqueue failed for %s", getattr(ctx, "turn_log_id", "?"))
        return None
