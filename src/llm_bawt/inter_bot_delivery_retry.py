"""Retry of a failed durable delivery as a new row (manual Retry, restart retry).

A retry is a *new* outbox row with new message/turn/bridge request IDs, not a
republication of the old Redis command. The original row and its failure remain
inspectable; one original delivery can create at most one retry, whichever
producer created it.

Two producers share one core and differ only by :class:`RetryPolicy`:

* **manual** (TASK-1111): the user presses Retry on a failed bot callback. The
  child replays the original message.
* **restart** (TASK-1231B): the target's bridge host shut down mid-turn or
  before the turn started (``abort_cause == HOST_SHUTDOWN`` on the turn row).
  The child carries the original request behind a note that it was
  interrupted, so a bot that had started checks its progress instead of
  repeating side effects, and a send that never started is not lost. Ordinary
  chat is eligible. The child is authored by the reserved ``system`` identity,
  never by the original author: words the user did not write are not
  attributed to them. The original author is kept in
  :data:`RETRY_ORIGINAL_AUTHOR`, so the reply-channel note still routes to a
  bot sender and an ordinary-chat child still reaches its user's view.
  Depth is one: a restart child killed again stays FAILED (visible, no loop).
"""

from __future__ import annotations

import json
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from sqlalchemy import text as sa_text
from sqlalchemy.engine import Connection

from agent_bridge.abort_contract import ABORT_CAUSE_KEY, HOST_SHUTDOWN

from .bot_identities import SYSTEM_BOT_ID
from .bot_types import is_native_turn
from .inter_bot_delivery import FAILED, InterBotDeliveryStore
from .inter_bot_delivery_record import DeliveryRecord
from .inter_bot_delivery_recovery import RESTART_RETRY_PENDING
from .message_authorship import AuthorReference

logger = logging.getLogger(__name__)

# Start of the error text every terminal-recovery fallback writes.
INCOMPLETE_RECOVERY_PREFIX = "Incomplete turn recovery: "
RESTART_RETRY_PROMPT_KEY = "inter_bot.restart_retry.continue"
DEFAULT_RESTART_RETRY_CONTINUE = (
    "[Restart retry: the service hosting your turn on the request below "
    "restarted before the turn finished. If you had already started it, check "
    "what you completed and continue from there without repeating side "
    "effects. If you had not started it, handle it now.]"
)


class DeliveryRetryConflict(ValueError):
    """The delivery cannot safely be resent as a new turn."""


@dataclass(frozen=True)
class RetryPolicy:
    """What distinguishes one retry producer from another."""

    key_prefix: str
    marker: str
    # Metadata keys that make an original ineligible (hidden from this producer).
    refused_metadata: frozenset[str]
    # Builds the child's (message, payload) from the original's.
    build: Callable[[DeliveryRecord, dict[str, Any]], tuple[str, dict[str, Any]]]
    # Who the child's message is attributed to; None keeps the original author.
    author: AuthorReference | None = None
    # Under a live system gate: "deny" refuses the retry (an operator click
    # under freeze); "hold" admits it to wait at the claim (TASK-1233).
    on_gate: str = "deny"

    def key(self, original_id: str) -> str:
        return f"{self.key_prefix}:{original_id}"


# One marker per RetryPolicy: add a new policy's marker here too, or
# ``_existing_child`` will not recognise its children.
RETRY_MARKERS = ("manual_retry_of", "restart_retry_of")
# Stamped by RequestIdentityResolver over any caller metadata, so a sender
# cannot forge a retry child with a matching key and marker.
RETRY_PRODUCER = "retry"
# Who wrote the request a system-authored retry child carries.
RETRY_ORIGINAL_AUTHOR = "retry_original_author"
# Why a host-shutdown FAILED delivery did or did not come back (audit only).
RESTART_RETRY_OUTCOME = "restart_retry_outcome"
_EXECUTION_METADATA = frozenset({
    "maintenance_barrier", "_failure_notice", RETRY_ORIGINAL_AUTHOR, RESTART_RETRY_OUTCOME,
    RESTART_RETRY_PENDING, *RETRY_MARKERS,
})


def is_system_retry(record: Any) -> bool:
    """A ``system``-authored row written by the retry producer (restart child).

    The producer key is server-stamped over caller metadata, so this cannot be
    forged by a sender.
    """
    author = getattr(record, "author", None)
    metadata = getattr(record, "metadata", None) or {}
    return (author is not None and author.entity_type == "bot"
            and author.entity_id == SYSTEM_BOT_ID
            and metadata.get("_request_identity_producer") == RETRY_PRODUCER)


def retry_original_author(record: Any) -> AuthorReference | None:
    """The author of the request a system-authored retry child carries.

    Trusted only when :func:`is_system_retry`; anywhere else the key is
    caller data and is ignored.
    """
    if not is_system_retry(record):
        return None
    value = (record.metadata or {}).get(RETRY_ORIGINAL_AUTHOR)
    if not isinstance(value, Mapping):
        return None
    entity_type, entity_id = value.get("entity_type"), value.get("entity_id")
    if not isinstance(entity_id, str) or not entity_id:
        return None
    if entity_type == "user":
        return AuthorReference.user(entity_id)
    if entity_type == "bot" and entity_id not in {SYSTEM_BOT_ID, "unknown"}:
        return AuthorReference.bot(entity_id)
    return None


def retry_reply_to(record: Any) -> str | None:
    """The bot a system-authored retry child replies to, or None."""
    author = retry_original_author(record)
    return author.entity_id if author is not None and author.entity_type == "bot" else None


def _original_author_of(original: DeliveryRecord) -> AuthorReference | None:
    # A retry of a retry keeps the first author.
    inherited = retry_original_author(original)
    if inherited is not None:
        return inherited
    author = original.author
    if author.entity_type in {"user", "bot"} and author.entity_id not in {SYSTEM_BOT_ID, "unknown", None}:
        return author
    return None


def _replay(original: DeliveryRecord, payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return original.message, payload


def resolve_restart_retry_text(target_bot_id: str | None) -> str:
    """The live "you were interrupted, continue" text, falling back to the seed.

    A registry or DB failure must never strand an interrupted delivery, so any
    error or blank body uses :data:`DEFAULT_RESTART_RETRY_CONTINUE`.
    """
    try:
        from .prompt_registry import get_prompt_resolver

        resolved = get_prompt_resolver().resolve(
            RESTART_RETRY_PROMPT_KEY,
            scope_type="bot" if target_bot_id else "global", scope_id=target_bot_id,
        )
        if resolved and (resolved.body or "").strip():
            return resolved.body
    except Exception as error:  # registry/DB failure must not block the retry
        logger.warning("restart-retry prompt resolve failed, using seed: %s", error)
    return DEFAULT_RESTART_RETRY_CONTINUE


def _continue(original: DeliveryRecord, payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Prefix the original request with the interruption note.

    The request itself is always kept, parts and attachments included: the
    host may have shut down before the turn started, and then the original
    request is the whole job.
    """
    note = resolve_restart_retry_text(original.target_bot_id)
    message = f"{note}\n\n{original.message}"
    messages = list(payload.get("messages") or [])
    last_user = next((i for i in range(len(messages) - 1, -1, -1)
                      if isinstance(messages[i], dict) and messages[i].get("role") == "user"), None)
    if last_user is None:
        messages.append({"role": "user", "content": message})
    else:
        content = messages[last_user].get("content")
        if isinstance(content, list):
            content = [{"type": "text", "text": note}, *content]
        elif isinstance(content, str):
            content = f"{note}\n\n{content}"
        else:
            content = message
        messages[last_user] = {**messages[last_user], "content": content}
    return message, {**payload, "messages": messages}


MANUAL_RETRY = RetryPolicy(
    key_prefix="manual-retry", marker="manual_retry_of",
    refused_metadata=frozenset({"prompt_schedule", "ordinary_chat", "maintenance_user_queue"}),
    build=_replay,
)

RESTART_RETRY = RetryPolicy(
    key_prefix="restart-retry", marker="restart_retry_of",
    # Ordinary chat is eligible. A /new (session intent) must not run twice, and
    # a restart child is not restart-retried again (no chains).
    refused_metadata=frozenset({
        "prompt_schedule", "maintenance_user_queue",
        "new_session_intent", "new_session_execution", "restart_retry_of",
    }),
    build=_continue,
    author=AuthorReference.bot(SYSTEM_BOT_ID),
    # The restart that interrupted the original may still hold the gate.
    on_gate="hold",
)


def restart_abort_cause(turn: Any) -> str | None:
    """Return ``HOST_SHUTDOWN`` when ``turn`` was killed by its host shutting down.

    Reads the per-attempt ``request_json.abort_cause`` audit stamped by the
    stream consumer. Only an ended ``aborted`` turn qualifies, and any explicit
    ``abort_request`` wins: a Stop the user asked for is never retried.
    That includes an ``abort_request`` a re-arm preserved from an earlier
    attempt: it is read as a user Stop too (conservative; unreachable today).
    """
    if turn is None or getattr(turn, "status", None) != "aborted" or getattr(turn, "ended_at", None) is None:
        return None
    raw = getattr(turn, "request_json", None)
    try:
        request = json.loads(raw) if isinstance(raw, str) and raw else raw
    except (TypeError, ValueError):
        return None
    if not isinstance(request, Mapping) or request.get("abort_request"):
        return None
    audit = request.get(ABORT_CAUSE_KEY)
    cause = audit.get("cause") if isinstance(audit, Mapping) else None
    return HOST_SHUTDOWN if cause == HOST_SHUTDOWN else None


def _turn_row(conn, turn_id: str | None) -> Any:
    if not turn_id:
        return None
    return conn.execute(sa_text(
        "SELECT status, ended_at, request_json, error_text, agent_request_id, terminal_protocol_state"
        " FROM turn_logs WHERE id=:id"
    ), {"id": turn_id}).mappings().first()


def _existing_child(conn, original: DeliveryRecord, policy: RetryPolicy) -> str | None:
    """A retry child of ``original`` made by a *different* producer, if any."""
    others = [marker for marker in RETRY_MARKERS if marker != policy.marker]
    clauses = " OR ".join(f"metadata_json->>'{marker}' = :id" for marker in others)
    return conn.execute(sa_text(f"""
        SELECT id FROM inter_bot_deliveries
        WHERE target_bot_id=:target AND ({clauses})
          AND metadata_json->>'_request_identity_producer' = :producer
        LIMIT 1
    """), {"target": original.target_bot_id, "id": original.id,
          "producer": RETRY_PRODUCER}).scalar_one_or_none()


def _retry(
    store: InterBotDeliveryStore, delivery_id: str, policy: RetryPolicy,
    *, eligible: Callable[[Any, DeliveryRecord, dict[str, Any]], bool] | None = None,
    connection: Connection | None = None,
) -> tuple[DeliveryRecord, bool] | None:
    """Atomically copy one failed delivery into a new durable delivery.

    Acquire the target lock before the original row lock (the cancel path uses
    that order too). The deterministic key covers ambiguous outcomes and makes
    repeated calls return the same child. ``connection`` joins the caller's
    transaction, so a claim can be failed and retried in one commit. Every
    refusal happens before the first write, so a caller may catch
    :class:`DeliveryRetryConflict` and still commit its own writes.
    """
    if store.engine is None:
        raise RuntimeError("Inter-bot delivery database unavailable")
    if connection is not None and connection.engine is not store.engine:
        raise ValueError("delivery retry requires the shared admission engine")
    with (nullcontext(connection) if connection is not None else store.engine.begin()) as conn:
        target = conn.execute(sa_text(
            "SELECT target_bot_id FROM inter_bot_deliveries WHERE id=:id"
        ), {"id": delivery_id}).scalar_one_or_none()
        if target is None:
            return None
        from .service.turn_admission import lock_target

        lock_target(conn, target)
        row = conn.execute(sa_text(
            "SELECT * FROM inter_bot_deliveries WHERE id=:id FOR UPDATE"
        ), {"id": delivery_id}).mappings().first()
        if row is None or row["target_bot_id"] != target:
            return None
        original = DeliveryRecord.from_mapping(row)
        metadata = original.metadata
        if (any(key in metadata for key in policy.refused_metadata)
                or metadata.get("_request_identity_producer") == "setup"
                or original.message_kind == "CONTEXT_MAINTENANCE"):
            return None
        if original.status != FAILED:
            raise DeliveryRetryConflict("Only failed deliveries can be retried")
        # A second reset can archive an entirely different session. The user
        # must submit an explicit new delivery if the old one requested a reset.
        if original.session_policy != "continue":
            raise DeliveryRetryConflict("Session-reset deliveries cannot be retried here")
        payload = row["payload_json"]
        if not isinstance(payload, dict):
            raise DeliveryRetryConflict("Original delivery payload is unavailable")
        if eligible is not None and not eligible(conn, original, payload):
            return None
        from .sessions.private_prompts import PROMPT_KEY, UNPROTECTED_MESSAGE, session_is_private

        if PROMPT_KEY not in payload and session_is_private(conn, payload.get("session_id")):
            # TASK-3968: an earlier version's row still has the words; a child would copy them.
            raise DeliveryRetryConflict(UNPROTECTED_MESSAGE)
        sibling = _existing_child(conn, original, policy)
        if sibling is not None:
            raise DeliveryRetryConflict(f"Delivery was already retried as {sibling}")
        # The old turn's compaction barrier is execution state, not a caller
        # instruction. enqueue stamps the new delivery's current barrier.
        retry_metadata = {key: value for key, value in metadata.items()
                          if key not in _EXECUTION_METADATA}
        if isinstance(retry_metadata.get("ordinary_chat"), dict):
            # The digest/assistant flags describe the original request only.
            retry_metadata["ordinary_chat"] = {
                key: value for key, value in retry_metadata["ordinary_chat"].items()
                if key not in {"digest", "assistant_supplied"}
            }
        retry_metadata[policy.marker] = original.id
        original_author = _original_author_of(original)
        if original_author is not None:
            retry_metadata[RETRY_ORIGINAL_AUTHOR] = original_author.to_dict()
        message, retry_payload = policy.build(original, dict(payload))
        return store.enqueue(
            sender_bot_id=original.sender_bot_id,
            target_bot_id=original.target_bot_id,
            message=message,
            payload=retry_payload,
            author=policy.author or original.author,
            idempotency_key=policy.key(original.id),
            project_id=original.project_id,
            task_id=original.task_id,
            message_kind=original.message_kind,
            metadata=retry_metadata,
            max_attempts=original.max_attempts,
            session_policy=original.session_policy,
            connection=conn,
            producer=RETRY_PRODUCER,
            on_gate=policy.on_gate,
            sender_turn_id=original.sender_turn_id,
        )


def retry_failed_delivery(
    store: InterBotDeliveryStore, delivery_id: str,
) -> tuple[DeliveryRecord, bool] | None:
    """Manual Retry of one failed bot callback (replays the original message).

    Returns None for missing/hidden delivery IDs and raises for unsafe states.
    """
    return _retry(store, delivery_id, MANUAL_RETRY)


def started_then_torn_down(conn, delivery_id: str, turn: Any) -> bool:
    """TASK-2480 §4.4: a START that reported STARTED and ended unfinished, no Stop.

    Its outcome is UNCERTAIN, so it gets the same one noted resend as a host
    shutdown. Only rows with recorded STARTED evidence qualify; legacy rows
    and turns that never started are unchanged.
    """
    view = _RowView(turn)
    if view.status not in ("aborted", "error") or view.ended_at is None:
        return False
    raw = view.request_json
    try:
        request = json.loads(raw) if isinstance(raw, str) and raw else raw
    except (TypeError, ValueError):
        return False
    if isinstance(request, Mapping) and request.get("abort_request"):
        return False  # a user Stop is never resent
    return conn.execute(sa_text("""
        SELECT 1 FROM delivery_events WHERE delivery_id=:id AND kind='STARTED' LIMIT 1
    """), {"id": delivery_id}).first() is not None


def never_reached_bridge(turn: Any) -> bool:
    """TASK-3736: terminal recovery ended this turn and no run was ever published.

    A protocol turn commits its bridge request id before the command is sent
    and refuses to send without it, so a missing id proves nothing ran. With an
    id, only the turn's own "unsent" record does (it changes to "sending"
    before publication): a missing run stream may just have expired or been
    evicted, and older turns have no record. Only recovery's own ending
    counts: a setup error that would recur is not resent.
    """
    view = _RowView(turn)
    return (str(view.error_text or "").startswith(INCOMPLETE_RECOVERY_PREFIX)
            and bridge_command_never_sent(view))


def bridge_command_never_sent(view: Any, *, require_start_record: bool = False) -> bool:
    """A failed protocol turn whose own row proves its bridge command never went out.

    ``view`` has ``turn_logs`` attributes. An in-process turn never gets a request
    id; its own write-ahead record says whether it may have run (TASK-3826).
    A turn admitted before that record existed has none. Pass
    ``require_start_record`` unless the caller knows the turn used a bridge.
    """
    if view.status != "error" or view.ended_at is None or view.terminal_protocol_state is None:
        return False
    raw = view.request_json
    try:
        request = json.loads(raw) if isinstance(raw, str) and raw else raw
    except (TypeError, ValueError):
        return False
    request = request if isinstance(request, Mapping) else {}
    if request.get("abort_request"):
        return False
    from .service.turn_termination import BRIDGE_COMMAND_KEY, IN_PROCESS_RUN_KEY

    run = request.get(IN_PROCESS_RUN_KEY)
    if run is not None and run != {"state": "unstarted"}:
        return False
    if view.agent_request_id is None:
        return run is not None or not require_start_record

    return request.get(BRIDGE_COMMAND_KEY) == {"request_id": view.agent_request_id, "state": "unsent"}


def _resend_cause(conn, delivery_id: str, turn_id: str | None) -> bool:
    turn = _turn_row(conn, turn_id)
    return (restart_abort_cause(_RowView(turn)) == HOST_SHUTDOWN
            or never_reached_bridge(turn)
            or started_then_torn_down(conn, delivery_id, turn))


def _killed_by_host_shutdown(conn, original: DeliveryRecord, payload: dict[str, Any]) -> bool:
    # A standalone reset or a /new follow-up must never run a second time.
    if payload.get("inter_bot_reset_only") or payload.get("inter_bot_typed_follow_up"):
        return False
    # TASK-2817: an in-process chat turn that may have run tools is never
    # resent automatically (no bridge dedupe); a user's manual retry still is.
    if is_native_turn(original.metadata):
        return False
    return _resend_cause(conn, original.id, original.turn_id)


class _RowView:
    """Attribute view over a turn_logs mapping for :func:`restart_abort_cause`."""

    def __init__(self, row: Mapping[str, Any] | None):
        self._row = row or {}

    def __getattr__(self, name: str) -> Any:
        return self._row.get(name)


def restart_retry_delivery(
    store: InterBotDeliveryStore, delivery_id: str, *, connection: Connection | None = None,
) -> tuple[DeliveryRecord, bool] | None:
    """Resume one FAILED delivery whose turn its host killed while shutting down.

    Self-validating and idempotent (key ``restart-retry:<id>``), so both the
    dispatcher and a recovery sweep may call it. Returns None when the
    delivery is missing, hidden from this producer, or was not killed by a host
    shutdown; raises :class:`DeliveryRetryConflict` for unsafe states. Pass
    ``connection`` to commit it with the caller's ``fail_claim``.
    """
    return _retry(store, delivery_id, RESTART_RETRY, eligible=_killed_by_host_shutdown,
                  connection=connection)


def fail_claim_with_restart_retry(
    store: InterBotDeliveryStore, record: DeliveryRecord, claim_token: str, error: str,
) -> tuple[DeliveryRecord | None, DeliveryRecord | None]:
    """Fail a claimed delivery and, if its host shut down, insert its restart retry.

    The one owner of the order target lock -> FAILED -> child. Both writes
    commit together, so a child never exists without its FAILED original. The
    child insert runs in a SAVEPOINT: if it is refused or errors, the FAILED
    write still commits and the delivery stays visibly failed. For a turn its
    host shut down, and only then, the outcome (``retried``/``refused``/
    ``error``) is written to the FAILED row's :data:`RESTART_RETRY_OUTCOME`
    in the same transaction, so "why didn't this come back?" is answerable
    from the database. Any other failure (a user Stop, a plain abort) never
    gets an outcome: there was no restart to retry. Returns
    ``(failed, child)``; ``failed`` is None when the claim was lost.
    """
    if store.engine is None:
        raise RuntimeError("Inter-bot delivery database unavailable")
    from .service.turn_admission import lock_target

    with store.engine.begin() as conn:
        lock_target(conn, record.target_bot_id)
        if conn.dialect.name == "postgresql":
            from .inter_bot_batch import hold
            hold(conn, record.id)
        failed = store.fail_claim(record.id, claim_token, error, connection=conn)
        if failed is None:
            return None, None
        stamped, child = _restart_retry_failed(store, conn, record.id, record.turn_id)
        if stamped is not None:
            failed = stamped
    return failed, child


def _restart_retry_failed(
    store: InterBotDeliveryStore, conn: Connection, delivery_id: str, turn_id: str | None,
    *, propagate_errors: bool = False,
) -> tuple[DeliveryRecord | None, DeliveryRecord | None]:
    """Insert the restart retry of a just-FAILED delivery and stamp its outcome.

    Runs in the caller's transaction, under the target lock it already holds.
    Returns ``(stamped, child)``: the FAILED row re-read after its
    :data:`RESTART_RETRY_OUTCOME` stamp (None when its turn wasn't killed by a
    host shutdown, so nothing was stamped) and the child, if one was inserted.
    """
    stamped = None
    child, outcome, shutdown = None, None, False
    from .inter_bot_delivery_steer_fence import has_conflict
    current = conn.execute(sa_text(
        "SELECT * FROM inter_bot_deliveries WHERE id=:id"
    ), {"id": delivery_id}).mappings().first()
    if current is not None and has_conflict(current):
        # TASK-2480: an evidence conflict is visible UNKNOWN, never auto-resent.
        return None, None
    try:
        # Every read and write that can fail stays inside the SAVEPOINT,
        # so the outer transaction (the FAILED write) is always usable.
        # Whether the host killed this turn is decided first, from the
        # turn row: a refusal from ``_retry`` (e.g. a session reset) says
        # nothing about why the turn ended (review 1231B DESIGN r2 C1).
        with conn.begin_nested():
            shutdown = _resend_cause(conn, delivery_id, turn_id)
            result = (restart_retry_delivery(store, delivery_id, connection=conn)
                      if shutdown else None)
        if result is not None:
            child = result[0]
            outcome = {"outcome": "retried", "child_delivery_id": child.id}
        elif shutdown:
            outcome = {"outcome": "refused", "reason": (
                "not eligible: a session reset or /new, schedule, maintenance, "
                "context maintenance, or already a restart retry")}
    except DeliveryRetryConflict as conflict:
        logger.info("delivery %s not restart-retried: %s", delivery_id, conflict)
        if shutdown:
            outcome = {"outcome": "refused", "reason": str(conflict)}
    except Exception as exc:
        if propagate_errors:
            # Recovery keeps its pending marker and retries on a later sweep.
            raise
        logger.exception("restart retry of delivery %s failed; it stays FAILED", delivery_id)
        if shutdown:
            outcome = {"outcome": "error", "reason": str(exc) or exc.__class__.__name__}
    if outcome is not None:
        row = conn.execute(sa_text("""
            UPDATE inter_bot_deliveries
            SET metadata_json = COALESCE(metadata_json, '{}'::jsonb)
                || jsonb_build_object(CAST(:key AS text), CAST(:outcome AS jsonb))
            WHERE id=:id RETURNING *
        """), {"id": delivery_id, "key": RESTART_RETRY_OUTCOME,
              "outcome": json.dumps(outcome)}).mappings().first()
        if row is not None:
            stamped = DeliveryRecord.from_mapping(row)
    if conn.dialect.name == "postgresql":
        from .inter_bot_batch import settle_retry
        child = settle_retry(conn, delivery_id, shutdown=shutdown, child=child)
        stamped = _stamp_uncertain_outcome(conn, delivery_id, child) or stamped
    return stamped, child


def _stamp_uncertain_outcome(conn: Connection, delivery_id: str, child: DeliveryRecord | None
                             ) -> DeliveryRecord | None:
    """TASK-2480: a started-then-failed START is a noted resend or a visible UNKNOWN."""
    if child is not None:
        conn.execute(sa_text(
            "UPDATE inter_bot_deliveries SET resent_from_id=:orig WHERE id=:id AND resent_from_id IS NULL"
        ), {"orig": delivery_id, "id": child.id})
        row = conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET outcome='resent'
            WHERE id=:id AND outcome='unknown' RETURNING *
        """), {"id": delivery_id}).mappings().first()
    else:
        row = conn.execute(sa_text("""
            UPDATE inter_bot_deliveries
            SET last_error='outcome_unknown: ' || COALESCE(last_error, 'run ended unfinished')
            WHERE id=:id AND outcome='unknown' AND COALESCE(last_error, '') NOT LIKE 'outcome_unknown: %'
            RETURNING *
        """), {"id": delivery_id}).mappings().first()
    return DeliveryRecord.from_mapping(row) if row else None


_PENDING_BATCH = 50
_DEFER_UNTIL = "restart_retry_deferred_until"
_DEFER_COUNT = "restart_retry_deferrals"


def _defer_restart_retry(store: InterBotDeliveryStore, delivery_id: str) -> None:
    """Back off a row whose restart retry raised: 30 s doubling, capped at 1 h."""
    try:
        with store.engine.begin() as conn:
            conn.execute(sa_text(f"""
                UPDATE inter_bot_deliveries SET metadata_json = metadata_json
                    || jsonb_build_object(
                        '{_DEFER_COUNT}', COALESCE((metadata_json->>'{_DEFER_COUNT}')::int, 0) + 1,
                        '{_DEFER_UNTIL}', to_jsonb(now() + LEAST(
                            interval '30 seconds' * power(2, LEAST(COALESCE((metadata_json->>'{_DEFER_COUNT}')::int, 0), 7)),
                            interval '1 hour')))
                WHERE id=:id
            """), {"id": delivery_id})
    except Exception:
        logger.exception("could not record restart-retry backoff for delivery %s", delivery_id)


def restart_retry_recovered(store: InterBotDeliveryStore) -> list[DeliveryRecord]:
    """Restart-retry deliveries lease recovery FAILED after their turn ended (TASK-1258).

    A lease expires when the app restarted along with the bridge host, so this
    is the whole-stack restart case the live dispatcher's aborted branch never
    sees. ``recover_expired`` marks each such row :data:`RESTART_RETRY_PENDING`
    in the commit that FAILs it; this pass decides each one and clears the
    marker in the same transaction. A crash, or a DB error on one row, leaves
    the marker for the next sweep; the deterministic restart key keeps a
    repeat from inserting a second child.

    Each delivery gets its own transaction in the admission lock order
    (target lock, then rows): ``recover_expired`` holds delivery row locks
    without the target lock, so retrying inside it would invert that order.
    Returns the inserted children.
    """
    from .service.turn_admission import lock_target

    if store.engine is None:
        return []
    with store.engine.connect() as conn:
        pending = conn.execute(sa_text(f"""
            SELECT id, target_bot_id, turn_id FROM inter_bot_deliveries
            WHERE status='FAILED' AND metadata_json->>'{RESTART_RETRY_PENDING}'='true'
              AND COALESCE((metadata_json->>'{_DEFER_UNTIL}')::timestamptz, '-infinity') <= now()
            ORDER BY updated_at, ordinal LIMIT {_PENDING_BATCH}
        """)).mappings().all()
    children = []
    for row in pending:
        try:
            with store.engine.begin() as conn:
                lock_target(conn, row["target_bot_id"])
                status = conn.execute(sa_text(
                    "SELECT status FROM inter_bot_deliveries WHERE id=:id FOR UPDATE"
                ), {"id": row["id"]}).scalar_one_or_none()
                child = None
                if status == FAILED:
                    _, child = _restart_retry_failed(
                        store, conn, row["id"], row["turn_id"], propagate_errors=True)
                conn.execute(sa_text(
                    "UPDATE inter_bot_deliveries SET metadata_json = metadata_json - CAST(:key AS text)"
                    " WHERE id=:id"
                ), {"id": row["id"], "key": RESTART_RETRY_PENDING})
        except Exception:
            logger.exception("restart retry of recovered delivery %s deferred with backoff", row["id"])
            _defer_restart_retry(store, row["id"])
            continue
        if child is not None:
            children.append(child)
    return children


def verified_retry_child(store: Any, original: DeliveryRecord) -> DeliveryRecord | None:
    """The one retry child (manual or restart) of ``original``, or None.

    Readers that follow a FAILED original to its retry (answer route, ordinary
    chat receipts) use this single rule: deterministic key, matching marker,
    same sender/target, and server-stamped retry provenance.
    """
    for policy in (MANUAL_RETRY, RESTART_RETRY):
        rows = store.list(
            sender_bot_id=original.sender_bot_id, target_bot_id=original.target_bot_id,
            idempotency_key=policy.key(original.id), limit=1,
        )
        child = rows[0] if rows else None
        if (child is not None
                and child.metadata.get(policy.marker) == original.id
                and child.metadata.get("_request_identity_producer") == RETRY_PRODUCER):
            return child
    return None
