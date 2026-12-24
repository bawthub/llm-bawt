"""Non-terminal ops warnings through the existing durable delivery outbox."""
from __future__ import annotations

import hashlib
import json

from ..bot_identities import SYSTEM_BOT_ID

PROMPT_KEY = "ops.blocked_notification"


def blocked_notification_prompt(bot_id: str) -> str:
    """The target bot's live instructions."""
    from ..prompt_text import prompt_text

    return prompt_text(PROMPT_KEY, bot_id)


class OpsBlockedNotifier:
    """One warning per approved job/error, without consuming its final receipt."""

    def __init__(self, service):
        self.service = service

    def notify(self, row, result: dict) -> None:
        if result.get("state") != "queued" or not result.get("error_text"):
            return
        dispatcher = getattr(self.service, "_inter_bot_dispatcher", None)
        if dispatcher is None:
            raise RuntimeError("Ops blocked notification delivery dispatcher unavailable")
        # Keep the identity and payload stable across sweeps/restarts. Like the
        # cancel notice (TASK-2021), never pin the raw approval-origin session:
        # /new may have archived it, and reopening it strands the warning.
        error = str(result["error_text"])
        job_id = str(result["job_id"])
        message = (
            "[Ops preflight blocked — not a completion receipt]\n"
            + json.dumps({"job_id": job_id, "operation": result.get("operation"),
                          "state": "queued", "error_text": error}, sort_keys=True)
            + "\n" + blocked_notification_prompt(row.bot_id)
        )
        record, duplicate = dispatcher.store.enqueue(
            sender_bot_id=SYSTEM_BOT_ID, target_bot_id=row.bot_id,
            message=message,
            idempotency_key=f"ops-blocked:{row.id}:{job_id}:{hashlib.sha256(error.encode()).hexdigest()}",
            message_kind="OPS_BLOCKED",
            # A system receipt for an already-approved job: held, never refused.
            on_gate="hold",
            metadata={"approval_request_id": row.id, "ops_job_id": job_id},
            payload={
                "bot_id": row.bot_id, "user": row.user_id,
                "session_id": None,
                "messages": [{"role": "user", "content": message}],
                "prefer_steer": False, "reply_mode": "async",
                "augment_memory": False, "stream": True,
            },
        )
        if not duplicate:
            dispatcher.announce_admitted(record)
        else:
            dispatcher.wake(row.bot_id)
