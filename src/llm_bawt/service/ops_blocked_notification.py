"""Non-terminal ops warnings through the existing durable delivery outbox."""
from __future__ import annotations

import hashlib
import json

from ..delivery.notice import announcer, send_system_notice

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
        # Keep the key and the text stable across sweeps and restarts.
        error = str(result["error_text"])
        job_id = str(result["job_id"])
        message = (
            "[Ops preflight blocked — not a completion receipt]\n"
            + json.dumps({"job_id": job_id, "operation": result.get("operation"),
                          "state": "queued", "error_text": error}, sort_keys=True)
            + "\n" + blocked_notification_prompt(row.bot_id)
        )
        send_system_notice(
            dispatcher.store, row.bot_id, message,
            key=f"ops-blocked:{row.id}:{job_id}:{hashlib.sha256(error.encode()).hexdigest()}",
            kind="OPS_BLOCKED", user=row.user_id,
            metadata={"approval_request_id": row.id, "ops_job_id": job_id},
            announce=announcer(dispatcher),
        )
