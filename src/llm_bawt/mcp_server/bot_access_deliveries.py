"""Participant-scoped receipt reads; ordinary LAN REST remains operator-owned."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from llm_bawt.bot_access import BotAccessError
from llm_bawt.default_user import default_user_id
from llm_bawt.delivery.store import InterBotDeliveryStore
from llm_bawt.delivery.query import parse_statuses
from llm_bawt.utils.bounded_worker import BRIEF_WAIT_SECONDS, BoundedWorker
from llm_bawt.utils.config import Config
from ..statuses import DELIVERY_PENDING

_WORKER = BoundedWorker(4, "delivery-reads", wait_seconds=BRIEF_WAIT_SECONDS)


class ScopedDeliveryReader:
    def __init__(self, access, store=None):
        self.allowed = frozenset(p.bot_id for p in access.aggregate_scope().partitions)
        self._caller = access.caller
        self._store = store

    @property
    def user_id(self) -> str:
        """The person this call serves; only their deliveries are read (TASK-4018).

        An unsigned caller sends as the default user, so it reads that person's.
        May read the database: use inside the bounded worker.
        """
        return self._caller.user_id if self._caller is not None else default_user_id()

    @property
    def store(self):
        # Construct only inside the bounded worker and sanitized error boundary.
        if self._store is None:
            self._store = InterBotDeliveryStore(Config())
        if self._store.engine is None:
            raise BotAccessError("source_unavailable")
        return self._store

    async def get(self, delivery_id: str) -> dict:
        try:
            record = await _WORKER.run(self._get, delivery_id)
            return record.to_api() if record else {"delivery_id": delivery_id, "error": "not found"}
        except Exception:
            raise BotAccessError("source_unavailable") from None

    def _get(self, delivery_id):
        return self.store.get(delivery_id, allowed_bot_ids=self.allowed, user_id=self.user_id)

    async def list(self, *, bot_id, sender_bot_id, target_bot_id, status, active_only,
                   task_id, since_minutes, include_chat, limit) -> dict:
        if active_only and status:
            return {"error": "Use either active_only or status, not both"}
        try:
            statuses = tuple(DELIVERY_PENDING) if active_only else parse_statuses(status)
        except ValueError as error:
            return {"error": str(error)}
        since = (datetime.now(timezone.utc) - timedelta(minutes=since_minutes)
                 if since_minutes is not None and since_minutes > 0 else None)
        try:
            rows = await _WORKER.run(self._list, dict(
                bot_id=bot_id, sender_bot_id=sender_bot_id, target_bot_id=target_bot_id,
                status=statuses, task_id=task_id, since=since, limit=limit,
                exclude_prompt_origin=True, exclude_user_chat=not include_chat,
                allowed_bot_ids=self.allowed,
            ))
            return {"deliveries": [row.to_compact() for row in rows], "total": len(rows)}
        except Exception:
            raise BotAccessError("source_unavailable") from None

    def _list(self, kwargs):
        return self.store.list(**kwargs, user_id=self.user_id)
