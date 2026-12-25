"""The two entry points onto the store: a bot's trusted turn and the user's REST path.

Both run every operation through one :class:`WorkingMemoryPolicy` (design 7).
A bot's identity comes only from its signed turn capability; the owner path
names the namespace explicitly. A private bot uses its own namespace like any
bot (TASK-2985); the bot path re-checks opt-in under the namespace lock.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..task_turn_context import TaskTurnContext
from .contracts import TaskServiceUnreachable, WorkingMemoryError, normalize_create
from .policy import WorkingMemoryPolicy
from .store import Actor, WorkingMemoryStore
from .task_links import TaskCatalog

logger = logging.getLogger(__name__)

# How old a prompt's linked-task details may be (seconds).
PROMPT_REFRESH_AGE = 60.0
# When each (bot, user) was last refreshed, on the monotonic clock.
_refreshed: dict[tuple[str, str], float] = {}
_refresh_locks: dict[tuple[str, str], threading.Lock] = {}


class WorkingMemoryService:
    def __init__(self, engine, catalog: TaskCatalog | None = None) -> None:
        self.store = WorkingMemoryStore(engine)
        self.policy = WorkingMemoryPolicy(engine)
        self.catalog = catalog or TaskCatalog()

    # -- bot, through the trusted turn capability (6.1) ----------------------

    def _bot_gate(self, context: TaskTurnContext):
        return lambda conn: self.policy.require_tools(context.bot_id, conn)

    @staticmethod
    def _bot_actor(context: TaskTurnContext) -> Actor:
        return Actor("bot", context.bot_id.strip().lower(), context.session_id, context.turn_id)

    def bot_list(self, context: TaskTurnContext, *, include_archived: bool = False) -> dict[str, Any]:
        gate = self._bot_gate(context)
        self.policy.require_tools(context.bot_id)  # before any namespace read
        self.reconcile(context.bot_id, context.user_id)
        return self.store.list_items(
            context.bot_id, context.user_id, include_archived=include_archived, authorize=gate,
        )

    def reconcile(self, bot_id: str, user_id: str, *, max_age: float = 0) -> None:
        """Bounded lazy task refresh; failure leaves the last verified snapshot unchanged.

        A refresh, or an attempt at one, less than ``max_age`` seconds ago is recent enough.
        One runs at a time per (bot, user): a prompt that asks while the turn's
        early refresh is still running waits for its result (TASK-4250).
        """
        key = (bot_id, user_id)
        with _refresh_locks.setdefault(key, threading.Lock()):
            now = time.monotonic()
            if key in _refreshed and now - _refreshed[key] < max_age:
                return
            if not self.policy.describe(bot_id).tools_allowed:
                return
            _refreshed[key] = now
            self._refresh_links(bot_id, user_id)

    def _refresh_links(self, bot_id: str, user_id: str) -> None:

        def gate(conn):
            return self.policy.require_tools(bot_id, conn)
        try:
            try:
                self.store.prepare_links(bot_id, user_id, self.catalog.get, authorize=gate)
            except TaskServiceUnreachable:
                raise
            except Exception as exc:
                # Migration/admission can remain fenced while independently
                # verified canonical links still need their normal CAS refresh.
                logger.warning("task link migration pending: %s", exc)
            snapshot = self.store.render_snapshot(bot_id, user_id)
            links = [r for r in snapshot["items"] if r["kind"] == "initiative_link"]
            ready = [row for row in links[:20] if row["canonical_task_id"]]
            # The bounded fetches run off the namespace/session locks; a slow
            # BawtHub cannot serially stall twenty task lookups on each turn.
            with ThreadPoolExecutor(max_workers=5) as pool:
                fetches = [(row, pool.submit(self.catalog.get, row["canonical_task_id"])) for row in ready]
                for row, future in fetches:
                    try:
                        info = future.result()
                        self.store.refresh_task(bot_id, user_id, row["id"], info,
                                                expected_revision=row["revision"], authorize=gate)
                    except TaskServiceUnreachable:  # the rest would only wait out the same timeout
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise
                    except Exception as exc:  # fail unchanged for one unreachable task
                        logger.warning("task link %s reconciliation skipped: %s", row["id"], exc)
        except Exception as exc:
            logger.warning("task links reconciliation unavailable: %s", exc)

    def link_associated(self, context: TaskTurnContext, task_id: str) -> dict[str, Any]:
        """Best-effort *after* a signed, successful BawtHub association."""
        return _through_session_sink(context, lambda: self._link_associated(context, task_id))

    def _link_associated(self, context: TaskTurnContext, task_id: str) -> dict[str, Any]:
        gate = self._bot_gate(context)
        self.policy.require_tools(context.bot_id)  # private/off before task or namespace reads
        info = self.catalog.get(task_id)
        if info.id != task_id:
            raise WorkingMemoryError("task_unavailable", "associated task identity changed")
        self.store.prepare_links(context.bot_id, context.user_id, self.catalog.get, authorize=gate)
        if info.status in ("COMPLETED", "CANCELLED") or (
                info.assignee is not None and info.assignee.lower() != context.bot_id.lower()):
            return {"state": "task_not_active", "taskId": task_id}
        return self.store.create(
            context.bot_id, context.user_id,
            {"kind": "initiative_link", "objective": info.title[:160],
             "initiative_task_id": info.id, "status": "active"},
            idempotency_key=str(uuid.uuid4()), actor=Actor("bot", context.bot_id.lower()),
            authorize=gate, task=info, auto=True,
        )

    def bot_create(self, context: TaskTurnContext, fields: Mapping[str, Any], idempotency_key: Any) -> dict[str, Any]:
        return _through_session_sink(context, lambda: self._bot_create(context, fields, idempotency_key))

    def _bot_create(self, context: TaskTurnContext, fields: Mapping[str, Any], idempotency_key: Any) -> dict[str, Any]:
        gate = self._bot_gate(context)
        payload = normalize_create(fields)
        if payload["kind"] != "initiative_link":
            return self.store.create(context.bot_id, context.user_id, fields,
                                     idempotency_key=idempotency_key,
                                     actor=self._bot_actor(context), authorize=gate)
        self.policy.require_tools(context.bot_id)  # before task or namespace reads
        prior = self.store.replay_legacy_link(context.bot_id, context.user_id, fields,
                                              idempotency_key=idempotency_key, authorize=gate)
        if prior is not None:
            return prior
        info = self.catalog.get(payload["initiative_task_id"])
        self.store.prepare_links(context.bot_id, context.user_id, self.catalog.get, authorize=gate)
        return self.store.create(
            context.bot_id, context.user_id,
            fields, idempotency_key=idempotency_key,
            actor=self._bot_actor(context), authorize=gate, task=info,
        )

    def bot_update(self, context: TaskTurnContext, item_id: Any, expected_revision: Any,
                   changes: Mapping[str, Any]) -> dict[str, Any]:
        return _through_session_sink(
            context, lambda: self._bot_update(context, item_id, expected_revision, changes))

    def _bot_update(self, context: TaskTurnContext, item_id: Any, expected_revision: Any,
                    changes: Mapping[str, Any]) -> dict[str, Any]:
        gate = self._bot_gate(context)
        return self.store.update(
            context.bot_id, context.user_id, item_id, expected_revision=expected_revision,
            changes=changes, actor=self._bot_actor(context), authorize=gate,
        )

    # -- owner, over REST (6.2) -----------------------------------------------
    # Disabled bots stay readable and editable so the user can clean up (7).

    def owner_list(self, bot_id: str, user_id: str) -> dict[str, Any]:
        return self.mark_in_prompt(
            self.store.list_items(bot_id, user_id, include_archived=True, include_removed=True), bot_id, user_id)

    def peer_list(self, context: TaskTurnContext, bot_id: str, *, include_archived: bool = False) -> dict[str, Any]:
        """Read-only view of another bot's items for this user (TASK-3703); private bots are refused."""
        from .policy import is_protected

        if is_protected(bot_id, self.store.engine):
            raise WorkingMemoryError("protected_bot", "this working memory belongs to a private bot")
        return self.mark_in_prompt(
            self.store.list_items(bot_id, context.user_id, include_archived=include_archived), bot_id, context.user_id)

    def mark_in_prompt(self, listing: dict[str, Any], bot_id: str, user_id: str) -> dict[str, Any]:
        """Add ``in_prompt`` to each item: how the bot's prompt section shows it (shown/omitted/no)."""
        from .render import prompt_placement

        try:
            open_items = self.store.render_snapshot(bot_id, user_id)["items"]
        except WorkingMemoryError:
            return listing
        placed = {item["id"]: where for item, where in zip(open_items, prompt_placement(open_items))}
        items = [{**item, "in_prompt": placed.get(item.get("id"), "no")} if isinstance(item, dict) else item
                 for item in listing.get("items", [])]
        return {**listing, "items": items}

    def owner_update(self, bot_id: str, user_id: str, item_id: Any, expected_revision: Any,
                     changes: Mapping[str, Any]) -> dict[str, Any]:
        return self.store.update(
            bot_id, user_id, item_id, expected_revision=expected_revision, changes=changes,
            actor=Actor("user", str(user_id).strip()),
        )

    def owner_delete(self, bot_id: str, user_id: str, item_id: Any, *, hard: bool) -> dict[str, Any]:
        # Owner cleanup must work after opt-out. Resolve only this item's
        # legacy reference off-lock; never require the bot's tools gate or
        # migrate unrelated items before allowing its removal.
        ref = self.store.legacy_task_ref(bot_id, user_id, item_id)
        task = None
        if ref:
            try:
                task = self.catalog.get(ref)
            except WorkingMemoryError as exc:
                if exc.code not in ("task_unavailable", "invalid_request"):
                    raise
                # An unidentifiable hard purge leaves an unaudited purge row,
                # fencing future link creation in this namespace.
        return self.store.delete(bot_id, user_id, item_id, hard=hard,
                                 actor=Actor("user", str(user_id).strip()), legacy_task=task)


__all__ = ["WorkingMemoryService"]


#: What a bot's working-memory write returns in a private session (TASK-3002).
NOT_SAVED_PRIVATE = {"state": "not_saved", "message": "not saved: private session"}


def _through_session_sink(context: TaskTurnContext, write) -> dict[str, Any]:
    """Run a bot's working-memory write through its turn's session sink: a
    private session keeps nothing, so the write is a no-op."""
    from ..sessions.persistence import persistence_for_session

    session_id = None if getattr(context, "identity_only", False) else context.session_id
    sink = persistence_for_session(session_id)
    if sink.private:
        return dict(NOT_SAVED_PRIVATE)
    return sink.record(write)
