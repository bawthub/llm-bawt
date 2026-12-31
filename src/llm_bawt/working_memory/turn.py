"""Working memory on one started stream turn (docs/WORKING_MEMORY.md 8.1, 9.1-9.3).

``turn_stream_worker`` makes three calls, in order:

1. :meth:`WorkingMemoryTurn.begin` before ``prepare_messages_for_query``:
   renders the section onto the (cached, per-turn) ``llm_bawt`` instance,
   always fresh, so a stale render never leaks into another turn.
2. :attr:`WorkingMemoryTurn.sections` into ``apply_session_pin``, so the pin
   pointer records this render's content-free metadata.
3. :meth:`WorkingMemoryTurn.after_pin` once the pin transaction committed and
   before the command is published: folds the unverified floor and appends
   the notice to the outbound user message when it fires.

Every step is exception-safe and policy-gated. A bot that isn't opted in (the
default) gets no section, no note, no notice and no
write, so its prompt is byte-identical with the feature deployed.
"""
from __future__ import annotations

import copy
import logging
from typing import Any

from agent_bridge.maintenance import is_clear_command, is_compact_command, is_new_command

from . import metrics
from .notice import prepare_notice
from .prompts import scheduled_note_text
from .render import SECTION_NAME, SectionRender, render_section
from .session_state import SUPPRESSED

logger = logging.getLogger(__name__)

SCHEDULER_SENDER_PREFIX = "scheduler:"
#: Delivery kinds sent by service.first_run and service.jobs.topic_reports.
FOR_THE_PERSON = frozenset({"FIRST_HELLO", "TOPIC_REPORT"})


def is_maintenance_command(prompt: str | None) -> bool:
    """``/compact``, ``/new`` or ``/clear`` as the leading token, with or without arguments (9.1)."""
    return is_compact_command(prompt) or is_new_command(prompt) or is_clear_command(prompt)


def _delivery(service: Any, request: Any) -> Any:
    """The claim-validated delivery behind this turn: False without one, None when it can't be read."""
    delivery_id = getattr(request, "inter_bot_delivery_id", None)
    if not delivery_id:
        return False
    try:
        return service.dispatcher.store.get(delivery_id)
    except Exception as error:
        logger.warning("working memory: delivery %s unreadable: %s", delivery_id, error)
        return None


def _from_scheduler(record: Any) -> bool:
    return str(getattr(record, "sender_bot_id", "") or "").startswith(SCHEDULER_SENDER_PREFIX)


def scheduler_turn(service: Any, request: Any) -> bool | None:
    """Whether the claim-validated delivery behind this turn came from the scheduler.

    Identity comes from the delivery record the dispatcher validated, never
    from an author label or ``message_kind`` (9.1). None means "can't tell";
    the caller then treats the turn as ineligible for a notice.
    """
    record = _delivery(service, request)
    return record if record is None or record is False else _from_scheduler(record)


def takes_cards(service: Any, request: Any) -> bool:
    """Whether this turn gets the bot's card list: not a scheduled run, nor a first hello or report.

    BawtHub writes those two for the person to read. A small model read the
    card list out in place of its hello (TASK-5094).
    """
    record = _delivery(service, request)
    if record is None or record is False:
        return record is False
    return not _from_scheduler(record) and getattr(record, "message_kind", None) not in FOR_THE_PERSON


def _session_id(ctx: Any) -> str:
    return str((ctx.thread_binding or {}).get("thread_session_id") or "").strip()


def _pins(llm_bawt: Any) -> bool:
    return bool(getattr(getattr(llm_bawt.client, "_backend", None), "pins_system_prompt", False))


def preview_section(engine: Any, llm_bawt: Any, *, bot_id: str, user_id: str) -> dict | None:
    """The section a fresh session for this bot and user would get (TASK-2892).

    Same gates and render as :meth:`WorkingMemoryTurn.begin` for a new
    session (no session id, so every item reads as from another session):
    a backend that doesn't pin, or a bot the policy excludes, gets None.
    Returns ``{"state", "items", "tokens", "text"}``.
    """
    try:
        if not _pins(llm_bawt):
            return None
        render = render_section(engine, bot_id=bot_id, user_id=user_id, session_id=None)
    except Exception:
        logger.warning("working memory preview skipped for %s", bot_id, exc_info=True)
        return None
    facts = render.facts() if render is not None else None
    return {**facts, "text": render.text} if facts else None


class WorkingMemoryTurn:
    """One turn's working-memory state between prompt assembly and publish."""

    def __init__(self, ctx: Any, render: SectionRender | None = None, *, scheduler: bool | None = False):
        self.ctx = ctx
        self.render = render
        self.scheduler = scheduler

    @classmethod
    def begin(cls, ctx: Any) -> WorkingMemoryTurn:
        """Render this turn's section and set it on ``ctx.llm_bawt`` (None when none applies)."""
        llm_bawt = ctx.llm_bawt
        llm_bawt._working_memory_section = None
        llm_bawt._working_memory_facts = None
        # A bare reset renders too: its stored render is what the next cold
        # turn pins (TASK-1750), so skipping it drops the section (TASK-2857).
        if not ctx.is_agent_backend:
            # Chat bots get their list in the gap note and the guidance
            # section (TASK-2987), not a per-turn section (TASK-3001 cache).
            return cls(ctx)
        session_id = _session_id(ctx)
        try:
            if not session_id or not _pins(llm_bawt):
                return cls(ctx)
            render = render_section(
                ctx.svc._turn_log_store.engine, bot_id=ctx.bot_id, user_id=ctx.user_id,
                session_id=session_id,
            )
        except Exception:
            # render_section is already failure-safe; this guards the lookups around it.
            logger.warning("working memory section skipped for %s", ctx.bot_id, exc_info=True)
            return cls(ctx)
        if render is None:
            return cls(ctx)
        llm_bawt._working_memory_section = render.text
        llm_bawt._working_memory_facts = render.facts()
        return cls(ctx, render, scheduler=scheduler_turn(ctx.svc, ctx.request))

    @property
    def active(self) -> bool:
        return self.render is not None

    @property
    def sections(self) -> dict[str, dict] | None:
        """``apply_session_pin``'s ``sections`` argument, or None when the bot is excluded."""
        return {SECTION_NAME: dict(self.render.meta)} if self.render is not None else None

    def extend_suffix(self, suffix: str | None) -> str | None:
        """Add the scheduled-automation note to a scheduler turn's outbound suffix (5.4).

        Only when the policy renders a section and the session isn't
        suppressed; never on a maintenance command, whose bare text any
        trailing note would break.
        """
        if (self.render is None or self.render.state == SUPPRESSED or self.scheduler is not True
                or is_maintenance_command(self.ctx.user_prompt)):
            return suffix
        note = scheduled_note_text(self.ctx.bot_id)
        return "\n\n".join(part for part in (suffix, note) if part) or None

    def after_pin(self, messages: list, decision: Any) -> list:
        """Fold the floor and append the notice when it fires; returns the messages to send."""
        if self.render is None or self.ctx.bridge_reset_action == "reset_only":
            return messages  # a bare reset never reaches a model: no pin, no notice
        if decision is None:
            metrics.record_no_pin_decision(self.ctx.bot_id)
            return messages
        notice = prepare_notice(
            self.ctx.svc._turn_log_store.engine,
            bot_id=self.ctx.bot_id, user_id=self.ctx.user_id, session_id=_session_id(self.ctx),
            decision=decision,
            eligible=self.scheduler is False and not is_maintenance_command(self.ctx.user_prompt),
        )
        return append_to_last_user(messages, notice) if notice else messages


def append_to_last_user(messages: list, text: str) -> list:
    """A copy of ``messages`` whose last user message ends with ``text``.

    The message is copied, not mutated: the original may be the one history
    persistence holds, and the notice is outbound-only (9.3).
    """
    out = list(messages)
    for index in range(len(out) - 1, -1, -1):
        message = out[index]
        if getattr(message, "role", None) == "user" and isinstance(message.content, str):
            patched = copy.copy(message)
            patched.content = f"{message.content}\n\n{text}" if message.content else text
            out[index] = patched
            return out
    logger.warning("working memory notice had no user message to ride; dropped")
    return messages


__all__ = [
    "SCHEDULER_SENDER_PREFIX", "WorkingMemoryTurn", "append_to_last_user", "is_maintenance_command",
    "scheduler_turn",
]
