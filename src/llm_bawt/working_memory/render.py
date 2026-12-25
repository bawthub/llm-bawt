"""The working-memory system-prompt section (docs/WORKING_MEMORY.md 8.1, 12).

``render_section`` produces this turn's section text and its content-free
metadata ``{"v": 1, "version", "state"}``. The metadata goes onto TASK-1318's
pin pointer as ``sections.working_memory``; the notice (9.2) reads it back.

Items are JSON data, one line each, so item text can't pass as instructions
or break the layout. Each line is a summary (TASK-3704): objective, a capped
next step and ``more`` naming the detail left out with its size, all within
``CHAR_BUDGET``; whatever doesn't fit is counted as omitted. The bytes are a function of (items, policy, mode,
render-time age bucket) only, so two renders with no change in between match.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..utils.token_estimate import estimate_tokens
from . import metrics
from .policy import WorkingMemoryPolicy
from .prompts import section_empty_text, section_text, section_unavailable_text
from .session_state import SUPPRESSED, session_mode
from .store import WorkingMemoryStore
from ..prompts.text import prompt_text

logger = logging.getLogger(__name__)

SECTION_NAME = "working_memory"
META_VERSION = 1
OK, EMPTY, UNAVAILABLE = "ok", "empty", "unavailable"
STATES = (OK, EMPTY, UNAVAILABLE, SUPPRESSED)
CHAR_BUDGET = 3000  # about 750 tokens; lines are summaries (TASK-3704)
NEXT_ACTION_CAP = 120

_AGE_BUCKETS = ((3600, "<1h"), (86400, "<1d"), (7 * 86400, "<7d"))


@dataclass(frozen=True)
class SectionRender:
    """One render: the prompt text (None when nothing renders) and its pin metadata."""

    text: str | None
    version: int | None
    state: str
    items: int = field(default=0, compare=False)  # items in the list, rendered or counted as omitted
    meta: dict[str, Any] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "meta", {"v": META_VERSION, "version": self.version, "state": self.state})

    def facts(self) -> dict[str, Any] | None:
        """``{"state", "items", "tokens"}`` for this exact text, or None when nothing renders.

        The /new receipt and the context preview quote these, so they describe
        the bytes the turn injects rather than a separate count (TASK-2892).
        """
        if self.text is None:
            return None
        return {"state": self.state, "items": self.items, "tokens": estimate_tokens(self.text)}


def age_bucket(updated_at: str | None, now: datetime) -> str:
    try:
        then = datetime.fromisoformat(str(updated_at))
    except (TypeError, ValueError):
        return "unknown"
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    seconds = (now - then).total_seconds()
    for limit, label in _AGE_BUCKETS:
        if seconds < limit:
            return label
    return ">=7d"


def _line(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def _common(item: dict[str, Any], session_id: str | None, now: datetime) -> dict[str, Any]:
    out: dict[str, Any] = {"age": age_bucket(item.get("updated_at"), now)}
    if item.get("last_session_id") != session_id:
        out["other_session"] = True
    return out


def task_pointer(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "initiative_task_id": item.get("canonical_task_id") or item.get("initiative_task_id"),
        "task_short_id": item.get("task_short_id"),
        "task_title": item.get("task_title"),
        "task_status": item.get("task_status"),
    }


def summary_line(item: dict[str, Any], session_id: str | None, now: datetime) -> str:
    """One short line per item (TASK-3704): the objective and a capped next step.

    Long detail never enters the prompt. ``more`` names each field left out
    (or cut) with its size, chars for text and a count for lists, so the bot
    knows to fetch the item with ``working_memory_list(item_id=...)``.
    """
    value: dict[str, Any] = {
        "id": item["id"], "revision": item["revision"], "status": item["status"],
        "objective": item["objective"],
    }
    if item.get("kind") == "initiative_link":
        value.update(task_pointer(item))
    if item.get("priority") is not None:
        value["priority"] = item["priority"]
    more: dict[str, int] = {}
    step = item.get("next_action")
    if step:
        if len(step) > NEXT_ACTION_CAP:
            value["next_action"] = step[:NEXT_ACTION_CAP - 1] + "\u2026"
            more["next_action"] = len(step)
        else:
            value["next_action"] = step
    if item.get("checkpoint"):
        more["checkpoint"] = len(item["checkpoint"])
    for key in ("blockers", "refs"):
        if item.get(key):
            more[key] = len(item[key])
    if more:
        value["more"] = more
    value.update(_common(item, session_id, now))
    return _line(value)


def render_items(items: list[dict[str, Any]], session_id: str | None, now: datetime) -> str:
    """Item lines in store order (active, blocked, planned; by priority), within budget."""
    return _place(items, session_id, now)[0]


def prompt_placement(items: list[dict[str, Any]], now: datetime | None = None) -> list[str]:
    """Per open item, in store order: ``shown`` or ``omitted`` in the prompt section (TASK-3703)."""
    return _place(items, None, now or datetime.now(timezone.utc))[1]


def _place(items: list[dict[str, Any]], session_id: str | None, now: datetime) -> tuple[str, list[str]]:
    lines: list[str] = []
    placement: list[str] = []
    used = 0
    omitted = 0
    for index, item in enumerate(items):
        if omitted:
            omitted += 1
            placement.append("omitted")
            continue
        line = summary_line(item, session_id, now)
        remaining = len(items) - index - 1
        # If a later item does not fit, its omission count and separator must.
        reserve = 1 + len(_line({"omitted": remaining})) if remaining else 0
        size = used + len(line) + int(bool(lines))
        if size + reserve <= CHAR_BUDGET:
            lines.append(line)
            used = size
            placement.append("shown")
        else:
            omitted = 1
            placement.append("omitted")
    if omitted:
        lines.append(_line({"omitted": omitted}))
    return "\n".join(lines), placement


def _bot_policy_allows(engine, bot_id: str) -> bool:
    try:
        return WorkingMemoryPolicy(engine).describe(bot_id).tools_allowed
    except Exception:
        # Unreadable policy fails closed: no section, so the prompt stays as before.
        logger.warning("working memory policy read failed for %s; no section", bot_id, exc_info=True)
        return False


def render_section(engine, *, bot_id: str, user_id: str, session_id: str | None,
                   now: datetime | None = None) -> SectionRender | None:
    """This turn's section, or None when the policy excludes the bot (7, 8.1).

    An excluded bot reads no item. A suppressed session renders
    nothing but still reports its state. A storage failure renders the
    unavailable line, never the empty one, with ``version`` None.
    """
    if not _bot_policy_allows(engine, bot_id):  # tags first: private reads no row
        return None
    try:
        if session_mode(engine, session_id) == SUPPRESSED:
            return SectionRender(None, None, SUPPRESSED)
        from .service import PROMPT_REFRESH_AGE, WorkingMemoryService

        WorkingMemoryService(engine).reconcile(bot_id, user_id, max_age=PROMPT_REFRESH_AGE)
        snapshot = WorkingMemoryStore(engine).render_snapshot(bot_id, user_id)
    except Exception as error:  # WorkingMemoryError("unavailable") or a session-row read failure
        metrics.record_render_failure(bot_id)
        logger.warning("working memory render failed for %s: %s", bot_id, error)
        return SectionRender(section_unavailable_text(bot_id), None, UNAVAILABLE)
    version = snapshot["version"]
    if not snapshot["items"]:
        return SectionRender(section_empty_text(bot_id), version, EMPTY)
    lines = render_items(snapshot["items"], session_id, now or datetime.now(timezone.utc))
    return SectionRender(section_text(bot_id, lines), version, OK, len(snapshot["items"]))


def render_gap_list(engine, *, bot_id: str, user_id: str, now: datetime | None = None) -> str:
    """The chat gap note's ``{working_memory}`` value (TASK-2987), or "" when excluded.

    Same policy gate and item lines as :func:`render_section` for a new session.
    """
    if not _bot_policy_allows(engine, bot_id):
        return ""
    try:
        from .service import PROMPT_REFRESH_AGE, WorkingMemoryService

        WorkingMemoryService(engine).reconcile(bot_id, user_id, max_age=PROMPT_REFRESH_AGE)
        snapshot = WorkingMemoryStore(engine).render_snapshot(bot_id, user_id)
    except Exception as error:
        metrics.record_render_failure(bot_id)
        logger.warning("working memory gap list failed for %s: %s", bot_id, error)
        return prompt_text("chat.working_memory_unavailable")
    if not snapshot["items"]:
        return "YOUR WORKING MEMORY: empty."
    lines = render_items(snapshot["items"], None, now or datetime.now(timezone.utc))
    return prompt_text("chat.working_memory_list", variables={"items": lines})


__all__ = [
    "CHAR_BUDGET", "EMPTY", "NEXT_ACTION_CAP", "OK", "SECTION_NAME", "STATES", "UNAVAILABLE", "SectionRender",
    "age_bucket", "render_gap_list", "render_items", "render_section", "summary_line",
]
