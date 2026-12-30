"""The how-to steps behind the chain-check notices (TASK-4936).

The steps live once, in the agent-system skill's "Card checks" section, and a
notice only names it. A bot whose conversation doesn't hold that exact section
gets it in the notice instead: a chat bot, one with the skill turned off, one
whose harness drops injected skills when it compacts, or a conversation started
before the section last changed.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from sqlalchemy import text

from agent_bridge.skill_sources import AmbientSource

from ..delivery.notice import with_facts
from ..delivery.user import resolve_delivery_user
from ..prompts.text import prompt_text
from ..skills.harness import PERSISTENT, capabilities_for
from . import prompts

logger = logging.getLogger(__name__)

SKILL = "agent-system"
HEADING = "## Card checks"
#: The notices whose text names the section instead of repeating it.
STEPS_IN_SKILL = frozenset({prompts.OWNER_KEY, prompts.REVIEW_KEY, prompts.HANDOFF_RESULT_KEY})

# The exact prompt a conversation runs on is kept with the turn that pinned it
# (service/system_prompt_pin.py).
_CONVERSATION = text("""
    SELECT p.agent_backend,
           position(:steps IN t.request_json::jsonb->'system_prompt_pin'->>'text') > 0 AS holds_steps
    FROM sessions s JOIN bot_profiles p ON p.slug = s.bot_id
    LEFT JOIN turn_logs t ON t.id = s.session_metadata->'system_prompt_pin'->>'turn_id'
    WHERE s.bot_id = :bot AND s.user_id = :user AND s.status = 'active' AND s.ended_at IS NULL
    ORDER BY s.started_at DESC LIMIT 1
""")


def card_check_steps() -> str:
    """The section as the installed skill has it; empty when it has none."""
    body = AmbientSource().read_body(SKILL)
    _, found, rest = ("\n" + body.text if body else "").partition(f"\n{HEADING}\n")
    if not found:
        logger.warning("the installed %s skill has no %r section; notices go out without steps", SKILL, HEADING)
        return ""
    return f"{HEADING}\n{rest.partition(chr(10) + '## ')[0]}".strip()


def holds(store: Any, bot: str, user: str | None, steps: str) -> bool:
    """Whether the conversation the notice will run in already has ``steps`` in its prompt for good."""
    try:
        with store.engine.connect() as conn:
            row = conn.execute(_CONVERSATION, {
                "steps": steps, "bot": bot, "user": resolve_delivery_user(store.config, user, connection=conn)}).first()
        return bool(row and row.holds_steps and capabilities_for(row.agent_backend).injection == PERSISTENT)
    except Exception:  # noqa: BLE001 - unknown: a longer notice beats one without steps
        logger.warning("could not read what %s's conversation holds; sending the steps", bot, exc_info=True)
        return False


def notice_text(store: Any, bot: str, prompt_key: str, facts: Mapping[str, Any], user: str | None = None) -> str:
    """The notice for ``bot``: its one line, the steps if the bot lacks them, then the facts."""
    line = prompt_text(prompt_key, bot)
    if prompt_key in STEPS_IN_SKILL and (steps := card_check_steps()) and not holds(store, bot, user, steps):
        # "<mcp>" is the skills' stand-in for a tool prefix, which a bot without skills never learns.
        line = f"{line}\n\n{steps.replace('<mcp>', '')}\n"
    return with_facts(line, facts)


__all__ = ["HEADING", "SKILL", "card_check_steps", "holds", "notice_text"]
