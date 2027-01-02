"""How hard a bot thinks about something said in a live call (TASK-4250).

A call waits in silence while the bot thinks, so spoken turns have a ceiling:
the ``call_max_effort`` setting. It only ever lowers a bot's effort. A chat bot
nobody chose a level for thinks as little as its model allows (TASK-5203).
"""

from __future__ import annotations

import logging
from typing import Any

from ..shared.reasoning_effort import AGENT_EFFORTS as EFFORTS

logger = logging.getLogger(__name__)


def _unset_means_high(access_path: Any) -> bool:
    """Whether a model on *access_path* thinks at high effort when none is named.

    Claude and the ChatGPT logins do. Other providers may refuse a request that
    names an effort the model doesn't have, so theirs stays unset.
    """
    path = str(access_path or "")
    return path.startswith("anthropic-") or path in {"openai-oauth", "openai-chatgpt-app"}


def effort_in_call(effort: Any, ceiling: Any, access_path: Any, accepted: tuple[str, ...] = EFFORTS) -> Any:
    """The effort for a turn spoken in a call: *effort*, or *ceiling* if that is lower.

    A model without the ceiling's own level gets the nearest lower one it
    accepts, else its lightest.
    """
    limit = str(ceiling or "").strip().lower()
    if limit not in EFFORTS:
        if limit != "off":
            logger.warning("Ignoring invalid call_max_effort %r", ceiling)
        return effort
    current = str(effort or "").strip().lower()
    if not current and _unset_means_high(access_path):
        current = "high"
    if current not in EFFORTS or EFFORTS.index(current) <= EFFORTS.index(limit):
        return effort
    under = [level for level in accepted if EFFORTS.index(level) <= EFFORTS.index(limit)]
    return under[-1] if under else next(iter(accepted), None)


def chat_effort_in_call(saved: str | None, ceiling: Any, accepted: tuple[str, ...]) -> str | None:
    """A chat bot's level for a turn spoken in a call; None keeps the model's own.

    *accepted* is what its model takes, lightest first, which may start at ``none``.
    """
    if str(ceiling or "").strip().lower() == "off":
        return saved
    if not saved:
        return accepted[0] if accepted else None
    return effort_in_call(saved, ceiling, None, tuple(level for level in accepted if level in EFFORTS))
