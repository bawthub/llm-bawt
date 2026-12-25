"""How hard an agent bot thinks about something said in a live call (TASK-4250).

A call waits in silence while the bot thinks, so spoken turns have a ceiling:
the ``call_max_effort`` setting. It only ever lowers a bot's effort.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _unset_means_high(access_path: Any) -> bool:
    """Whether a model on *access_path* thinks at high effort when none is named.

    Claude and the ChatGPT logins do. Other providers may refuse a request that
    names an effort the model doesn't have, so theirs stays unset.
    """
    path = str(access_path or "")
    return path.startswith("anthropic-") or path in {"openai-oauth", "openai-chatgpt-app"}


def effort_in_call(effort: Any, ceiling: Any, access_path: Any) -> Any:
    """The effort for a turn spoken in a call: *effort*, or *ceiling* if that is lower."""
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
    return limit
