"""What agent-facing MCP message tools return, versus what storage holds (TASK-1320).

Message rows carry an ``author`` presentation envelope for the UI: name,
color, avatar URL and ``avatar_render``, a self-hosted data: URL of the avatar
image. That render is kilobytes of base64 that tells an agent nothing, and
it was being returned for every row of ``messages_search_all``,
``messages_get`` and ``messages_get_by_id``. Those tools drop it here. The app
reads its own history directly and keeps the full envelope for the UI.

A live voice's lines are stored under the bot's or the user's role, so their
rows get a ``speaker`` that says so (TASK-4670).
"""

from __future__ import annotations

from typing import Any

from ..memory.speaker_attribution import live_voice_speaker

#: Author-envelope keys agents never need (display data only).
AGENT_HIDDEN_AUTHOR_KEYS = frozenset({"avatar_render"})


def for_agent(value: Any) -> Any:
    """``value`` without display-only ``author`` keys, and with a live voice's lines named.

    Walks dicts and lists (a single message, a list of messages, or the
    ``{message, before, after}`` context shape). Returns new containers and
    never mutates the input; other values are returned as-is.
    """
    if isinstance(value, list):
        return [for_agent(item) for item in value]
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for key, item in value.items():
            if key == "author" and isinstance(item, dict):
                out[key] = {k: v for k, v in item.items() if k not in AGENT_HIDDEN_AUTHOR_KEYS}
            else:
                out[key] = for_agent(item)
        if voice := live_voice_speaker(value.get("id"), value.get("role")):
            out["speaker"] = voice
        return out
    return value
