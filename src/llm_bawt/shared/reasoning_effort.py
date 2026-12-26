"""Which thinking levels a bot may be set to on its model's route (TASK-4345).

The menus offer exactly these and a turn sends nothing else, so a level the
model would refuse is never offered or sent. A saved level the current model
lacks stays saved and simply isn't used: the bot runs at the model's default.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .openrouter_models import published_efforts

#: What the agent runtimes can ask for, lightest first. They have no "off".
AGENT_EFFORTS = ("low", "medium", "high", "xhigh", "max")


def _efforts(route: Mapping[str, Any]) -> tuple[str, ...] | None:
    return published_efforts(route.get("access_vendor"), route.get("upstream_model_id") or route.get("model_id"))


def chat_efforts(route: Mapping[str, Any]) -> tuple[str, ...]:
    """Levels for a chat bot on *route* (a model definition or a catalog endpoint row).

    Empty when the model has no choice, isn't known, or its API has no field
    the chat clients can send one in.
    """
    vendor = route.get("access_vendor")
    # xAI chat bots always run on GrokClient, which speaks Responses whatever the route's protocol.
    if vendor in ("openrouter", "anthropic", "xai") or (
            vendor == "openai" and route.get("protocol") == "responses"):
        return _efforts(route) or ()
    return ()


def agent_efforts(route: Mapping[str, Any]) -> tuple[str, ...]:
    """Levels for an agent bot on *route*; all of them when the model isn't listed."""
    known = _efforts(route)
    return AGENT_EFFORTS if known is None else tuple(level for level in AGENT_EFFORTS if level in known)


def saved_effort(config: Mapping[str, Any] | None, accepted: tuple[str, ...]) -> str | None:
    """The level saved in a bot's ``agent_backend_config``, if the model accepts it."""
    level = str((config or {}).get("effort") or "").strip().lower()
    return level if level in accepted else None


def can_lower_effort(client: Any, config: Mapping[str, Any] | None) -> bool:
    """Whether the bot running on *client* has a lighter level left to pick."""
    accepted = getattr(client, "reasoning_efforts", None)  # an agent bot's; set for its turn
    if accepted is None:
        accepted = chat_efforts(getattr(client, "model_definition", None) or {})
    return len(accepted) > 1 and saved_effort(config, accepted) != accepted[0]
