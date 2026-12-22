"""Which user an MCP tool call belongs to when it doesn't name one (TASK-3807)."""

from __future__ import annotations

from ..default_user import default_user_id
from ..task_turn_context import TaskTurnContextError
from .task_association import current_task_turn_context


def current_user_id() -> str:
    """The verified turn's user, else the configured default, else ``""``.

    The turn comes first: on an install with several people, the person being
    served owns the result. An install need not configure a default at all.
    """
    try:
        user_id = (current_task_turn_context().user_id or "").strip()
    except TaskTurnContextError:
        user_id = ""  # external MCP callers have no signed turn
    return user_id or default_user_id()


def resolve_user_id(user_id: str | None) -> str:
    """``user_id`` if given, else :func:`current_user_id`; raises when neither exists."""
    resolved = (user_id or "").strip() or current_user_id()
    if not resolved:
        raise ValueError(
            "This request isn't linked to a signed-in user. Pass user_id, "
            "or run the tool from a BawtHub chat."
        )
    return resolved
