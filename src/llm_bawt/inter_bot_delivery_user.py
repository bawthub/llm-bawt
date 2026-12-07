"""Resolve the owner for a durable inter-bot delivery."""

from __future__ import annotations

from typing import Any


def resolve_delivery_user(config: Any, payload_user: Any = None, turn_user: Any = None) -> str:
    """Prefer an explicit owner, then DEFAULT_USER, then the sending turn's user.

    ``turn_user`` comes only from the sender's verified turn capability
    (TASK-2898): an install without DEFAULT_USER still lets a bot answer or
    hand off work in the conversation it is serving. Never invented.
    """
    for candidate in (payload_user, config.DEFAULT_USER, turn_user):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    raise ValueError("Delivery user is required: provide a user or configure DEFAULT_USER")
