"""Resolve the owner for a durable inter-bot delivery."""

from __future__ import annotations

from typing import Any

from .default_user import install_owner_id


def resolve_delivery_user(config: Any, payload_user: Any = None, turn_user: Any = None) -> str:
    """Prefer an explicit owner, DEFAULT_USER, the sending turn's user, then the install's owner.

    ``turn_user`` comes only from the sender's verified turn capability
    (TASK-2898): an install without DEFAULT_USER still lets a bot answer or
    hand off work in the conversation it is serving. The install's owner comes
    last (TASK-3812), so another person's turn stays theirs. Never invented.
    """
    for candidate in (payload_user, config.DEFAULT_USER, turn_user):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    if owner := install_owner_id():
        return owner
    raise ValueError("Delivery user is required: name a user, or finish setting up the owner account")
