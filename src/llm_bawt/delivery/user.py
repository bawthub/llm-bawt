"""Resolve the owner for a durable inter-bot delivery."""

from __future__ import annotations

from typing import Any

from ..default_user import install_owner_id


def resolve_delivery_user(config: Any, payload_user: Any = None, turn_user: Any = None, *,
                          connection: Any = None) -> str:
    """Prefer an explicit owner, the sending turn's user, DEFAULT_USER, then the install's owner.

    ``turn_user`` comes only from the sender's verified turn capability, so a
    bot working for one person never messages another person's chat
    (TASK-4018). The defaults answer only for a send no person's turn made.
    Never invented. A caller holding a database ``connection`` passes it.
    """
    for candidate in (payload_user, turn_user, config.DEFAULT_USER):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    if owner := install_owner_id(connection):
        return owner
    raise ValueError("Delivery user is required: name a user, or finish setting up the owner account")
