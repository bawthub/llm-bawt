"""Which bot answers a Nextcloud Talk room.

The mapping lives in ``bot_profiles.nextcloud_config`` and is written only by
the Talk connection (``setup_bindings``/``signing``).
"""

from dataclasses import dataclass
from typing import Optional

from llm_bawt.bots import get_all_raw_bot_data

from .signing import resolve_secret


@dataclass
class NextcloudBot:
    """One bot's room."""
    llm_bawt_bot: str  # The bot slug in bot_profiles
    secret: str
    # Application user this room's mapping belongs to.
    user_id: Optional[str] = None
    # Nextcloud user ID allowed in this room; required whenever user_id is set.
    actor_id: Optional[str] = None


def bot_for_conversation(token: str) -> Optional[NextcloudBot]:
    """The enabled bot mapped to a room, with its signing secret, or None."""
    for slug, bot_data in get_all_raw_bot_data().items():
        mapping = bot_data.get("nextcloud")
        if mapping and mapping.get("enabled", True) and mapping.get("conversation_token") == token:
            return NextcloudBot(
                llm_bawt_bot=slug,
                secret=resolve_secret(slug, mapping.get("secret", "")),
                user_id=mapping.get("user_id"),
                actor_id=mapping.get("actor_id"),
            )
    return None
