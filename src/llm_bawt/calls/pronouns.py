"""What a bot is called instead of its name on calls: "he", "she" or "they" (TASK-4864).

The bot's own setting decides. Without one it goes by the voice the bot speaks with, which
only the voice backend knows, so that comes with each call.
"""
from __future__ import annotations

import json
from typing import Any

from sqlalchemy import text

from ..utils.db import get_shared_engine

SETTING_KEY = "pronoun"
PRONOUNS = ("she", "he", "they")


def bot_pronouns(config: Any) -> dict[str, str]:
    """The pronoun chosen for each bot that has one, by slug."""
    with get_shared_engine(config).connect() as conn:
        rows = conn.execute(text("SELECT scope_id, value_json FROM runtime_settings "
                                 "WHERE scope_type = 'bot' AND key = :key"), {"key": SETTING_KEY}).all()
    chosen = {row.scope_id: json.loads(row.value_json) for row in rows}
    return {slug: pronoun for slug, pronoun in chosen.items() if pronoun in PRONOUNS}
