"""One server-side policy for who may use working memory (design section 7).

Opt-in and the backend are read from the bot's profile and bot-scoped runtime
setting, never from model input. Private bots (BOT_TAGS.md §3) use it like any
bot (TASK-2985): items live in the bot's own (bot_id, user_id) namespace, the
tools take identity only from the signed turn, so no other bot can read them.
An unreadable policy fails closed as not enabled.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from sqlalchemy import text

from ..bot_tags import BehaviorTag, BotTags
from ..bot_types import durable_agent_backend, is_chat_bot
from ..utils.read_once import read_once
from .contracts import WorkingMemoryError

logger = logging.getLogger(__name__)

SETTING_KEY = "working_memory_enabled"
SUPPORTED_BACKEND = "claude-code"
CHAT_BACKEND = "chat"  # plain chat bots: tools, guidance and the gap-note list (TASK-2987)
SUPPORTED_BACKENDS = frozenset({SUPPORTED_BACKEND, CHAT_BACKEND})


@dataclass(frozen=True)
class BotPolicy:
    bot_id: str
    exists: bool
    enabled: bool
    backend: str | None

    @property
    def tools_allowed(self) -> bool:
        return self.exists and self.enabled and self.backend in SUPPORTED_BACKENDS


def is_protected(bot_id: str, engine=None, *, conn=None) -> bool:
    """Whether ``bot_id`` is private; a failed tag read answers True.

    ``conn`` reads the tags on the caller's connection (never a second one).
    """
    return BotTags(engine).has(bot_id, BehaviorTag.PRIVATE, conn=conn)


FLEET_PRINCIPAL_KINDS = frozenset({"bot", "bridge"})


def fleet_reader_refused(bot_id: str, principal: Any, engine=None, *, write: bool = True) -> bool:
    """A fleet caller using a namespace it doesn't own over REST.

    The REST owner paths name the namespace in the URL (TASK-2985 review).
    A signed bot may write only its own namespace, and read another bot's
    unless that bot is private (TASK-3703). The shared bridge
    credential (a ``bridge`` principal, or the mounted ``bridge-*`` API key)
    is refused for private bots. Owner principals (other keys, service,
    user) keep access, as does an unauthenticated LAN call when API auth is
    off. Unknown tags refuse.
    """
    kind = getattr(principal, "kind", None)
    name = str(getattr(principal, "name", "") or "").strip().lower()
    slug = bot_id.strip().lower()
    if kind == "bot":
        if name == slug:
            return False
        return True if write else is_protected(slug, engine)
    if kind in FLEET_PRINCIPAL_KINDS or (kind == "key" and name.startswith("bridge-")):
        return is_protected(slug, engine)
    return False


def _backend(profile) -> str | None:
    """claude-code (or another durable harness) for agents, ``chat`` for plain chat bots."""
    if profile is None:
        return None
    bot = SimpleNamespace(**profile)
    return durable_agent_backend(bot) or (CHAT_BACKEND if is_chat_bot(bot) else None)


def _enabled(raw: str | None) -> bool:
    """Only a stored JSON ``true`` enables; anything else, or unreadable, is off."""
    if raw is None:
        return False
    try:
        return json.loads(raw) is True
    except (TypeError, ValueError):
        return False


class WorkingMemoryPolicy:
    """Operation-specific gates over one engine (design 7, operation table)."""

    def __init__(self, engine) -> None:
        self.engine = engine

    def describe(self, bot_id: str, conn=None) -> BotPolicy:
        """The bot's policy from its profile and setting; unreadable means not enabled."""
        slug = bot_id.strip().lower()
        if conn is None:
            return read_once(("working memory", id(self.engine), slug), lambda: self._describe_alone(slug))
        profile = conn.execute(text(
            "SELECT agent_backend, harness FROM bot_profiles WHERE slug = :slug"
        ), {"slug": slug}).mappings().first()
        raw = conn.execute(text(
            "SELECT value_json FROM runtime_settings"
            " WHERE scope_type = 'bot' AND scope_id = :slug AND key = :key"
        ), {"slug": slug, "key": SETTING_KEY}).scalar()
        return BotPolicy(slug, profile is not None, _enabled(raw), _backend(profile))

    def _describe_alone(self, slug: str) -> BotPolicy:
        try:
            own = self.engine.connect()
        except Exception:
            logger.warning("working memory policy unreadable for %s; treating it as not enabled", slug)
            return BotPolicy(slug, False, False, None)
        with own:
            return self.describe(slug, own)

    def require_tools(self, bot_id: str, conn=None) -> BotPolicy:
        """MCP tools: refused for unknown, not opted-in or unsupported-backend bots."""
        policy = self.describe(bot_id, conn)
        if not policy.tools_allowed:
            raise WorkingMemoryError(
                "not_enabled",
                "working memory is not enabled for this bot (bot-scoped working_memory_enabled on a claude-code or chat bot)",
            )
        return policy

    def validate_setting_write(self, scope_type: str, scope_id: str, key: str, value: Any,
                               *, conn=None) -> None:
        """Refuse an invalid ``working_memory_enabled`` write before any row is applied (7)."""
        if key != SETTING_KEY:
            return
        if scope_type != "bot":
            raise WorkingMemoryError("invalid_setting", f"{SETTING_KEY} is bot-scoped only; a global value is refused")
        if not isinstance(value, bool):
            raise WorkingMemoryError("invalid_setting", f"{SETTING_KEY} must be true or false")
        if not value:
            return
        policy = self.describe(scope_id, conn=conn)
        if not policy.exists or policy.backend not in SUPPORTED_BACKENDS:
            raise WorkingMemoryError(
                "invalid_setting",
                f"{SETTING_KEY} can only be enabled for a {SUPPORTED_BACKEND} or chat bot",
            )


__all__ = ["CHAT_BACKEND", "FLEET_PRINCIPAL_KINDS", "fleet_reader_refused", "SETTING_KEY", "SUPPORTED_BACKEND", "SUPPORTED_BACKENDS", "BotPolicy", "WorkingMemoryPolicy", "is_protected"]
