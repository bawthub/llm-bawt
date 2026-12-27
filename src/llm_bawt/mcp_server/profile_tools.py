"""MCP tool for structured user and bot profiles."""

from __future__ import annotations

import asyncio
import json

from .registry import mcp
from .tool_access import Access

_PROFILE_MANAGER_SINGLETON = None


def _get_profile_manager():
    global _PROFILE_MANAGER_SINGLETON
    if _PROFILE_MANAGER_SINGLETON is None:
        from llm_bawt.profiles import ProfileManager
        from llm_bawt.utils.config import Config
        _PROFILE_MANAGER_SINGLETON = ProfileManager(Config())
    return _PROFILE_MANAGER_SINGLETON


def _viewer() -> str | None:
    """The calling bot, whose private traits it may read; None reads shared only (TASK-2723)."""
    from .bot_access_identity import trusted_caller
    try:
        caller = trusted_caller()
    except Exception:
        return None
    return (caller.bot_id or None) if caller else None


def _turn_message_id() -> str | None:
    from .bot_access_identity import current_turn_trigger_message_id, trusted_caller
    try:
        caller = trusted_caller()
        if not caller or not caller.bot_id:
            return None
        return current_turn_trigger_message_id(caller.bot_id, getattr(caller, "user_id", None))
    except Exception:
        return None


def _made_for_a_test(manager, bot_id: str | None) -> bool:
    """Whether ``bawt-testbot`` made the calling bot (TASK-4602)."""
    if not bot_id:
        return False
    from sqlalchemy import text

    from llm_bawt.bot_profile_changes import VIA_TEST
    with manager.engine.connect() as conn:
        return conn.execute(text("SELECT created_via FROM bot_profiles WHERE slug = :s"),
                            {"s": bot_id}).scalar() == VIA_TEST


@mcp.tool(
    name="profile",
    access=Access.PROFILE,
    description=(
        "Structured profile attributes, not semantic memory. action: "
        "summary|list|get|set|delete; entity_type: user|bot. set/delete mutate."
    ),
)
async def profile(
    action: str,
    entity_type: str = "user",
    entity_id: str | None = None,
    category: str | None = None,
    key: str | None = None,
    value: str | None = None,
) -> str:
    """Read or mutate structured user/bot profile attributes.

    Actions: ``summary``, ``list``, ``get``, ``set``, ``delete``. This is not
    semantic memory; use memory tools for free-text facts. A user
    ``entity_id`` defaults to the user this turn serves.
    """
    return await asyncio.to_thread(_profile, action, entity_type, entity_id, category, key, value)


def _refused(reason: str) -> str:
    """The error shape the server reports as a failed call."""
    return json.dumps({"error": reason})


def _profile(action: str, entity_type: str, entity_id: str | None, category: str | None,
             key: str | None, value: str | None) -> str:
    from llm_bawt.bots import BotManager, refresh_bots
    from llm_bawt.mcp_server.turn_user import current_user_id
    from llm_bawt.profiles import AttributeCategory, EntityType
    from llm_bawt.utils.config import Config

    entity_id = (entity_id or "").strip() or (current_user_id() if entity_type == "user" else "")
    if not entity_id:
        return _refused(f"entity_id is required for entity_type '{entity_type}'.")

    if action in ("set", "delete", "list", "get"):
        manager = _get_profile_manager()
        refresh_bots()
        if entity_type == "bot" and not BotManager(Config()).get_bot(entity_id):
            return _refused(f"'{entity_id}' is not a valid bot. Check the bot slug.")
        if entity_type == "user":
            existing = manager.get_profile(EntityType.USER, entity_id)
            if not existing and BotManager(Config()).get_bot(entity_id):
                return _refused(f"'{entity_id}' is a bot, not a user. Use entity_type=\"bot\".")

    categories = [
        AttributeCategory.FACT,
        AttributeCategory.PREFERENCE,
        AttributeCategory.PERSONALITY,
        AttributeCategory.INTEREST,
        AttributeCategory.CONTEXT,
        AttributeCategory.COMMUNICATION,
    ]
    manager = _get_profile_manager()
    entity = EntityType.USER if entity_type == "user" else EntityType.BOT
    viewer = _viewer()
    if action == "summary":
        result = (
            manager.get_user_profile_summary(entity_id, viewer_bot_id=viewer)
            if entity_type == "user"
            else manager.get_bot_profile_summary(entity_id)
        )
        return result or f"No profile data found for {entity_type} '{entity_id}'."
    if action == "list":
        attrs = (
            manager.get_attributes_by_category(entity, entity_id, category, viewer)
            if category
            else manager.get_all_attributes(entity, entity_id, viewer)
        )
        if not attrs:
            return f"No attributes found for {entity_type} '{entity_id}'."
        return "\n".join(
            f"[{attr.category}] {attr.key}: {attr.value} (confidence={attr.confidence})"
            for attr in attrs
        )
    if action == "get":
        if not key:
            return _refused("'key' is required for action='get'.")
        attr = manager.get_attribute(entity, entity_id, category, key, viewer) if category else None
        if attr is None:
            for candidate in categories:
                attr = manager.get_attribute(entity, entity_id, candidate, key, viewer)
                if attr:
                    break
        return (
            f"[{attr.category}] {attr.key}: {attr.value} (confidence={attr.confidence})"
            if attr else f"Attribute '{key}' not found."
        )
    # What a test bot saves about anyone but itself is its own private trait:
    # nobody else sees it, it replaces nothing, and it is deleted with the bot.
    test_bot = (action in ("set", "delete")
                and not (entity == EntityType.BOT and entity_id.lower() == viewer)
                and _made_for_a_test(manager, viewer))
    if action == "set":
        if not key or value is None:
            return _refused("'key' and 'value' are required for action='set'.")
        selected = category or AttributeCategory.FACT
        # Link the trait to the turn that set it, so wiping that turn removes it (TASK-3469).
        manager.set_attribute(entity, entity_id, selected, key, value,
                              source_message_id=_turn_message_id(),
                              owner_bot_id=viewer if test_bot else None)
        if not test_bot and entity == EntityType.USER and selected == AttributeCategory.FACT and key.strip().lower() == "name":
            # A stored legacy summary hides attributes in the default render,
            # but display_name always shows, so a confirmed name fills it if
            # empty (TASK-2643). The fill is one conditional UPDATE, so an
            # existing or concurrently saved display name is never replaced.
            manager.fill_display_name_if_empty(EntityType.USER, entity_id, value)
        return f"Set [{selected}] {key} = {value}"
    if action == "delete":
        if not key:
            return _refused("'key' is required for action='delete'.")
        deleted = any(
            manager.delete_attribute(entity, entity_id, candidate, key, viewer, own_only=test_bot)
            for candidate in ([category] if category else categories))
        return f"Deleted: {deleted}"
    return _refused(f"Unknown action: {action}. Valid: summary, list, get, set, delete.")
