"""Bot system for llm-bawt.

Bots are AI personalities with their own system prompts and isolated memory.
Bot definitions are loaded exclusively from the database (bot_profiles table).
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .bot_profile_changes import VIA_TEST
from .bot_types import normalize_bot_type
from .renaming.renamed_bots import current
from .utils.bot_identity import MissingBotIdentity, configured_default_bot_id

logger = logging.getLogger(__name__)


@dataclass
class Bot:
    """A bot personality with its own system prompt and capabilities."""

    slug: str  # Unique identifier (e.g., "helper", "reviewer")
    name: str  # Display name (e.g., "Helper", "Reviewer")
    description: str  # Short description shown in bot listings
    system_prompt: str  # The system message sent to the LLM
    prompt_override_id: int | None = None  # Active persona override (prompt_templates.id); None => use system_prompt
    requires_memory: bool = True  # Whether this bot needs database/memory persistence
    voice_optimized: bool = False  # Whether output is optimized for TTS
    tts_mode: bool = False  # Default for tts_mode request flag (TTS formatting instructions)
    include_summaries: bool = True  # Default for include_summaries request flag
    include_in_global_search: bool = True  # Legacy mirror of "not private" (TASK-1329 §4.1)
    tags: list[str] | None = None  # Assigned bot tags, sorted; None = could not be read
    default_voice: str | None = None  # Optional default voice identifier for TTS/voice clients
    default_model: str | None = None  # Default model alias for this bot
    harness: str | None = None  # Turn execution harness
    endpoint_id: int | None = None  # Canonical normalized model endpoint
    secondary_endpoint_id: int | None = None  # TASK-2836 quota fallback (Claude SDK)
    house: str | None = None  # TASK-2077 command slot; None = mansion
    house_pinned: bool = False  # TASK-2080: keep the house through /new and the janitor
    uses_tools: bool = False  # Whether this bot can use tools (memory search, etc.)
    uses_search: bool = False  # Whether this bot can search the web
    uses_home_assistant: bool = False  # Whether this bot can control Home Assistant via MCP
    color: str | None = None  # UI color, normally a #rrggbb hex
    cli_color: str | None = None  # Optional Rich color name for the CLI
    avatar: str | None = None  # Optional emoji or image URL for bot avatar
    avatar_render: str | None = None  # Self-hosted data: URL render of avatar (no CDN at runtime)
    nextcloud: dict | None = None  # Nextcloud integration config (bot_id, secret, etc.)
    bot_type: str = "chat"  # High-level bot type (chat or agent)
    agent_backend: str | None = None  # External agent backend slug (e.g. "claude-code")
    agent_backend_config: dict[str, Any] = field(default_factory=dict)  # Backend-specific config
    test_bot: bool = False  # Made by bawt-testbot; bot lists start with it hidden (TASK-4675)

    def __post_init__(self):
        self.slug = self.slug.lower().strip()
        self.bot_type = normalize_bot_type(self.bot_type, self.agent_backend)
        if not self.harness:
            self.harness = self.agent_backend or "chat"


@dataclass
class ModelSelection:
    """Resolved model selection with source metadata."""

    alias: str | None
    source: str  # explicit | bot_default | config_default | none


# Global bot registry — populated from DB on first access
BUILTIN_BOTS: dict[str, Bot] = {}
_RAW_BOT_DATA: dict[str, dict] = {}
_FORCE_RELOAD: bool = False
_LOADED: bool = False
# Why the last load failed, or None. A failed load is never an empty registry:
# the previous registry is kept and the load retried after a short backoff
# (TASK-1819). An explicit invalidate retries at once.
_LOAD_ERROR: str | None = None
_RETRY_AFTER: float = 0.0
_LOAD_RETRY_SECONDS = 15.0
# Held from the DB read to the swap: worker threads reload too, and a slower
# earlier read must not replace what a later one installed.
_LOAD_LOCK = threading.RLock()


class BotRegistryUnavailable(RuntimeError):
    """The bot profile database could not be read; distinct from zero bots."""


def invalidate_bots_cache() -> None:
    """Force the next access to reload bots from DB."""
    global _FORCE_RELOAD, _RETRY_AFTER
    _FORCE_RELOAD = True
    _RETRY_AFTER = 0.0


def refresh_bots() -> None:
    """Read the bots from the DB now, for a process nothing invalidates.

    Bot edits invalidate the app's registry only. The MCP server is its own
    process, so its copy went stale until a restart: a bot created since then
    was unknown there (TASK-3762). Its readers call this first. A failed read
    keeps the loaded bots and its retry interval.
    """
    if time.monotonic() >= _RETRY_AFTER:
        _load_bots_config()


def forget_bot(slug: str) -> None:
    """Drop a deleted bot from the in-memory registry (TASK-3317).

    The delete has committed; a reload that fails keeps the previously loaded
    bots for the retry interval, and the deleted one must not be among them.
    Other bots stay usable.
    """
    normalized = (slug or "").strip().lower()
    BUILTIN_BOTS.pop(normalized, None)
    _RAW_BOT_DATA.pop(normalized, None)


def _check_reload() -> bool:
    """Reload bots from DB if invalidated or not yet loaded.

    Returns True if reload was performed.
    """
    global _FORCE_RELOAD, _LOADED

    if (_FORCE_RELOAD or not _LOADED) and time.monotonic() >= _RETRY_AFTER:
        _FORCE_RELOAD = False
        _load_bots_config()
        return True
    return False


def bot_registry_error() -> str | None:
    """Why the bot registry could not be loaded from the DB, or None when it was.

    Callers that report the registry (``/v1/bots``) must not present an
    unreadable DB as "no bots configured".
    """
    _check_reload()
    return _LOAD_ERROR


def _load_db_bot_profiles() -> dict[str, dict[str, Any]]:
    """Load all bot profiles from DB, keyed by slug.

    Returns an empty dict only when this process has no database configured
    (a remote CLI). A configured database that cannot be read raises
    :class:`BotRegistryUnavailable`; it is never reported as zero bots.
    """
    store = None
    try:
        from llm_bawt.runtime_settings import BotProfileStore
        from llm_bawt.utils.config import Config, has_database_credentials

        config = Config()

        if not has_database_credentials(config):
            # Expected for remote/API clients (e.g. the `llm` CLI on a laptop):
            # bot profiles are resolved server-side via the service API, so the
            # absence of local DB creds is normal, not a warning condition.
            logger.debug("No local database credentials — bot profiles will come from the service API if used")
            return {}

        store = BotProfileStore(config)
        if store.engine is None:
            raise BotRegistryUnavailable(store.init_error or "bot profiles DB engine unavailable")

        rows = store.list_all()
        tags_by_bot = _load_bot_tags(store.engine)
        profiles: dict[str, dict[str, Any]] = {}
        for row in rows:
            slug = (row.slug or "").strip().lower()
            if not slug:
                continue
            profiles[slug] = _profile_entry(
                row, None if tags_by_bot is None else tags_by_bot.get(slug, []),
            )
        return profiles
    except BotRegistryUnavailable:
        raise
    except Exception as e:
        raise BotRegistryUnavailable(f"could not read bot profiles: {e}") from e


def _profile_entry(row, tags: list[str] | None) -> dict[str, Any]:
    """One registry entry for a bot_profiles row."""
    entry: dict[str, Any] = {
        "name": row.name,
        "description": row.description,
        "system_prompt": row.system_prompt,
        "prompt_override_id": getattr(row, "prompt_override_id", None),
        "requires_memory": row.requires_memory,
        "voice_optimized": row.voice_optimized,
        "tts_mode": row.tts_mode,
        "include_summaries": row.include_summaries,
        "include_in_global_search": row.include_in_global_search,
        "tags": tags,
        "uses_tools": row.uses_tools,
        "uses_search": row.uses_search,
        "uses_home_assistant": row.uses_home_assistant,
    }
    if row.default_model is not None:
        entry["default_model"] = row.default_model
    entry["harness"] = getattr(row, "harness", None)
    entry["endpoint_id"] = getattr(row, "endpoint_id", None)
    entry["secondary_endpoint_id"] = getattr(row, "secondary_endpoint_id", None)
    if getattr(row, "house", None):
        entry["house"] = row.house
    if getattr(row, "house_pinned", False):
        entry["house_pinned"] = True
    if row.color is not None:
        entry["color"] = row.color
    if getattr(row, "cli_color", None):
        entry["cli_color"] = row.cli_color
    if row.avatar is not None:
        entry["avatar"] = row.avatar
    if getattr(row, "avatar_render", None):
        entry["avatar_render"] = row.avatar_render
    if row.default_voice is not None:
        entry["default_voice"] = row.default_voice
    if row.nextcloud_config is not None:
        entry["nextcloud"] = row.nextcloud_config
    entry["bot_type"] = normalize_bot_type(
        getattr(row, "bot_type", None), row.agent_backend,
    )
    if row.agent_backend is not None:
        entry["agent_backend"] = row.agent_backend
    if row.agent_backend_config is not None:
        entry["agent_backend_config"] = row.agent_backend_config
    entry["test_bot"] = getattr(row, "created_via", None) == VIA_TEST
    return entry


def _load_bot_tags(engine) -> dict[str, list[str]] | None:
    """Assigned tags per bot, or None (unavailable) so a tag read failure never drops a bot."""
    try:
        from llm_bawt.bot_tags.store import BotTagStore
        return BotTagStore(engine).tags_by_bot()
    except Exception as e:
        logger.warning("Could not load bot tags; bots report them unavailable: %s", e)
        return None


def _bot_from_entry(slug: str, data: dict[str, Any], resolved_bot_type: str) -> Bot:
    return Bot(
        slug=slug,
        name=data.get("name", slug.title()),
        description=data.get("description", ""),
        system_prompt=data.get("system_prompt", ""),
        prompt_override_id=data.get("prompt_override_id"),
        requires_memory=data.get("requires_memory", True),
        voice_optimized=data.get("voice_optimized", False),
        tts_mode=data.get("tts_mode", False),
        include_summaries=data.get("include_summaries", True),
        include_in_global_search=data.get("include_in_global_search", True),
        tags=data.get("tags"),
        default_voice=data.get("default_voice"),
        default_model=data.get("default_model"),
        harness=data.get("harness"),
        endpoint_id=data.get("endpoint_id"),
        secondary_endpoint_id=data.get("secondary_endpoint_id"),
        house=data.get("house") or None,
        house_pinned=bool(data.get("house_pinned", False)),
        uses_tools=data.get("uses_tools", False),
        uses_search=data.get("uses_search", False),
        uses_home_assistant=data.get("uses_home_assistant", False),
        color=data.get("color"),
        cli_color=data.get("cli_color"),
        avatar=data.get("avatar"),
        avatar_render=data.get("avatar_render"),
        nextcloud=data.get("nextcloud"),
        bot_type=resolved_bot_type,
        agent_backend=data.get("agent_backend"),
        agent_backend_config=data.get("agent_backend_config") or {},
        test_bot=bool(data.get("test_bot")),
    )


def _load_bots_config() -> None:
    """Load bot definitions from the database.

    This is the sole source of bot data — no YAML fallback.
    """
    with _LOAD_LOCK:
        _load_bots_config_locked()


def _load_bots_config_locked() -> None:
    global BUILTIN_BOTS, _RAW_BOT_DATA, _LOADED
    global _LOAD_ERROR, _RETRY_AFTER, _FORCE_RELOAD

    try:
        db_profiles = _load_db_bot_profiles()
    except BotRegistryUnavailable as exc:
        _LOAD_ERROR = str(exc)
        _RETRY_AFTER = time.monotonic() + _LOAD_RETRY_SECONDS
        _FORCE_RELOAD = True
        logger.error(
            "Bot registry load failed; keeping %d previously loaded bots, retrying in %.0fs: %s",
            len(BUILTIN_BOTS), _LOAD_RETRY_SECONDS, exc,
        )
        return

    bots: dict[str, Bot] = {}
    raw_data: dict[str, dict] = {}

    for slug, data in db_profiles.items():
        resolved_bot_type = normalize_bot_type(
            data.get("bot_type"),
            data.get("agent_backend"),
        )
        raw_entry = dict(data)
        raw_entry["bot_type"] = resolved_bot_type
        raw_data[slug] = raw_entry

        bots[slug] = _bot_from_entry(slug, data, resolved_bot_type)

    # Update, then drop: another thread never sees an empty registry.
    for registry, loaded in ((BUILTIN_BOTS, bots), (_RAW_BOT_DATA, raw_data)):
        registry.update(loaded)
        for gone in registry.keys() - loaded.keys():
            registry.pop(gone, None)

    _LOADED = True
    _LOAD_ERROR = None
    _RETRY_AFTER = 0.0

    logger.debug("Loaded %d bots from database", len(bots))


def get_raw_bot_data(slug: str) -> dict | None:
    """Get raw bot config data by slug (for integrations).

    Returns the DB-sourced data dict for a bot, including integration-specific
    sections like 'nextcloud'.
    """
    _check_reload()
    return _RAW_BOT_DATA.get(slug.lower().strip())


def get_all_raw_bot_data() -> dict[str, dict]:
    """Get all raw bot config data (for integrations)."""
    _check_reload()
    return _RAW_BOT_DATA.copy()


class BotManager:
    """Manages bot loading and retrieval."""

    def __init__(self, config: Any = None):
        self.config = config
        logger.debug("BotManager initialized with %d bots", len(self._bots))

    @property
    def _bots(self) -> dict[str, Bot]:
        """Get bots from global registry, checking for reload."""
        _check_reload()
        return BUILTIN_BOTS

    def get_bot(self, slug: str) -> Bot | None:
        """Get a bot by slug.

        Args:
            slug: The bot identifier (case-insensitive)

        Returns:
            The Bot instance, or None if not found
        """
        slug = slug.lower().strip()
        return self._bots.get(slug) or self._bots.get(current(slug))

    def get_default_bot(self, local_mode: bool = False) -> Bot:
        """Get the default bot based on mode.

        Args:
            local_mode: Deprecated, ignored.

        Returns:
            The default Bot instance
        """
        # TASK-1373: the configured DEFAULT_BOT is the only default; a missing
        # or unknown one fails loudly instead of picking some other bot.
        default_slug = configured_default_bot_id(self.config)
        bot = self.get_bot(default_slug)
        if not bot:
            raise MissingBotIdentity(f"configured DEFAULT_BOT {default_slug!r} is not a known bot")
        return bot

    def _is_model_alias(self, alias: str) -> bool:
        """Check if an alias exists in model definitions."""
        if not self.config or not hasattr(self.config, "defined_models"):
            return False
        models = getattr(self.config, "defined_models", {}).get("models", {})
        return alias in models

    def select_model(
        self,
        requested_model: str | None,
        bot_slug: str | None = None,
        local_mode: bool = False,
    ) -> ModelSelection:
        """Resolve the effective model alias for a request.

        Priority:
        0) Agent-backend bots ALWAYS use their default_model (bound to backend)
        1) Explicit request model (unless it matches a bot slug and isn't a model alias)
        2) Bot default_model
        3) Config DEFAULT_MODEL_ALIAS
        """
        # Agent-backend bots are bound to their backend — the client-provided
        # model must be ignored so requests always route through the backend.
        bot = self.get_bot(bot_slug) if bot_slug else None
        if bot and bot.agent_backend and bot.default_model:
            from .model_catalog import bot_model_ref

            model_ref = bot_model_ref(self.config, bot) if self.config else bot.default_model
            if self.config:
                self.config.resolve_model(model_ref, harness=bot.harness)
            return ModelSelection(alias=model_ref, source="bot_default")

        model_alias = requested_model.strip() if requested_model else None
        if model_alias == "":
            model_alias = None

        # If the provided model matches a bot slug (and isn't a model alias),
        # treat it as no model specified.
        if model_alias:
            bot_match = self.get_bot(model_alias)
            if bot_match and not self._is_model_alias(model_alias):
                model_alias = None

        if model_alias:
            return ModelSelection(alias=model_alias, source="explicit")

        if not bot:
            bot = self.get_default_bot(local_mode=local_mode)

        if bot and bot.default_model:
            return ModelSelection(alias=bot.default_model, source="bot_default")

        config_default = getattr(self.config, "DEFAULT_MODEL_ALIAS", None) if self.config else None
        if config_default:
            return ModelSelection(alias=config_default, source="config_default")

        return ModelSelection(alias=None, source="none")

    def list_bots(self) -> list[Bot]:
        """List all available bots.

        Returns:
            List of all Bot instances, sorted by slug
        """
        return sorted(self._bots.values(), key=lambda b: b.slug)

def get_bot(slug: str) -> Bot | None:
    """Convenience function to get a bot by slug.

    Args:
        slug: The bot identifier (case-insensitive)

    Returns:
        The Bot instance, or None if not found
    """
    _check_reload()
    slug = slug.lower().strip()
    return BUILTIN_BOTS.get(slug) or BUILTIN_BOTS.get(current(slug))
