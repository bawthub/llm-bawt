"""Orchestrator initialization and optional integration wiring."""
from __future__ import annotations

from ..utils.bot_identity import require_bot_id
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..profiles import ProfileManager
    from ..integrations.web_fetch.client import WebFetchClient
from ..shared.rich_safe import SafeConsole as Console  # never raises (TASK-2434)
from ..bots import Bot, BotManager
from ..clients import LLMClient
from ..runtime_settings import RuntimeSettingsResolver
from ..config_resolver import ConfigResolver
from ..mcp_server.client import MemoryClient
from ..integrations.ha_mcp.client import HomeAssistantNativeClient
from ..integrations.newsapi.client import NewsAPIClient
from ..search import get_search_client, SearchClient
from ..utils.config import Config
from ..utils.history import HistoryManager
from ..adapters import get_adapter, ModelAdapter
from .model_lifecycle import ModelLifecycleManager, get_model_lifecycle

logger = logging.getLogger(__name__)
console = Console()


class OrchestratorInitializationMixin:
    def __init__(
        self,
        resolved_model_alias: str,
        config: Config,
        local_mode: bool = False,
        bot_id: str = "",
        user_id: str = "",  # Required - must be passed explicitly
        verbose: bool = False,
        debug: bool = False,
        existing_client: LLMClient | None = None,
    ):
        """Initialize the LLM orchestrator.
        
        Args:
            resolved_model_alias: The model alias from models.yaml
            config: Application configuration
            local_mode: If True, skip database features
            bot_id: Bot personality to use
            user_id: User profile ID (required)
            verbose: Enable verbose output (--verbose)
            debug: Enable debug output (--debug)
            existing_client: Reuse this client instead of creating a new one
        """
        if not user_id:
            raise ValueError("user_id is required - set LLM_BAWT_DEFAULT_USER or pass --user")
        self.resolved_model_alias = resolved_model_alias
        self.config = config
        resolution_bot = BotManager(config).get_bot(bot_id)
        resolution_harness = self._resolution_harness(resolution_bot)
        from ..model_catalog import resolve_model_config

        self.model_definition = resolve_model_config(
            self.config,
            resolved_model_alias,
            harness=resolution_harness,
        )
        self.tool_format = self.config.get_tool_format(model_alias=resolved_model_alias, model_def=self.model_definition)
        self.local_mode = local_mode
        self.bot_id = require_bot_id(bot_id, "LLMBawt")
        self.user_id = user_id
        self.verbose = verbose
        self.debug = debug
        
        # Will be initialized below
        self.memory: MemoryClient | None = None
        self.profile_manager: ProfileManager | None = None
        # Bots without memory read only the person's name (TASK-2643).
        self.profile_name_reader: ProfileManager | None = None
        self.search_client: SearchClient | None = None
        self.ha_native_client: HomeAssistantNativeClient | None = None
        self.news_client: NewsAPIClient | None = None
        self.web_fetch_client: "WebFetchClient | None" = None
        self.model_lifecycle: ModelLifecycleManager | None = None
        self.client: LLMClient
        self.bot: Bot
        self.history_manager: HistoryManager
        self._db_available: bool = False
        self.adapter: ModelAdapter
        self.settings: RuntimeSettingsResolver | None = None
        self._client_system_context: str | None = None
        self._ha_mode: bool = False
        self._include_summaries: bool = True
        # TASK-2984: turn from the phone assistant sheet (chat.assistant_mode_prefix).
        self._assistant_mode: bool = False
        self._tts_mode: bool = False
        # When True, prepend chat.agent_user_prefix body to every user message
        # for agent backends. Independent of tts_mode (which gates the voice
        # prefix) — both can fire and stack.
        self._inject_user_prefix: bool = False
        # TASK-251: per-turn explicit thread selection. When set (request
        # carried session_id), the turn persists to AND assembles context from
        # that thread. None (the default and the primary mode) = continuous
        # history. Set fresh on every turn by the dispatch paths — never
        # sticky across turns on a cached instance.
        self._session_id_override: str | None = None
        # TASK-3394: True when the override is a session reset's fresh
        # successor: writes go there, context reads the continuous seed.
        self._session_override_seeds: bool = False
        # TASK-1281: this turn's working-memory section text (agent bots the
        # policy allows; None otherwise). Set fresh every turn by the dispatch
        # paths, like the session override above.
        self._working_memory_section: str | None = None
        # TASK-1309: this turn's skill resolution, set by the injected-skills
        # section on every agent build; the session pin replays its manifest.
        self._skill_resolution = None
        # TASK-1691: refs whose bodies this turn's render actually carries;
        # set only after the injected-skills section is added.
        self._injected_skill_refs: tuple[str, ...] = ()

        if not self.model_definition:
            raise ValueError(f"Could not find model definition for: '{resolved_model_alias}'")
        
        # Initialize model lifecycle manager (singleton)
        self.model_lifecycle = self._get_model_lifecycle(config)
        
        # Initialize adapter based on model definition
        self.adapter = get_adapter(
            self.resolved_model_alias,
            self.model_definition
        )
        
        # Initialize LLM client - reuse existing if provided
        if existing_client is not None:
            self.client = existing_client
            logger.debug(f"Reusing existing client for model '{resolved_model_alias}'")
        else:
            logger.debug(f"Creating new client for model '{resolved_model_alias}'")
            self.client = self._initialize_client()
        
        # Log effective per-model configuration
        if self.verbose:
            logger.info(
                f"Model '{resolved_model_alias}' config: "
                f"context_window={self.client.effective_context_window}, "
                f"max_tokens={self.client.effective_max_tokens}, "
                f"type={self.model_definition.get('type', 'unknown')}"
            )
        
        # Register client with lifecycle manager
        if self.model_lifecycle is not None:
            self.model_lifecycle.register_client(resolved_model_alias, self.client)
        
        # Initialize bot
        self._init_bot(config)
        self.settings = RuntimeSettingsResolver(config=config, bot=self.bot, bot_id=self.bot_id)
        # TASK-488: single resolver over scalars (runtime_settings) + bodies
        # (prompt_templates). Wraps self.settings (shares its cache) so the live
        # prompt path and the inspector resolve everything through one API with
        # uniform provenance. Other call sites keep the legacy resolvers.
        self.config_resolver = ConfigResolver(
            config=config, bot=self.bot, bot_id=self.bot_id, settings=self.settings
        )
        
        # Initialize memory and profiles
        self._init_memory(config)
        
        # Initialize search client
        self._init_search(config)

        # Initialize Home Assistant client
        self._init_home_assistant(config)

        # BawtHub MCP tools for regular bots (opt-in, TASK-2599)
        self._init_bawthub_mcp(config)
        self._init_remote_mcp(config)

        # Initialize NewsAPI client
        self._init_newsapi()

        # Initialize web fetch client (Crawl4AI)
        self._init_web_fetch()

        # Build system prompt
        self._init_system_prompt()
        
        # Initialize history manager
        self._init_history()
    
    def _resolution_harness(self, bot):
        """The harness this instance resolves its model under (bot's own by default)."""
        return getattr(bot, "harness", None)

    def _adapt_bot(self, bot):
        """Hook for request-local instances that run a bot under another harness."""
        return bot

    def _get_model_lifecycle(self, config):
        """Ordinary clients register globally; isolated automation overrides this."""
        return get_model_lifecycle(config)

    def _init_bot(self, config: Config):
        """Initialize bot configuration."""
        bot_manager = BotManager(config)
        bot = bot_manager.get_bot(self.bot_id)

        if not bot:
            # TASK-3317: never run a missing (e.g. deleted) bot's turn on the
            # default bot; that would hand its user's words to another bot.
            raise ValueError(f"Bot '{self.bot_id}' not found")
        
        self.bot = self._adapt_bot(bot)
        self.client.bot_name = self.bot.name
        self.client.model_alias = self.resolved_model_alias

        if self.verbose:
            logger.info(f"Using bot: {self.bot.name} ({self.bot_id})")
    
    def _init_memory(self, config: Config):
        """Initialize memory client - base class is a no-op.

        Service-side subclass (ServiceLLMBawt) overrides this to set up
        database connections. CLI never initializes memory directly.
        """
        self._db_available = False
        logger.debug("BaseLLMBawt._init_memory() is a no-op; memory is service-managed")
    
    def _init_search(self, config: Config):
        """Initialize search client if bot uses search."""
        if not getattr(self.bot, 'uses_search', False):
            return
        
        try:
            self.search_client = get_search_client(config)
            if self.search_client and self.search_client.is_available():
                logger.debug(f"Search client initialized: {self.search_client.PROVIDER.value}")
            else:
                logger.debug("Search requested but no provider available")
                self.search_client = None
        except Exception as e:
            logger.warning(f"Failed to initialize search: {e}")
            self.search_client = None
    
    def _init_home_assistant(self, config: Config):
        """Initialize Home Assistant integration.

        Priority: HA native MCP > legacy custom MCP server.
        """
        if not self.bot.uses_tools or not self.bot.uses_home_assistant:
            return

        # Try native MCP first (direct connection to HA's /api/mcp). Its
        # credentials come from the Integrations record first (TASK-1476).
        try:
            client = HomeAssistantNativeClient(config)
            if client.available:
                tools = client.discover_tools()
                if tools:
                    self.ha_native_client = client
                    logger.info(f"HA native MCP initialized with {len(tools)} tools")
                    return
                else:
                    logger.warning("HA native MCP connected but no tools discovered")
        except Exception as e:
            logger.warning(f"Failed to initialize HA native MCP: {e}")

    def _init_bawthub_mcp(self, config: Config) -> None:
        """BawtHub MCP tools for every regular (non-agent) tool-using bot.

        Memory, history and profiles come only from here.
        The model may discover and call every tool the server offers this bot,
        as an agent bot can; ``bawthub_mcp_tool_allowlist`` optionally narrows
        that set. The server still applies the bot's own grants and approvals.
        """
        self.bawthub_mcp = None
        if not self.bot.uses_tools or self.model_definition.get("type") in ("agent_backend", "claude-code"):
            return
        from ..integrations.bawthub_mcp.client import BawtHubMcpClient, parse_allowlist

        # An absent setting means the full catalog; an empty one allows nothing.
        allowlist = parse_allowlist(
            self._resolve_setting("bawthub_mcp_tool_allowlist", None)
        )
        self.bawthub_mcp = BawtHubMcpClient(config.MCP_SERVER_URL, allowlist,
                                            hidden=self._tools_switched_off)
        logger.info("BawtHub MCP tools enabled for %s (%s)", self.bot_id,
                    "all offered" if allowlist is None else f"{len(allowlist)} allowed")

    def _tools_switched_off(self) -> frozenset[str]:
        """Tools that would refuse this bot because their setting is off (TASK-3762)."""
        from ..tools.definitions import SETTING_GATED_TOOLS

        return frozenset().union(*(
            tools for setting, tools in SETTING_GATED_TOOLS.items() if not getattr(self, setting)()))

    def _init_remote_mcp(self, config: Config) -> None:
        """Owner-added remote MCP servers granted to this bot (TASK-2610).

        Regular tool-using bots only; agent bridges wire the same grants into
        their own MCP configuration. Grants are read per turn, so a server
        granted later needs no bot reload.
        """
        self.remote_mcp = None
        if not self.bot.uses_tools or self.model_definition.get("type") in ("agent_backend", "claude-code"):
            return
        from ..integrations.mcp_servers.service import McpServers
        from ..integrations.mcp_servers.tools import RemoteMcpTools

        servers: list[McpServers] = []

        def factory() -> McpServers:
            if not servers:
                servers.append(McpServers(config))
            return servers[0]

        self.remote_mcp = RemoteMcpTools(factory, self.bot_id)

    def _init_newsapi(self) -> None:
        """Initialize NewsAPI client if API key is available."""
        if not self.bot.uses_tools:
            return
        try:
            from ..search.credentials import resolve_key  # noqa: PLC0415

            client = NewsAPIClient(api_key=resolve_key(self.config, "newsapi").value)
            if client.is_available():
                self.news_client = client
                logger.debug("NewsAPI client initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize NewsAPI client: {e}")

    def _init_web_fetch(self) -> None:
        """Initialize web fetch client if Crawl4AI service is available."""
        if not self.bot.uses_tools:
            return
        try:
            from ..integrations.web_fetch.client import shared_client
            client = shared_client()
            if client.is_available():
                self.web_fetch_client = client
                logger.debug("Web fetch client initialized (Crawl4AI)")
            else:
                logger.debug("Crawl4AI service not reachable, web_fetch tool disabled")
        except Exception as e:
            logger.warning(f"Failed to initialize web fetch client: {e}")

