"""Factory for creating search clients.

Handles provider selection, configuration, and fallback logic.
"""

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

from .base import SearchClient, SearchProvider
from .credentials import (
    INTEGRATIONS_SETTINGS,
    RedditCredentials,
    SearchKey,
    reddit_credentials,
    search_key,
    unusable_reason,
)
from .settings import rejected, search_settings
from .sources import SOURCES

if TYPE_CHECKING:
    from ..utils.config import Config

logger = logging.getLogger(__name__)

Credentials = SearchKey | RedditCredentials


def is_search_available(provider: SearchProvider | str | None = None) -> bool:
    """Check if search is available for the given provider.

    Args:
        provider: Specific provider to check, or None to check any

    Returns:
        True if search is available
    """
    if provider is None:
        # Check if any provider is available
        from .ddgs_client import is_ddgs_available
        from .tavily_client import is_tavily_available
        from .brave_client import is_brave_available
        from .reddit_client import is_reddit_available
        return is_ddgs_available() or is_tavily_available() or is_brave_available() or is_reddit_available()

    if isinstance(provider, str):
        try:
            provider = SearchProvider(provider.lower())
        except ValueError:
            return False

    if provider == SearchProvider.DUCKDUCKGO:
        from .ddgs_client import is_ddgs_available
        return is_ddgs_available()
    elif provider == SearchProvider.TAVILY:
        from .tavily_client import is_tavily_available
        return is_tavily_available()
    elif provider == SearchProvider.BRAVE:
        from .brave_client import is_brave_available
        return is_brave_available()
    elif provider == SearchProvider.REDDIT:
        from .reddit_client import is_reddit_available
        return is_reddit_available()
    elif provider == SearchProvider.YOUTUBE:
        from .youtube_client import is_youtube_available
        return is_youtube_available()

    return True  # the feeds and X need nothing beyond httpx


def _ddg_fallback(config: "Config", max_results: int, fallback: bool, why: str) -> SearchClient | None:
    """The chosen provider can't be used: DuckDuckGo stands in, or None.

    With ``fallback=False`` (a caller that asked for one provider by name) the
    answer is None, so the caller reports the provider's problem instead of
    serving another provider's results under its name (TASK-1562).
    """
    if not fallback:
        logger.warning("%s Not falling back.", why)
        return None
    logger.warning("%s Falling back to DuckDuckGo.", why)
    from .ddgs_client import DuckDuckGoClient, is_ddgs_available
    if is_ddgs_available():
        return DuckDuckGoClient(max_results=max_results, timeout=_timeout(config))
    logger.error("DuckDuckGo fallback also unavailable")
    return None


class Provider(NamedTuple):
    """One source in the registry, in the words the user sees.

    A new source is one entry in :data:`PROVIDERS`: the searches, the settings
    API and its page all read this table.
    """

    label: str  # names the credential ("The stored Brave Search key ...")
    search: str  # names the search itself ("Tavily search requires ...")
    description: str
    #: What a bot can ask it for (``sources.SOURCES``).
    sources: tuple[str, ...]
    build: Callable[["Config", Credentials | None, int], SearchClient]
    library: str = "httpx"
    install: str = "This should be installed by default. Try: pip install httpx"
    #: Reads the stored key; None for a source that needs none.
    credentials: Callable[["Config"], Credentials] | None = None
    needs: str = ""  # what to connect
    check: str = " Check your API key and network."  # what to check when it is set up and still fails
    paid: bool = False
    setup_url: str = ""
    #: Asked by every search. The others are for news and X questions, and for a search that names them.
    general: bool = True


_WITH_EXTRA = "Install with: uv sync --extra search"
WEB = ("web", "news")


def _timeout(config: "Config") -> int:
    return getattr(config, "SEARCH_TIMEOUT", 10)


def _tavily(config, creds, max_results):
    from .tavily_client import TavilyClient

    return TavilyClient(
        api_key=creds.value,
        max_results=max_results,
        include_answer=getattr(config, "SEARCH_INCLUDE_ANSWER", False),
        search_depth=getattr(config, "SEARCH_DEPTH", "basic"),
    )


def _brave(config, creds, max_results):
    from .brave_client import BraveSearchClient

    return BraveSearchClient(
        api_key=creds.value,
        max_results=max_results,
        timeout=_timeout(config),
        include_summary=getattr(config, "SEARCH_INCLUDE_ANSWER", False),
        safesearch=getattr(config, "BRAVE_SAFESEARCH", "moderate"),
    )


def _reddit(config, creds, max_results):
    from .reddit_client import RedditSearchClient

    return RedditSearchClient(
        client_id=creds.client_id,
        client_secret=creds.client_secret,
        user_agent=getattr(config, "REDDIT_USER_AGENT", "llm-bawt/0.1"),
        max_results=max_results,
        timeout=_timeout(config),
    )


def _duckduckgo(config, creds, max_results):
    from .ddgs_client import DuckDuckGoClient

    return DuckDuckGoClient(max_results=max_results, timeout=_timeout(config))


def _feeds(config, creds, max_results):
    from .news_clients import FeedsClient

    return FeedsClient(max_results=max_results)


def _x(config, creds, max_results):
    from .news_clients import XSearchClient

    return XSearchClient(config, max_results=max_results)


def _youtube(config, creds, max_results):
    from .youtube_client import YouTubeSearchClient

    return YouTubeSearchClient(max_results=max_results)


def _x_key(config: "Config") -> SearchKey:
    from ..providers.api_key import resolve_api_key

    return SearchKey(value=resolve_api_key(config, "x"))


#: Every source. The keyed general ones come first, in auto-select order.
PROVIDERS: dict[SearchProvider, Provider] = {
    SearchProvider.TAVILY: Provider(
        "Tavily", "Tavily search", "Web search made for AI. Paid after its free monthly searches.",
        WEB, _tavily,
        "tavily-python", _WITH_EXTRA, credentials=lambda config: search_key(config, SearchProvider.TAVILY),
        needs=f"Tavily needs an API key. Connect it in {INTEGRATIONS_SETTINGS}.",
        paid=True, setup_url="https://app.tavily.com/"),
    SearchProvider.BRAVE: Provider(
        "Brave Search", "Brave Search", "Web and news search from Brave's own index. Paid per search.",
        WEB, _brave,
        credentials=lambda config: search_key(config, SearchProvider.BRAVE),
        needs=f"Brave Search needs an API key. Connect it in {INTEGRATIONS_SETTINGS} "
              "(get one at https://api.search.brave.com/).",
        paid=True, setup_url="https://api-dashboard.search.brave.com/app/keys"),
    SearchProvider.REDDIT: Provider(
        "Reddit", "Reddit search", "Threads from Reddit itself. Without a key, web search still finds them.",
        ("reddit",), _reddit, credentials=lambda config: reddit_credentials(config),
        needs="Reddit search isn't connected. Use normal web search with site:reddit.com to find Reddit threads. "
              "Reddit no longer gives out new API keys. Public API access ends in March 2027. "
              f"Only use {INTEGRATIONS_SETTINGS} if you already have a Reddit client ID and client secret.",
        check=" Check credentials and network."),
    SearchProvider.DUCKDUCKGO: Provider(
        "DuckDuckGo", "DuckDuckGo search",
        "Free web and news search, no key. Always the fallback when nothing else can answer.",
        WEB, _duckduckgo, "the ddgs package", _WITH_EXTRA, check=""),
    SearchProvider.FEEDS: Provider(
        "News feeds", "News feeds", "Headlines straight from about 30 publishers, such as the BBC and NPR. Free, no key.",
        ("news",), _feeds, check=" Check the network.", general=False),
    SearchProvider.X: Provider(
        "X (Twitter)", "X search", "Public posts from the last seven days. Every search spends X API credits.",
        ("x",), _x,
        credentials=_x_key, needs=f"X needs a bearer token. Connect it in {INTEGRATIONS_SETTINGS}.",
        check=" Check your X plan and credits.", paid=True, setup_url="https://console.x.com/", general=False),
    SearchProvider.YOUTUBE: Provider(
        "YouTube", "YouTube search", "Videos, and what is said in them, read from their captions. Free, no key.",
        ("youtube",), _youtube, "yt-dlp", _WITH_EXTRA, check=" Check the network."),
}
#: The connected web searches, in auto-select order. DuckDuckGo stands in when none can answer.
KEYED_WEB = tuple(p for p, about in PROVIDERS.items() if about.credentials and "web" in about.sources)


def provider_credentials(config: "Config", provider: SearchProvider) -> Credentials | None:
    read = PROVIDERS[provider].credentials
    return read(config) if read else None


def _as_provider(value: SearchProvider | str | None, unknown: str) -> SearchProvider | None:
    if value is None or isinstance(value, SearchProvider):
        return value
    try:
        return SearchProvider(value.lower())
    except ValueError:
        logger.warning(unknown, value)
        return None


def _select(config: "Config", provider: SearchProvider | str | None,
            ) -> tuple[SearchProvider, Credentials | None] | None:
    """The provider to serve and its credentials, before any fallback.

    The explicit provider, then the first keyed provider that is switched on
    with usable credentials, then DuckDuckGo; None when none is available.
    """
    chosen = _as_provider(provider, "Unknown search provider: %s")
    if chosen is not None:
        return chosen, provider_credentials(config, chosen)
    settings = search_settings(config)
    for keyed in KEYED_WEB:
        if not settings.on(keyed.value):
            continue
        creds = provider_credentials(config, keyed)
        if creds and is_search_available(keyed):
            logger.debug("Auto-selected %s (credentials configured)", PROVIDERS[keyed].label)
            return keyed, creds
    if is_search_available(SearchProvider.DUCKDUCKGO):
        logger.debug("Auto-selected DuckDuckGo (free fallback)")
        return SearchProvider.DUCKDUCKGO, None
    return None


def default_provider(config: "Config") -> SearchProvider | None:
    """The one provider a single search goes to now."""
    selected = _select(config, None)
    return selected[0] if selected else None


def _unusable(config: "Config", provider: SearchProvider, creds: Credentials | None) -> str | None:
    """Why a selected provider can't serve, in words for the user, or None."""
    about = PROVIDERS[provider]
    if provider != SearchProvider.DUCKDUCKGO and not search_settings(config).on(provider.value):
        # DuckDuckGo stays the fallback, so its switch only takes it out of the mix.
        return f"{about.label} is turned off in the web search settings."
    if about.credentials and not creds:
        if provider == SearchProvider.REDDIT and creds.problem == "not_connected":
            return about.needs  # "Connect it" is no help: Reddit issues no new keys
        return unusable_reason(about.label, creds) or about.needs
    if not is_search_available(provider):
        return f"{about.search} requires {about.library}. {about.install}"
    return None


def usable(config: "Config", provider: SearchProvider) -> bool:
    """Whether a provider is switched on, connected and installed."""
    return _unusable(config, provider, provider_credentials(config, provider)) is None


def able_providers(config: "Config") -> list[SearchProvider]:
    """The usable providers whose key hasn't been refused, in the order of :data:`PROVIDERS`."""
    refused = rejected(config)
    return [p for p in PROVIDERS if p.value not in refused and usable(config, p)]


def _with_fallback(found: list[SearchProvider]) -> list[SearchProvider]:
    """DuckDuckGo only when no connected web search is there: it would repeat what they find.

    Its switch doesn't stop that: something has to answer.
    """
    found = [p for p in found if p != SearchProvider.DUCKDUCKGO]
    if not any(p in KEYED_WEB for p in found) and is_search_available(SearchProvider.DUCKDUCKGO):
        found.append(SearchProvider.DUCKDUCKGO)
    return found


def source_providers(config: "Config", source: str, able: list[SearchProvider] | None = None) -> list[SearchProvider]:
    """The providers that can search ``source`` now, or none."""
    able = able_providers(config) if able is None else able
    found = [p for p in able if source in PROVIDERS[p].sources]
    return _with_fallback(found) if source in PROVIDERS[SearchProvider.DUCKDUCKGO].sources else found


def general_providers(config: "Config") -> list[SearchProvider]:
    """What a search that names no source asks."""
    return _with_fallback([p for p in able_providers(config) if PROVIDERS[p].general])


def connected_sources(config: "Config") -> tuple[str, ...]:
    """What a bot can pick right now, in :data:`SOURCES` order."""
    able = able_providers(config)
    return tuple(source for source in SOURCES if source_providers(config, source, able))


def always_paid(source: str) -> bool:
    """Whether every search of ``source`` costs money. The web's cost is the admin's choice of provider."""
    return all(about.paid for about in PROVIDERS.values() if source in about.sources)


def get_search_client(
    config: "Config",
    provider: SearchProvider | str | None = None,
    max_results: int | None = None,
    *,
    fallback: bool = True,
) -> SearchClient | None:
    """Create a search client based on configuration.

    Provider selection priority:
    1. Explicit provider argument
    2. Tavily or Brave, the first one connected and switched on
    3. DuckDuckGo (free fallback)

    Args:
        config: Application config
        provider: Override provider selection
        max_results: Override default max results
        fallback: When the selected provider can't be used (no usable key,
            library missing), return DuckDuckGo instead. False returns None,
            so the caller can name the problem (``get_search_unavailable_reason``)
            rather than label DuckDuckGo results as that provider's.

    Returns:
        Configured SearchClient or None if search unavailable
    """
    selected = _select(config, provider)
    if selected is None:
        logger.warning("No search provider available")
        return None
    provider, creds = selected

    if max_results is None:
        max_results = getattr(config, "SEARCH_MAX_RESULTS", 5)
    max_results = int(max_results)

    why = _unusable(config, provider, creds)
    if why:
        return _ddg_fallback(config, max_results, fallback, why)
    return PROVIDERS[provider].build(config, creds, max_results)


def get_search_unavailable_reason(
    config: "Config",
    provider: SearchProvider | str | None = None,
) -> str:
    """Return a human-readable reason why search isn't available.

    Args:
        config: Application config
        provider: Optional provider override

    Returns:
        A message explaining how to enable search
    """
    chosen = _as_provider(provider, "Unknown search provider: %s")
    if chosen is None:
        # Nothing named: the first provider with credentials is the one to fix.
        chosen = next((p for p in KEYED_WEB if provider_credentials(config, p)), SearchProvider.DUCKDUCKGO)
    about = PROVIDERS[chosen]
    return (_unusable(config, chosen, provider_credentials(config, chosen))
            or f"{about.search} is configured but unavailable.{about.check}")
