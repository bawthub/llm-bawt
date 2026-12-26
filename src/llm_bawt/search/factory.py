"""Factory for creating search clients.

Handles provider selection, configuration, and fallback logic.
"""

import logging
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

if TYPE_CHECKING:
    from ..utils.config import Config

logger = logging.getLogger(__name__)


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

    return False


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
        timeout = getattr(config, "SEARCH_TIMEOUT", 10)
        return DuckDuckGoClient(max_results=max_results, timeout=timeout)
    logger.error("DuckDuckGo fallback also unavailable")
    return None


class _Provider(NamedTuple):
    """What a provider needs, in the words the user sees."""

    label: str  # names the credential ("The stored Brave Search key ...")
    search: str  # names the search itself ("Tavily search requires ...")
    library: str
    install: str
    needs: str = ""  # what to connect; empty for DuckDuckGo, which needs nothing
    check: str = ""  # what to check when it is set up and still fails


_WITH_EXTRA = "Install with: uv sync --extra search"
_WITH_HTTPX = "This should be installed by default. Try: pip install httpx"

#: Keyed providers in auto-select order, then the keyless one.
_PROVIDERS = {
    SearchProvider.TAVILY: _Provider(
        "Tavily", "Tavily search", "tavily-python", _WITH_EXTRA,
        f"Tavily needs an API key. Connect it in {INTEGRATIONS_SETTINGS}.",
        " Check your API key and network."),
    SearchProvider.BRAVE: _Provider(
        "Brave Search", "Brave Search", "httpx", _WITH_HTTPX,
        f"Brave Search needs an API key. Connect it in {INTEGRATIONS_SETTINGS} "
        "(get one at https://api.search.brave.com/).",
        " Check your API key and network."),
    SearchProvider.REDDIT: _Provider(
        "Reddit", "Reddit search", "httpx", _WITH_HTTPX,
        "Reddit search isn't connected, and Reddit no longer gives out new API keys; it closes API access "
        "in March 2027. To find Reddit threads, use normal web search with site:reddit.com in the query. "
        f"Only someone who already has a Reddit client ID and secret can connect it, in {INTEGRATIONS_SETTINGS}.",
        " Check credentials and network."),
    SearchProvider.DUCKDUCKGO: _Provider(
        "DuckDuckGo", "DuckDuckGo search", "the ddgs package", _WITH_EXTRA),
}
_KEYED = tuple(p for p, about in _PROVIDERS.items() if about.needs)

Credentials = SearchKey | RedditCredentials


def _credentials(config: "Config", provider: SearchProvider) -> Credentials:
    if provider == SearchProvider.REDDIT:
        return reddit_credentials(config)
    return search_key(config, provider)


def _as_provider(value: SearchProvider | str | None, unknown: str) -> SearchProvider | None:
    if value is None or isinstance(value, SearchProvider):
        return value
    try:
        return SearchProvider(value.lower())
    except ValueError:
        logger.warning(unknown, value)
        return None


def configured_provider(config: "Config") -> SearchProvider | None:
    """The one provider ``SEARCH_PROVIDER`` names, or None to use what is connected."""
    configured = getattr(config, "SEARCH_PROVIDER", None)
    return _as_provider(configured, "Unknown search provider in config: %s") if configured else None


def _select(config: "Config", provider: SearchProvider | str | None,
            ) -> tuple[SearchProvider, Credentials | None] | None:
    """The provider to serve and its credentials, before any fallback.

    The explicit provider, then ``SEARCH_PROVIDER``, then the first keyed
    provider with usable credentials, then DuckDuckGo; None when none is available.
    """
    chosen = _as_provider(provider, "Unknown search provider: %s")
    if chosen is None:
        chosen = configured_provider(config)
    if chosen is None:
        for keyed in _KEYED:
            creds = _credentials(config, keyed)
            if creds and is_search_available(keyed):
                logger.debug("Auto-selected %s (credentials configured)", _PROVIDERS[keyed].label)
                return keyed, creds
        if is_search_available(SearchProvider.DUCKDUCKGO):
            logger.debug("Auto-selected DuckDuckGo (free fallback)")
            return SearchProvider.DUCKDUCKGO, None
        return None
    return chosen, (_credentials(config, chosen) if chosen in _KEYED else None)


def _unusable(provider: SearchProvider, creds: Credentials | None) -> str | None:
    """Why a selected provider can't serve, in words for the user, or None."""
    about = _PROVIDERS[provider]
    if provider in _KEYED and not creds:
        if provider == SearchProvider.REDDIT and creds.problem == "not_connected":
            return about.needs  # "Connect it" is no help: Reddit issues no new keys
        return unusable_reason(about.label, creds) or about.needs
    if not is_search_available(provider):
        return f"{about.search} requires {about.library}. {about.install}"
    return None


def _served(config: "Config") -> tuple[SearchProvider | None, Credentials | None]:
    """What ``get_search_client(config)`` would serve now, without building it."""
    selected = _select(config, None)
    if selected is None:
        return None, None
    provider, creds = selected
    if _unusable(provider, creds) is None:
        return provider, creds
    if is_search_available(SearchProvider.DUCKDUCKGO):
        return SearchProvider.DUCKDUCKGO, None
    return None, None


def client_is_current(config: "Config", client: object) -> bool:
    """Whether a cached default client is what ``get_search_client(config)`` would serve now.

    False when the provider that would serve changed (``SEARCH_PROVIDER``, a
    first or restored connection, a disconnect) or its credentials rotated, so
    a long-lived holder rebuilds it. That includes a DuckDuckGo stand-in once
    the provider it replaced is usable again.
    """
    provider, creds = _served(config)
    if getattr(client, "PROVIDER", None) != provider:
        return False
    if isinstance(creds, RedditCredentials):
        return (creds.client_id, creds.client_secret) == (
            getattr(client, "_client_id", None), getattr(client, "_client_secret", None))
    if isinstance(creds, SearchKey):
        return creds.value == getattr(client, "_api_key", None)
    return True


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
    2. Config SEARCH_PROVIDER setting
    3. Tavily (if API key configured)
    4. Brave (if API key configured)
    5. Reddit API (if OAuth credentials configured)
    6. DuckDuckGo (free fallback)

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

    why = _unusable(provider, creds)
    if why:
        return _ddg_fallback(config, max_results, fallback, why)
    timeout = getattr(config, "SEARCH_TIMEOUT", 10)

    if provider == SearchProvider.TAVILY:
        from .tavily_client import TavilyClient

        return TavilyClient(
            api_key=creds.value,
            max_results=max_results,
            include_answer=getattr(config, "SEARCH_INCLUDE_ANSWER", False),
            search_depth=getattr(config, "SEARCH_DEPTH", "basic"),
        )

    if provider == SearchProvider.BRAVE:
        from .brave_client import BraveSearchClient

        return BraveSearchClient(
            api_key=creds.value,
            max_results=max_results,
            timeout=timeout,
            include_summary=getattr(config, "SEARCH_INCLUDE_ANSWER", False),
            safesearch=getattr(config, "BRAVE_SAFESEARCH", "moderate"),
        )

    if provider == SearchProvider.REDDIT:
        from .reddit_client import RedditSearchClient

        return RedditSearchClient(
            client_id=creds.client_id,
            client_secret=creds.client_secret,
            user_agent=getattr(config, "REDDIT_USER_AGENT", "llm-bawt/0.1"),
            max_results=max_results,
            timeout=timeout,
        )

    from .ddgs_client import DuckDuckGoClient

    return DuckDuckGoClient(max_results=max_results, timeout=timeout)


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
    chosen = _as_provider(provider, "Unknown search provider: %s") or configured_provider(config)
    if chosen is None:
        # Nothing named: the first provider with credentials is the one to fix.
        chosen = next((p for p in _KEYED if _credentials(config, p)), SearchProvider.DUCKDUCKGO)
    creds = _credentials(config, chosen) if chosen in _KEYED else None
    about = _PROVIDERS[chosen]
    return _unusable(chosen, creds) or f"{about.search} is configured but unavailable.{about.check}"
