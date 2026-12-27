"""Provider-pluggable usage registry.

Exposes a canonical, multi-provider view of subscription usage. Adapters are
registered by their canonical provider id; the HTTP route (``routes/usage.py``)
calls :func:`get_usage` for a single provider or :func:`get_all` for the
all-backends view.

Caching: the upstream endpoints (notably Claude's ``/api/oauth/usage``) are
aggressively rate-limited, so successful snapshots are cached per-provider for
``LLM_BAWT_USAGE_CACHE_TTL`` seconds (default 120). On a fetch error or a 429
we serve the last-good snapshot marked ``cached=True`` rather than failing the
UI. A per-provider lock collapses concurrent requests into a single upstream
call. An adapter may shorten its TTL (``report_ttl``): a provider balance API
uses it as a short debounce, refreshed on demand after that provider's turns.

Balances are never cached: an anchored balance (``balance_mode == "anchor"``)
is read from its counter row on every request and overlaid on the report.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Any

from ...providers.account_numbers import access_paths, api_key_provider, split
from ...providers.key_accounts import extra_key_ids
from .balance import BALANCE_ANCHOR
from .base import UsageAdapter
from .canonical import (
    AllUsage,
    ProviderUsage,
    UsageKey,
    STATUS_OK,
    STATUS_RATE_LIMITED,
    STATUS_ERROR,
)
from .adapters import (
    AnthropicApiUsageAdapter,
    ClaudeUsageAdapter,
    KimiCodingUsageAdapter,
    MoonshotUsageAdapter,
    OpenAIApiUsageAdapter,
    OpenAIChatGPTUsageAdapter,
    OpenRouterUsageAdapter,
    XaiUsageAdapter,
    ZaiUsageAdapter,
)

logger = logging.getLogger(__name__)

_REGISTRY: dict[str, UsageAdapter] = {}
_ACCESS_PATH_ADAPTERS: dict[str, UsageAdapter] = {}


def register(adapter: UsageAdapter) -> None:
    """Register one usage source and reject overlapping access-path ownership."""
    for key in adapter.access_path_keys:
        previous = _ACCESS_PATH_ADAPTERS.get(key)
        if previous is not None and previous.provider != adapter.provider:
            raise ValueError(f"usage access path {key!r} claimed by {previous.provider!r} and {adapter.provider!r}")
    old = _REGISTRY.get(adapter.provider)
    if old is not None:
        for key in old.access_path_keys:
            _ACCESS_PATH_ADAPTERS.pop(key, None)
    _REGISTRY[adapter.provider] = adapter
    for key in adapter.access_path_keys:
        _ACCESS_PATH_ADAPTERS[key] = adapter


def _ensure_numbered(name: str, known: dict[str, UsageAdapter]) -> None:
    """Register the report of a later account or key on first sight.

    ``name`` is a usage provider or an access path, ``known`` the matching
    registry. Covers Claude accounts (TASK-3033) and API keys (TASK-4548).
    """
    if name in known:
        return
    bases = {key: a for key, a in list(known.items()) if a.connection_id and a.number == 1}
    found = split(name, bases)
    if found is not None:
        register(type(bases[found[0]])(found[1]))


def normalize_access_path(key: str | None) -> str:
    return str(key or "").strip().lower()


def usage_adapter_for_access_path(key: str | None) -> UsageAdapter | None:
    """Exact report owner; unknown/local/API paths without reporting return None."""
    normalized = normalize_access_path(key)
    _ensure_numbered(normalized, _ACCESS_PATH_ADAPTERS)
    return _ACCESS_PATH_ADAPTERS.get(normalized)


def get_cached(provider: str) -> ProviderUsage | None:
    """Read last authoritative snapshot without fetching or refreshing upstream."""
    hit = _cache.get(provider)
    adapter = _REGISTRY.get(provider)
    if not hit or adapter is None:
        return None
    try:
        if _cache_identities.get(provider) != adapter.report_identity():
            return None
    except Exception:
        return None
    return _cached_copy(hit[1])


def invalidate_cache(provider: str) -> None:
    """Discard a provider's cached report.

    Called when its reporting identity or settings change, and when a fresh
    fetch fails so a stale good snapshot is never served as current.
    """
    _cache.pop(provider, None)
    _cache_identities.pop(provider, None)


# Default registrations. Add a provider = create the adapter, import it here,
# register an instance.
register(ClaudeUsageAdapter())
register(AnthropicApiUsageAdapter())
register(ZaiUsageAdapter())
register(OpenAIChatGPTUsageAdapter())
register(XaiUsageAdapter())
# Pay-per-token API keys counted down from a manual anchor (TASK-1461).
register(OpenAIApiUsageAdapter())
register(OpenRouterUsageAdapter())
# Moonshot OpenPlatform and Kimi For Coding are separate products on separate
# access paths. Both register unconditionally (TASK-1552): the key may live
# only in the credential store, so it is resolved when the card is fetched,
# and the all-cards view lists only providers with a catalog model on their
# path or a connected pay-per-token key, so a Kimi-only install shows no
# Moonshot card.
register(MoonshotUsageAdapter())
register(KimiCodingUsageAdapter())


def list_providers() -> list[str]:
    return list(_REGISTRY.keys())


def has_provider(provider: str) -> bool:
    _ensure_numbered(provider, _REGISTRY)
    return provider in _REGISTRY


def _cache_ttl(adapter: UsageAdapter) -> float:
    if adapter.report_ttl is not None:
        return adapter.report_ttl
    try:
        return float(os.getenv("LLM_BAWT_USAGE_CACHE_TTL", "120"))
    except (TypeError, ValueError):
        return 120.0


def _balance_store():
    from ..dependencies import get_service
    from .balance import ApiBalanceStore

    return ApiBalanceStore(get_service()._turn_log_store.engine)


def _with_anchored_balance(adapter: UsageAdapter, snap: ProviderUsage) -> ProviderUsage:
    """Overlay the live counter row on a (possibly cached) report: never cached itself."""
    from .balance import anchored_balance

    out = snap.model_copy(deep=True)
    try:
        store = _balance_store()
        row = adapter.anchored_balance_row(store)
        if row is None:
            row, out.balance_updated_at = store.confirm_absent(adapter.provider)
        else:
            out.balance_updated_at = row.updated_at.timestamp()
        balance, reason = anchored_balance(row, adapter.credential_connected_at())
    except Exception as exc:  # noqa: BLE001 — unknown credit is shown as unknown, never as zero
        logger.warning("Balance read failed for %s: %s", adapter.provider, type(exc).__name__)
        balance, reason = None, "API balance unavailable"
    out.balance = balance
    if reason:
        out.error = reason
    return out


def _with_ledger_spend(adapter: UsageAdapter, snap: ProviderUsage) -> ProviderUsage:
    """Live ledger spend: per-day chat vs maintenance, plus totals when no report.

    Floored at the credential's connection time like the Anthropic ledger path:
    before it, a path label is not proof this key paid. Never cached; a failed
    read leaves the report as it was (no fabricated zero).
    """
    from datetime import datetime, timedelta, timezone

    from .canonical import UsageSpend

    out = snap.model_copy(deep=True)
    try:
        connected_at = adapter.credential_connected_at()
        if connected_at is None:
            return out
        now = datetime.now(timezone.utc)
        today = now.replace(hour=0, minute=0, second=0, microsecond=0)
        store = _balance_store()
        daily = store.daily_spend(adapter.provider, since=connected_at, start=today - timedelta(days=6))
        if out.spend is None:
            totals = store.spend(adapter.provider, since=connected_at,
                                 starts=(today, today - timedelta(days=6), today.replace(day=1)))
            out.spend = UsageSpend(today_usd=float(totals[0]), seven_day_usd=float(totals[1]),
                                   month_usd=float(totals[2]), source="bawt_recorded_estimate")
        out.spend.daily = daily
    except Exception as exc:  # noqa: BLE001 — spend detail is optional
        logger.warning("Ledger spend read failed for %s: %s", adapter.provider, type(exc).__name__)
    return out


def _with_key(adapter: UsageAdapter, snap: ProviderUsage) -> ProviderUsage:
    """Name the API key a report is about. Never cached: a rename shows at once."""
    from ...providers.base import CredentialStore
    from ...providers.key_accounts import described
    from ...utils.config import Config

    if api_key_provider(adapter.connection_id) is None:
        return snap
    try:
        key = described(adapter.connection_id, CredentialStore(Config()).load(adapter.connection_id))
    except Exception as exc:  # noqa: BLE001 — a report without its key's name still reports
        logger.warning("Key name read failed for %s: %s", adapter.provider, type(exc).__name__)
        return snap
    return snap.model_copy(update={"key": UsageKey(**key)})


def set_balance(provider: str, amount, credits=None) -> None:
    """Anchor a user-entered balance as of now (``balance_mode == "anchor"`` only)."""
    _balance_store().set_anchor(provider, amount, credits)


def set_expiries(provider: str, expiries) -> bool:
    """Change only when each credit ends; False when the credits on record don't match."""
    return _balance_store().set_expiries(provider, expiries) is not None


def clear_balance(provider: str) -> bool:
    return _balance_store().clear(provider)


def _connection_adapters(connection_id: str) -> list[UsageAdapter]:
    for path in access_paths(connection_id):
        _ensure_numbered(path, _ACCESS_PATH_ADAPTERS)
    return [a for a in list(_REGISTRY.values()) if a.connection_id == connection_id]


async def credential_saved(connection_id: str, *, key_changed: bool) -> None:
    """A provider key was saved: drop what belonged to the old key, push fresh reports.

    A different key may bill another account, so an anchored balance and its
    counted spend are cleared (the page asks for the new balance) and every
    balance report paid by that connection is re-read and pushed to open
    windows, which never refetch on their own. Re-saving the same key keeps
    the anchor. Never raises: the key is saved either way.
    """
    adapters = _connection_adapters(connection_id)
    for adapter in adapters:
        try:
            mode = await asyncio.to_thread(getattr, adapter, "balance_mode")
            if not mode:
                continue
            if key_changed and mode == BALANCE_ANCHOR:
                await asyncio.to_thread(clear_balance, adapter.provider)
            invalidate_cache(adapter.provider)
            from .usage_push import publish_report

            await publish_report(await get_usage(adapter.provider, force=True))
        except Exception as exc:  # noqa: BLE001 — open windows resync; the page can still be refreshed
            logger.warning("Balance reset after key save failed for %s: %s", adapter.provider, type(exc).__name__)


def get_adapter(provider: str) -> UsageAdapter | None:
    _ensure_numbered(provider, _REGISTRY)
    return _REGISTRY.get(provider)


# provider -> (fetched_monotonic, ProviderUsage)
_cache: dict[str, tuple[float, ProviderUsage]] = {}
_cache_identities: dict[str, Any] = {}
_locks: dict[str, asyncio.Lock] = {}


def _cached_copy(snap: ProviderUsage) -> ProviderUsage:
    c = snap.model_copy(deep=True)
    c.cached = True
    return c


async def get_usage(provider: str, *, force: bool = False) -> ProviderUsage | None:
    """Return a canonical snapshot for one provider, or None if unregistered."""
    _ensure_numbered(provider, _REGISTRY)
    adapter = _REGISTRY.get(provider)
    if adapter is None:
        return None
    # TASK-3293: some adapters read their mode from the database; read it
    # once off the loop and serve that value for the rest of this report.
    mode = await asyncio.to_thread(getattr, adapter, "balance_mode")
    with adapter.pinned_balance_mode(mode):
        snap = await _report(adapter, force=force)
        if mode == BALANCE_ANCHOR:
            snap = await asyncio.to_thread(_with_anchored_balance, adapter, snap)
        if mode:
            snap = await asyncio.to_thread(_with_ledger_spend, adapter, snap)
    return await asyncio.to_thread(_with_key, adapter, snap)


async def _report(adapter: UsageAdapter, *, force: bool) -> ProviderUsage:
    provider = adapter.provider
    ttl = _cache_ttl(adapter)
    now = time.monotonic()
    async def current_cache():
        identity = await asyncio.to_thread(adapter.report_identity)
        if _cache_identities.get(provider) != identity:
            invalidate_cache(provider)
        return identity, _cache.get(provider)

    try:
        identity, hit = await current_cache()
    except Exception:  # source unavailable: no stale balance from a different account
        invalidate_cache(provider)
        return adapter._base(available=False, status=STATUS_ERROR,
                             error=f"{adapter.display_name} reporting connection unavailable")
    if not force and hit and (now - hit[0]) < ttl:
        return _cached_copy(hit[1])

    lock = _locks.setdefault(provider, asyncio.Lock())
    async with lock:
        # Re-check both source and snapshot after waiting for another reader.
        try:
            identity, hit = await current_cache()
        except Exception:
            invalidate_cache(provider)
            return adapter._base(available=False, status=STATUS_ERROR,
                                 error=f"{adapter.display_name} reporting connection unavailable")
        if not force and hit and (time.monotonic() - hit[0]) < ttl:
            return _cached_copy(hit[1])
        fetch_error = None
        try:
            snap = await adapter.fetch()
        except Exception as e:  # noqa: BLE001 — never fail the UI on a fetch error
            logger.warning("Usage fetch failed for %s: %s", provider, e)
            fetch_error = str(e)
            snap = adapter._base(available=False, status=STATUS_ERROR, error=fetch_error)

        # A credential/source may change while its request is in flight. Do
        # not publish that old account's credit under the new configuration.
        try:
            unchanged = await asyncio.to_thread(adapter.report_identity) == identity
        except Exception:
            unchanged = False
        if not unchanged:
            invalidate_cache(provider)
            return adapter._base(available=False, status=STATUS_ERROR,
                                 error="Reporting connection changed; refresh the balance")

        if fetch_error is not None and hit is not None:
            stale = _cached_copy(hit[1])
            stale.error = f"refresh failed: {fetch_error}"
            return stale

        # Cache only authoritative snapshots; on a transient 429, prefer the
        # last-good snapshot if we have one from this exact reporting source.
        if snap.status == STATUS_OK:
            _cache_identities[provider] = identity
            _cache[provider] = (time.monotonic(), snap)
        elif snap.status == STATUS_RATE_LIMITED and hit is not None:
            # An anchored balance is overlaid fresh after this; a provider-
            # reported one is only as old as the last good fetch.
            stale = _cached_copy(hit[1])
            stale.error = "rate-limited; showing last cached snapshot"
            return stale
        return snap


def providers_with_models(catalog: Any) -> list[str]:
    """Registered providers whose access paths serve at least one catalog model.

    The catalog is the live one the service installs at startup and after
    every model change, so adding a model shows its provider's card and
    removing the last one hides it. No catalog means no models.
    """
    if catalog is None:
        return []
    served = {normalize_access_path(e.access_path.key) for e in catalog.endpoints()}
    for key in served:
        _ensure_numbered(key, _ACCESS_PATH_ADAPTERS)
    return [
        provider
        for provider, adapter in _REGISTRY.items()
        if served.intersection(normalize_access_path(k) for k in adapter.access_path_keys)
    ]


def _key_connected(adapter: UsageAdapter) -> bool:
    try:
        return adapter.key_connected()
    except Exception as exc:  # noqa: BLE001 — one unreadable key must not hide every card
        logger.warning("Key check failed for %s: %s", adapter.provider, type(exc).__name__)
        return False


def providers_with_keys() -> list[str]:
    """Providers whose pay-per-token key is connected. Reads the credential store."""
    from ...utils.config import Config

    for provider_id in extra_key_ids(Config()):
        _connection_adapters(provider_id)
    return [provider for provider, adapter in list(_REGISTRY.items()) if _key_connected(adapter)]


async def get_all(*, force: bool = False, catalog: Any = None) -> AllUsage:
    """The all-backends view: every provider with a catalog model or a connected API key.

    A connected key can spend without a chat model (OpenAI pictures), so its
    balance shows either way (TASK-4128).
    """
    listed = {*providers_with_models(catalog), *await asyncio.to_thread(providers_with_keys)}
    providers = [provider for provider in _REGISTRY if provider in listed]
    results = await asyncio.gather(
        *(get_usage(p, force=force) for p in providers),
        return_exceptions=False,
    )
    snaps = [r for r in results if r is not None]
    return AllUsage(fetched_at=int(time.time()), providers=snaps)


__all__ = [
    "UsageAdapter",
    "ProviderUsage",
    "UsageLimit",
    "AllUsage",
    "register",
    "usage_adapter_for_access_path",
    "normalize_access_path",
    "get_cached",
    "invalidate_cache",
    "get_adapter",
    "set_balance",
    "set_expiries",
    "clear_balance",
    "list_providers",
    "has_provider",
    "get_usage",
    "get_all",
    "providers_with_models",
]

from .canonical import UsageLimit  # noqa: E402  (re-export for convenience)
