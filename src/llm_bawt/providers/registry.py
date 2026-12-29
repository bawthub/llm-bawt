"""Provider adapter registry.

Maps a provider id -> adapter instance (constructed with the app Config). Phase 2
adds the LLM api-key adapters (openai/anthropic/grok); GitHub ships in Phase 1.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from sqlalchemy.exc import SQLAlchemyError

from ..utils.config import Config
from .anthropic_admin import AnthropicAdminAdapter
from .anthropic_key import AnthropicKeyAdapter
from .base import (
    CONNECTED_HEALTH_STATES,
    HEALTH_BROKEN,
    HEALTH_UNCONFIGURED,
    HEALTH_UNKNOWN,
    BillingMode,
    CredentialStore,
    ProviderAdapter,
)
from .. import claude_accounts
from . import claude_account_admin, key_accounts
from .account_numbers import api_key_path, api_key_provider, provider_for_api_key_path
from .api_key import numbered_key_adapter
from .claude import ClaudeAdapter, claude_account_adapter
from .claude_setup_token import ClaudeSetupTokenAdapter
from .codex import CodexAdapter
from .chatgpt_app import ChatGPTAppAdapter
from .github import GitHubAdapter
from .github_deploy import (
    GhcrPullAdapter,
    GitHubReleaseAdapter,
    GitHubReleaseDispatchAdapter,
)
from .openai_key import OpenAIKeyAdapter
from .llama_server import LlamaServerAdapter
from .ollama import OllamaAdapter
from .openrouter import OpenRouterAdapter
from .xai import XaiAdapter
from .xai_management import XaiManagementAdapter
from .bridge_keys import KimiCodingKeyAdapter, MoonshotKeyAdapter, ZaiKeyAdapter
from .search_keys import SEARCH_KEY_ADAPTERS
from .vaultwarden import VaultwardenAdapter
from .x import XAdapter

logger = logging.getLogger(__name__)

#: Caller-visible detail when an adapter's health probe raises (TASK-1566).
HEALTH_PROBE_FAILED_DETAIL = "Health check failed; see service logs"

# Adapter classes keyed by provider id. Extend here as providers are added.
# `codex` supports device-code login and stores its token bundle encrypted.
# TASK-825: xai / openai-api / anthropic-api are the raw API-key adapters —
# clients resolve keys DB-first via providers.api_key.resolve_api_key.
_ADAPTER_CLASSES: dict[str, type[ProviderAdapter]] = {
    GitHubAdapter.id: GitHubAdapter,
    ClaudeAdapter.id: ClaudeAdapter,
    # TASK-2768: inference-only fallback for the Claude login (broker reads it).
    ClaudeSetupTokenAdapter.id: ClaudeSetupTokenAdapter,
    CodexAdapter.id: CodexAdapter,
    ChatGPTAppAdapter.id: ChatGPTAppAdapter,
    OpenRouterAdapter.id: OpenRouterAdapter,
    # TASK-2047: self-hosted Ollama server URL (+ optional proxy key).
    OllamaAdapter.id: OllamaAdapter,
    # TASK-3847: a llama.cpp server the user already runs.
    LlamaServerAdapter.id: LlamaServerAdapter,
    XaiAdapter.id: XaiAdapter,
    XaiManagementAdapter.id: XaiManagementAdapter,
    OpenAIKeyAdapter.id: OpenAIKeyAdapter,
    AnthropicKeyAdapter.id: AnthropicKeyAdapter,
    AnthropicAdminAdapter.id: AnthropicAdminAdapter,
    XAdapter.id: XAdapter,
    # TASK-1476: bridge-proxy API keys, retired from env.
    ZaiKeyAdapter.id: ZaiKeyAdapter,
    KimiCodingKeyAdapter.id: KimiCodingKeyAdapter,
    MoonshotKeyAdapter.id: MoonshotKeyAdapter,
    # TASK-1476: search-tool keys (Brave, Tavily), retired from env.
    **{cls.id: cls for cls in SEARCH_KEY_ADAPTERS},
    # TASK-997: release-deploy credentials (DB-stored, never env).
    GitHubReleaseAdapter.id: GitHubReleaseAdapter,
    GitHubReleaseDispatchAdapter.id: GitHubReleaseDispatchAdapter,
    GhcrPullAdapter.id: GhcrPullAdapter,
    # TASK-2386: the agent vault's master password, read only through the vault gate.
    VaultwardenAdapter.id: VaultwardenAdapter,
}


def _access_path_owners() -> dict[str, type[ProviderAdapter]]:
    owners: dict[str, type[ProviderAdapter]] = {}
    for cls in _ADAPTER_CLASSES.values():
        for key in cls.access_path_keys:
            if key in owners:
                raise RuntimeError(
                    f"access path {key!r} is claimed by both {owners[key].id!r} and {cls.id!r}"
                )
            owners[key] = cls
    return owners


#: access_paths.key -> the adapter whose credential authorizes it (TASK-1297).
_ACCESS_PATH_OWNERS = _access_path_owners()


def _path_owner(access_path_key: str | None) -> type[ProviderAdapter] | None:
    """Static owners, plus extra Claude accounts (TASK-3033) and API keys (TASK-4548) by name."""
    key = str(access_path_key or "")
    cls = _ACCESS_PATH_OWNERS.get(key)
    if cls is None and claude_accounts.is_extra_account_path(key):
        cls = claude_account_adapter(claude_accounts.account_number_for_access_path(key))
    found = api_key_path(key) if cls is None else None
    if found is not None:
        cls = _key_adapter(provider_for_api_key_path(key))
    return cls


def _key_adapter(provider_id: str) -> type[ProviderAdapter]:
    base, number = api_key_provider(provider_id)
    return numbered_key_adapter(_ADAPTER_CLASSES[base], number)


def access_path_billing_mode(access_path_key: str | None) -> BillingMode:
    """Static owner metadata only; never constructs or probes an adapter."""
    cls = _path_owner(access_path_key)
    return cls.billing_mode if cls is not None else "unknown"


def access_path_adapter(config: Config, access_path_key: str | None) -> ProviderAdapter | None:
    """The adapter whose credential authorizes ``access_path_key``; None if none does."""
    cls = _path_owner(access_path_key)
    return cls(config) if cls is not None else None


def get_adapter(config: Config, provider_id: str) -> ProviderAdapter | None:
    cls = _ADAPTER_CLASSES.get(provider_id)
    if cls is None:
        number = claude_accounts.account_number_for_provider(provider_id)
        if number is not None and number in claude_account_admin.extra_account_numbers(config):
            cls = claude_account_adapter(number)
        elif api_key_provider(provider_id) and provider_id in key_accounts.extra_key_ids(config):
            cls = _key_adapter(provider_id)
    if cls is None:
        return None
    return cls(config)


def _adapters(config: Config, claude_numbers: Iterable[int], key_ids: Iterable[str]) -> list[ProviderAdapter]:
    """The built-in providers, then the extra Claude accounts (TASK-3033) and API keys (TASK-4548)."""
    classes = [*_ADAPTER_CLASSES.values(), *map(claude_account_adapter, claude_numbers), *map(_key_adapter, key_ids)]
    return [cls(config) for cls in classes]


def all_adapters(config: Config) -> list[ProviderAdapter]:
    return _adapters(config, claude_account_admin.extra_account_numbers(config), key_accounts.extra_key_ids(config))


def stored_adapters(config: Config) -> tuple[list[ProviderAdapter], bool]:
    """Every adapter by the accounts in the database now, and whether that read worked.

    :func:`all_adapters` uses this process's loaded catalog, which can predate an
    account another process added. Only when this read worked does a missing id
    mean the provider is gone; otherwise the list is the best one available.
    """
    engine = CredentialStore(config).engine
    if engine is not None:
        try:
            with engine.connect() as conn:
                claude_numbers = claude_account_admin.stored_account_numbers(conn)
                key_ids = key_accounts.stored_extra_key_ids(conn)
            return _adapters(config, claude_numbers, key_ids), True
        except SQLAlchemyError as exc:
            logger.warning("could not read the stored provider accounts: %s", type(exc).__name__)
    return all_adapters(config), False


def access_path_connections(config: Config, access_path_keys: Iterable[str]) -> dict[str, dict[str, Any] | None]:
    """Connection state for each access path, keyed by ``access_paths.key``.

    ``None`` means no provider connection authorizes that path (local engines,
    or a vendor with no adapter yet). Otherwise::

        {"provider_id", "label", "state", "detail", "connected"}

    ``connected`` is true when the credential's health state is usable now.
    Each owning adapter's health is probed once, however many paths it owns.
    """
    health_by_provider: dict[str, dict[str, Any]] = {}
    labels: dict[str, str] = {}
    result: dict[str, dict[str, Any] | None] = {}
    for key in access_path_keys:
        cls = _path_owner(key)
        if cls is None:
            result[key] = None
            continue
        if cls.id not in health_by_provider:
            labels[cls.id] = cls.label
            try:
                adapter = cls(config)
                health_by_provider[cls.id] = adapter.health()
                labels[cls.id] = adapter.display_label()
            except Exception as exc:  # noqa: BLE001 — one bad adapter must not hide the rest
                # The raw exception can carry hosts, paths or credential
                # fragments: keep it in the log, show callers a fixed message.
                logger.warning("health probe failed for %s: %s", cls.id, exc, exc_info=True)
                health_by_provider[cls.id] = {"state": HEALTH_UNKNOWN, "detail": HEALTH_PROBE_FAILED_DETAIL}
        health = health_by_provider[cls.id]
        state = str(health.get("state") or HEALTH_UNKNOWN)
        result[key] = {
            "provider_id": cls.id,
            "label": labels[cls.id],
            "state": state,
            "detail": health.get("detail"),
            "connected": state in CONNECTED_HEALTH_STATES,
        }
    return result


#: Synthesized route states beyond the provider health states (TASK-1302 A0).
ROUTE_LOCAL = "local"
ROUTE_UNTRACKED = "untracked"


def route_eligibility(
    access_path_key: str,
    auth_mechanism: str | None,
    connection: dict[str, Any] | None,
) -> dict[str, Any]:
    """Whether a bot may be newly assigned to a route, and why not (TASK-1302 A0).

    The one rule behind the bot-save gate and every route list. A route is
    eligible only when it needs no credential (``auth_mechanism == "none"``) or
    its owning provider is connected now (health ok or warning). An owned path
    in any other health state, and a remote path no provider owns (BawtHub
    doesn't manage its credential), is not. ``connection`` is the
    :func:`access_path_connections` entry for the path.
    """
    if (auth_mechanism or "").strip().lower() == "none":
        return {"eligible": True, "state": ROUTE_LOCAL, "reason": None}
    if connection is None:
        return {
            "eligible": False,
            "state": ROUTE_UNTRACKED,
            "reason": (
                f"BawtHub doesn't manage the credential for {access_path_key}; "
                "this route can't be assigned yet."
            ),
        }
    state = str(connection.get("state") or HEALTH_UNKNOWN)
    if state in CONNECTED_HEALTH_STATES:
        return {"eligible": True, "state": state, "reason": None}
    label = connection.get("label") or access_path_key
    detail = connection.get("detail")
    suffix = f" ({detail})" if detail else ""
    if state == HEALTH_UNCONFIGURED:
        reason = f"{label} is not connected. Connect it in Settings › Models or pick a connected route."
    elif state == HEALTH_BROKEN:
        reason = f"{label} needs reconnecting{suffix}."
    else:
        reason = f"{label} status couldn't be checked{suffix}."
    return {"eligible": False, "state": state, "reason": reason}
