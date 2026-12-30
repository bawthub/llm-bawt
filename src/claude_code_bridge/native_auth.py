"""Endpoint-aware credentials for native (non-proxy) Claude turns (TASK-1295).

The app resolves each agent turn to one catalog endpoint and sends its
``access_path`` key on ``chat.send``. A native turn talks to Anthropic
directly, and which credential it uses must follow that endpoint:

* ``anthropic-api``: the connected Anthropic API key from the app's API-key
  broker.
* ``anthropic-oauth``: the app-owned Claude subscription token from the Claude
  broker.

Both reach Anthropic only through the bridge's local gateway: the CLI gets a
placeholder and the gateway signs each request, so the real credential never
enters a process a bot's shell inherits from (TASK-4167, TASK-4889). With no
gateway the turn fails.

Both explicit routes overwrite every inherited auth and base-URL value, so a
parent environment or credentials file can't change the account or auth
mode, and both fail closed when their own credential is missing. Neither
substitutes the other credential. Only a command with no ``access_path`` at
all (a legacy producer) keeps the legacy behavior. A path that is unknown, or
that disagrees with the model's proxy routing, is an error.
"""

from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from typing import Callable, ClassVar

import llm_bawt.claude_accounts as claude_accounts
from llm_bawt.providers.account_numbers import numbered, provider_for_api_key_path, split

from ._bridge_helpers import _fetch_broker_token, _get_fresh_oauth_token
from .provider_key_broker import BrokerKeyError, BrokerKeyNotInstalled, fetch_provider_api_key
from llm_bawt.settings_locations import MODELS_SETTINGS

# What the CLI gets instead of the login when its requests go through the local
# gateway, which signs each one itself (proxy/claude_oauth.py). The CLI needs a
# token to start, and every Bash tool inherits it, so the real one stays out.
GATEWAY_LOGIN = "sk-ant-oat01-held-by-the-bridge-gateway"
GATEWAY_API_KEY = "sk-ant-api03-held-by-the-bridge-gateway"
#: The CLI wants some login on a proxy route too; the proxy ignores it.
PROXY_LOGIN = "proxy-routed"

# Every inherited value that selects the Claude CLI's auth mode, credential
# or upstream. Explicit routes set each one, so nothing leaks in from the
# bridge process environment (the SDK overlays ``options.env`` on os.environ).
AUTH_ENV_KEYS = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
)


class EndpointRouteError(RuntimeError):
    """``access_path`` is unknown or inconsistent with the model's routing."""


class NativeCredentialUnavailable(RuntimeError):
    """The selected endpoint's own credential is not available."""


class NativeAuthRoute(ABC):
    """How a native turn authenticates to Anthropic."""

    access_path: ClassVar[str | None]
    # Where the local gateway signs requests with this route's own credential.
    gateway_path: str
    # A credential failure on this route is the Claude subscription's, so
    # BawtHub may offer the Claude reconnect.
    claude_subscription: ClassVar[bool]

    @abstractmethod
    def env(self, *, force_refresh: bool, gateway_base_url: str | None) -> dict[str, str]:
        """The SDK env for one attempt. ``gateway_base_url`` is set only when
        the bridge runs the local gateway."""

    def _gateway_env(self, gateway_base_url: str | None, name: str, placeholder: str) -> dict[str, str]:
        """The env for a connected credential: a placeholder, signed by the gateway.

        Without the gateway the turn fails. Bots' shells inherit this env, so the
        credential itself never goes in it (TASK-4889).
        """
        if not gateway_base_url:
            raise NativeCredentialUnavailable(
                f"endpoint is {self.access_path} but this bridge's local proxy, which signs "
                "its requests, is not running; unset CLAUDE_CODE_BRIDGE_PROXY_DISABLED and "
                "restart the bridge"
            )
        return {**{key: "" for key in AUTH_ENV_KEYS}, name: placeholder, "ANTHROPIC_BASE_URL": gateway_base_url}

    # The Claude bearer this turn's previous attempt ran on. A forced retry
    # names it by digest so the broker judges that bearer, not whatever the
    # login holds by now (TASK-2768). One route instance serves one turn.
    _last_oauth_token: str | None = None

    def _rejected_digest(self, force_refresh: bool) -> str | None:
        if not (force_refresh and self._last_oauth_token):
            return None
        return hashlib.sha256(self._last_oauth_token.encode()).hexdigest()


class LegacyNativeRoute(NativeAuthRoute):
    """A command with no ``access_path`` using broker or legacy-file credentials."""

    access_path = None
    gateway_path = "/claude-oauth"
    claude_subscription = True

    def env(self, *, force_refresh: bool, gateway_base_url: str | None) -> dict[str, str]:
        # The SDK overlays this on the parent env: suppress a retired setup
        # token even when neither the broker nor a legacy file provides one.
        # The bridge's own API key, if it has one, stays available here only.
        env: dict[str, str] = {
            "CLAUDE_CODE_OAUTH_TOKEN": "",
            "ANTHROPIC_API_KEY": os.environ.get("ANTHROPIC_API_KEY", ""),
        }
        fresh_token = _get_fresh_oauth_token(
            force_refresh=force_refresh,
            rejected_token_sha256=self._rejected_digest(force_refresh),
        )
        if fresh_token:
            env["CLAUDE_CODE_OAUTH_TOKEN"] = GATEWAY_LOGIN if gateway_base_url else fresh_token
            self._last_oauth_token = fresh_token
        if gateway_base_url:
            env["ANTHROPIC_BASE_URL"] = gateway_base_url
        return env


class AnthropicOAuthRoute(NativeAuthRoute):
    """``anthropic-oauth[-N]``: an app-owned Claude subscription, broker only.

    TASK-3033: ``anthropic-oauth`` is the first subscription; ``-N`` selects
    account N, whose token the broker serves under ``account=N``.
    """

    access_path = "anthropic-oauth"
    claude_subscription = True

    def __init__(self, account: int = 1) -> None:
        self.account = account
        self.access_path = claude_accounts.access_path(account)  # type: ignore[misc]
        self.gateway_path = "/claude-oauth" + ("" if account == 1 else f"/account/{account}")

    def env(self, *, force_refresh: bool, gateway_base_url: str | None) -> dict[str, str]:
        # Broker only: the legacy credentials-file and env-token fallbacks may
        # belong to a different account than the connected subscription.
        token, _expires_at = _fetch_broker_token(
            force=force_refresh, rejected_token_sha256=self._rejected_digest(force_refresh),
            **({"account": self.account} if self.account != 1 else {}),
        )
        if not token:
            raise NativeCredentialUnavailable(
                f"endpoint is {self.access_path} but {claude_accounts.label(self.account)} "
                "is not connected (the app's Claude token broker returned nothing); "
                f"connect it in {MODELS_SETTINGS}"
            )
        self._last_oauth_token = token
        return self._gateway_env(gateway_base_url, "CLAUDE_CODE_OAUTH_TOKEN", GATEWAY_LOGIN)


class AnthropicApiKeyRoute(NativeAuthRoute):
    """``anthropic-api[-N]``: a connected Anthropic API key, broker only."""

    access_path = "anthropic-api"
    claude_subscription = False

    def __init__(self, number: int = 1) -> None:
        self.access_path = numbered("anthropic-api", number)  # type: ignore[misc]
        self.gateway_path = f"/anthropic-api/{number}"

    def env(self, *, force_refresh: bool, gateway_base_url: str | None) -> dict[str, str]:
        # Static key: a post-401 retry simply rereads the broker, which picks
        # up a rotated key. There is deliberately no env-key fallback.
        try:
            fetch_provider_api_key(provider_for_api_key_path(self.access_path))
        except BrokerKeyNotInstalled:
            raise NativeCredentialUnavailable(
                f"endpoint is {self.access_path} but its Anthropic API key is "
                "not connected; repoint the bot to anthropic-oauth or connect a key"
            ) from None
        except BrokerKeyError as exc:
            raise NativeCredentialUnavailable(
                f"endpoint is {self.access_path} but its key is unavailable: {exc}"
            ) from exc
        return self._gateway_env(gateway_base_url, "ANTHROPIC_API_KEY", GATEWAY_API_KEY)


NATIVE_ROUTES: dict[str, Callable[[], NativeAuthRoute]] = {
    AnthropicApiKeyRoute.access_path: AnthropicApiKeyRoute,  # type: ignore[dict-item]
    AnthropicOAuthRoute.access_path: AnthropicOAuthRoute,  # type: ignore[dict-item]
}


def resolve_native_route(
    access_path: str | None,
    *,
    proxy_provider: str | None,
    access_path_provider: str | None = None,
) -> NativeAuthRoute | None:
    """The native auth route for a turn, or ``None`` for a proxy-routed turn.

    ``proxy_provider`` is the proxy adapter the model is routed to (its
    ``<provider>/`` prefix), or None when the bridge sends it to Anthropic.
    ``access_path_provider`` is the proxy provider the app derived from the
    same catalog access path; the bridge can't derive it from the key alone
    because access paths are catalog rows, not a fixed set.

    Trust contract (TASK-1295): ``(access_path, access_path_provider)`` is one
    catalog-issued pair, written together from one endpoint row
    (``ModelCatalog._dispatch_config``, forwarded as a unit by
    ``service.core``). The bridge has no catalog, so it does not check that a
    proxy path exists. It checks that the pair is consistent with how the model
    is routed. On a proxy turn the path selects no credential (the model's
    adapter does), so an inconsistent pair is the failure that matters.

    Raises ``EndpointRouteError`` when an explicit ``access_path`` doesn't
    match how the model is routed: a native path on a proxy-prefixed model or
    paired with a proxy provider, a proxy path with no provider or another
    provider's prefix, or a non-native path on a model the bridge would send
    to Anthropic.
    """
    if access_path is None:
        return None if proxy_provider else LegacyNativeRoute()
    if not access_path:
        raise EndpointRouteError("access_path is present but blank")
    native = NATIVE_ROUTES.get(access_path)
    account = claude_accounts.account_number_for_access_path(access_path)
    if native is None and account is not None:
        native = lambda: AnthropicOAuthRoute(account)  # noqa: E731
    extra_key = split(access_path, (AnthropicApiKeyRoute.access_path,))
    if native is None and extra_key is not None:
        native = lambda: AnthropicApiKeyRoute(extra_key[1])  # noqa: E731
    if proxy_provider:
        if native is not None:
            raise EndpointRouteError(
                f"access_path {access_path!r} is a native Anthropic endpoint "
                "but the model is proxy-routed"
            )
        if access_path_provider != proxy_provider:
            raise EndpointRouteError(
                f"access_path {access_path!r} routes to proxy provider "
                f"{access_path_provider!r} but the model is routed to "
                f"{proxy_provider!r}; refusing to guess a credential"
            )
        return None
    if native is None:
        raise EndpointRouteError(
            f"access_path {access_path!r} is not a native Anthropic endpoint "
            "and the model is not proxy-routed; refusing to guess a credential"
        )
    if access_path_provider:
        raise EndpointRouteError(
            f"access_path {access_path!r} is a native Anthropic endpoint but is "
            f"paired with proxy provider {access_path_provider!r}"
        )
    return native()
