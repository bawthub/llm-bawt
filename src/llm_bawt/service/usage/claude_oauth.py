"""The app-owned Claude OAuth credential — single source for inference + usage.

TASK-635: there is ONE Claude login for the whole deployment. The app owns the
full-scope ``claudeAiOauth`` bundle (``user:inference`` + ``user:profile`` + …,
minted by the ``claude`` provider adapter's wizard login) and is the SOLE
refresher of its rotate-on-use refresh-token chain.

TASK-636: the bundle now lives in the **encrypted CredentialStore** (the
``provider_connection:claude`` row's ``secret_enc`` — Fernet, key from
LLM_BAWT_SECRET_KEY) instead of a host file. The DB row is the single source
of truth; consumers:

* the ``/v1/usage`` Claude adapter (same process — calls :func:`load_usage_token`),
* the claude-code bridge (broker endpoint ``GET /v1/providers/claude/token``
  on each native inference request — no token cache or credential bind mounts).

Renewal itself (one at a time, unsaved renewals, health, the background loop)
is :mod:`.rotating_login`, shared with the ChatGPT logins.

TASK-3033: a deployment may connect more than one Claude subscription. Each
account (``claude``, ``claude-2``, … — see :mod:`llm_bawt.claude_accounts`) is
its own encrypted row and its own :class:`ClaudeLogin`; every function takes
``provider`` (default ``claude``). The setup-token fallback belongs to the first
account only.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

from .rotating_login import RotatingLogin, keep_fresh, token_sha256

if TYPE_CHECKING:
    from ..providers.base import ConnectionRecord

logger = logging.getLogger(__name__)

# Same OAuth client the Claude CLI / bridge use for subscription refresh.
_OAUTH_TOKEN_URL = "https://platform.claude.com/v1/oauth/token"
_OAUTH_CLIENT_ID = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"

_PROVIDER_ID = "claude"
_SECRET_KEY = "claudeAiOauth"


class ClaudeLogin(RotatingLogin):
    """One Claude subscription login (the ``claudeAiOauth`` bundle)."""

    def __init__(self, provider: str) -> None:
        super().__init__(provider)
        self.label = self.event_name = provider

    def bundle_of(self, record: ConnectionRecord) -> dict | None:
        bundle = record.secret.get(_SECRET_KEY)
        return bundle if isinstance(bundle, dict) and bundle else None

    def to_record(self, bundle: dict, previous: ConnectionRecord | None) -> ConnectionRecord:
        from ..providers.base import (  # noqa: PLC0415 - import cycle
            AUTH_CLI_OAUTH,
            STATUS_CONNECTED,
            ConnectionRecord,
        )

        # The ~30-day session-lifetime warning keys off the login time
        # (providers/claude.py), so a renewal keeps it.
        connected_at = previous.connected_at if previous else None
        return ConnectionRecord(
            provider=self.provider,
            status=STATUS_CONNECTED,
            auth_method=AUTH_CLI_OAUTH,
            account=bundle.get("subscriptionType") or "claude-subscription",
            meta={
                "scopes": bundle.get("scopes") or [],
                "expires_at": bundle.get("expiresAt"),
                **({"connected_at": connected_at} if connected_at else {}),
            },
            secret={_SECRET_KEY: bundle},
            connected_at=connected_at,
        )

    def access_token(self, bundle: dict) -> str | None:
        return bundle.get("accessToken")

    def refresh_token(self, bundle: dict) -> str | None:
        return bundle.get("refreshToken")

    def seconds_left(self, bundle: dict) -> float:
        expires_at = bundle.get("expiresAt")
        return int(expires_at) / 1000 - time.time() if expires_at else float("inf")

    def exchange(self, bundle: dict) -> dict:
        scopes = bundle.get("scopes") or []
        resp = httpx.post(
            _OAUTH_TOKEN_URL,
            json={
                "grant_type": "refresh_token",
                "refresh_token": bundle["refreshToken"],
                "client_id": _OAUTH_CLIENT_ID,
                "scope": " ".join(scopes),
            },
            headers={"Content-Type": "application/json"},
            timeout=15.0,
        )
        if resp.is_error:
            detail = (resp.text or "").strip().replace("\n", " ")[:300]
            raise RuntimeError(f"Claude OAuth refresh failed ({resp.status_code}): {detail}")
        payload = resp.json()
        return {
            **bundle,
            "accessToken": payload["access_token"],
            "refreshToken": payload.get("refresh_token", bundle["refreshToken"]),
            "expiresAt": int(time.time() * 1000) + int(payload["expires_in"]) * 1000,
            "scopes": payload.get("scope", "").split() if payload.get("scope") else scopes,
        }


_logins: dict[str, ClaudeLogin] = {}
_logins_guard = threading.Lock()


def login(provider: str = _PROVIDER_ID) -> ClaudeLogin:
    """The one :class:`ClaudeLogin` for an account; each is its own chain."""
    with _logins_guard:
        if provider not in _logins:
            _logins[provider] = ClaudeLogin(provider)
        return _logins[provider]


# SHA-256 of a login access token that inference rejected and that a forced
# recovery could not replace (TASK-2768). While the login still holds that
# bearer, the broker serves the setup-token fallback without another 401 per
# request. Any refresh or Reconnect yields a new bearer, which clears it.
_rejected_access_sha256: str | None = None


@dataclass
class UsageToken:
    """Result of resolving the app-owned credential.

    ``state`` is one of:
      * ``ok``      — usable access token (``token`` set)
      * ``missing`` — no credential configured
      * ``stale``   — credential present but its access token has expired and
                      we couldn't refresh it
      * ``fallback`` — inference only: the login can't serve inference, so
                      ``token`` is the long-lived setup-token (TASK-2768)
    """

    token: str | None
    state: str
    expires_at: int | None = None


def get_access_token(
    *, force_refresh: bool = False, rejected_token_sha256: str | None = None,
    provider: str = _PROVIDER_ID,
) -> UsageToken:
    """Resolve the app-owned Claude access token.

    Refreshes when near expiry or forced. A reader recovering from a 401
    supplies the rejected token's SHA-256 so an already-rotated bundle is
    reused instead of revoking tokens held by other concurrent requests.
    """
    owner = login(provider)
    bundle = owner.current(force=force_refresh, rejected_token_sha256=rejected_token_sha256)
    token = owner.access_token(bundle) if bundle else None
    if not bundle or not token:
        return UsageToken(None, "missing")
    expired = owner.seconds_left(bundle) <= 0
    return UsageToken(token, "stale" if expired else "ok", bundle.get("expiresAt"))


def get_inference_token(
    *, force_refresh: bool = False, rejected_token_sha256: str | None = None,
    provider: str = _PROVIDER_ID,
) -> UsageToken:
    """The token the bridge should run inference on (TASK-2768).

    The full login whenever its bearer is current (``ok``) and inference
    hasn't rejected it; otherwise the stored long-lived setup-token, with
    state ``fallback``. A refresh failure alone never displaces a working
    login. The login's bearer counts as rejected only when a forced recovery
    for that exact bearer hands it back unchanged. Usage keeps reading
    :func:`get_access_token`, so the meter still shows Reconnect. Without a
    stored setup-token this returns exactly what :func:`get_access_token` does.

    The setup-token is the first account's: a later account (TASK-3033)
    serves exactly what :func:`get_access_token` returns for it.
    """
    if provider != _PROVIDER_ID:
        return get_access_token(
            force_refresh=force_refresh, rejected_token_sha256=rejected_token_sha256,
            provider=provider,
        )
    global _rejected_access_sha256
    from ..providers.claude_setup_token import setup_token  # noqa: PLC0415 — import cycle

    guessed = None
    if force_refresh and rejected_token_sha256 is None:
        # An older caller's forced recovery names no bearer. It always
        # refreshes; if the login comes back unchanged, answer this one call
        # with the fallback, but record nothing: the guess may be a newer
        # bearer inference never rejected.
        guessed = token_sha256((login().load() or {}).get("accessToken"))
    result = get_access_token(
        force_refresh=force_refresh, rejected_token_sha256=rejected_token_sha256,
    )
    token_sha = token_sha256(result.token)
    if force_refresh and rejected_token_sha256 and token_sha == rejected_token_sha256:
        _rejected_access_sha256 = token_sha
    if (
        result.state == "ok"
        and token_sha is not None
        and token_sha not in (_rejected_access_sha256, guessed)
    ):
        return result
    fallback = setup_token()
    if fallback:
        logger.info("Claude login can't serve inference (%s); using the setup-token", result.state)
        return UsageToken(fallback, "fallback")
    return result


def load_usage_token(provider: str = _PROVIDER_ID) -> UsageToken:
    """Legacy name used by the usage adapter — same resolution."""
    return get_access_token(provider=provider)


def bundle_status(provider: str = _PROVIDER_ID) -> dict:
    """Cleartext facts about the stored bundle (no tokens) — for honest UI status."""
    owner = login(provider)
    bundle = owner.load()
    if not bundle:
        return {"present": False}
    return {
        "present": True,
        "expired": owner.seconds_left(bundle) <= 0,
        "expires_at": bundle.get("expiresAt"),
        "scopes": bundle.get("scopes") or [],
        "subscription": bundle.get("subscriptionType"),
        **owner.health(),
    }


async def proactive_refresh_loop() -> None:
    """Keep every connected Claude account fresh. Started from the app lifespan."""
    await keep_fresh(lambda: [login(provider) for provider in _account_providers()])


def _account_providers() -> list[str]:
    """The first account plus every extra account in the catalog (TASK-3033)."""
    from ... import claude_accounts  # noqa: PLC0415
    from ..providers import claude_account_admin  # noqa: PLC0415

    try:
        extra = claude_account_admin.extra_account_numbers()
    except Exception as e:  # noqa: BLE001 — never stop refreshing the first account
        logger.warning("Could not list extra Claude accounts: %s", e)
        extra = []
    return [_PROVIDER_ID, *(claude_accounts.provider_id(n) for n in extra)]
