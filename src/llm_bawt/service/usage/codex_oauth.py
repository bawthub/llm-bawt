"""App-owned ChatGPT/codex OAuth bundle (TASK-636 Phase 2).

Mirrors the Claude credential model (TASK-635/636): the app is the SOLE owner
and refresher of the ChatGPT subscription OAuth bundle (the artifact ``codex
login`` produces). The bundle lives in the encrypted CredentialStore row
(``provider_connection:openai_chatgpt`` → ``secret_enc``, Fernet at rest).

Consumers:
* the proxy adapter ``OpenAIChatGPTAdapter`` in ``claude_code_bridge`` — reads
  tokens via the broker endpoint ``GET /v1/providers/openai_chatgpt/token``;
* the codex CLI in ``codex-bridge`` — reads a locally-materialized
  ``~/.codex/auth.json`` that the bridge writes from the broker response.

Neither consumer refreshes — the app owns the rotate-on-use refresh chain.
Renewal itself (one at a time, unsaved renewals, health, the background loop)
is :mod:`.rotating_login`, shared with the Claude logins.
"""

from __future__ import annotations

import base64
import json
import os
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import httpx

from .rotating_login import RotatingLogin, keep_fresh

if TYPE_CHECKING:
    from ..providers.base import ConnectionRecord

# ── Constants (lifted from codex-rs/login + proxy/adapters/openai_chatgpt.py) ──

CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
DEFAULT_REFRESH_URL = "https://auth.openai.com/oauth/token"
REFRESH_URL_ENV = "CODEX_REFRESH_TOKEN_URL_OVERRIDE"

_PROVIDER_ID = "openai_chatgpt"
_SECRET_KEY = "codex_auth"


class CodexToken:
    """Result of resolving the ChatGPT access token."""

    token: str | None
    account_id: str | None
    expires_at: float | None  # epoch seconds (JWT exp claim)
    state: str  # ok | missing | stale

    def __init__(
        self,
        token: str | None,
        account_id: str | None,
        expires_at: float | None = None,
        state: str = "ok",
    ) -> None:
        self.token = token
        self.account_id = account_id
        self.expires_at = expires_at
        self.state = state


def _jwt_exp(token: str) -> float | None:
    """Best-effort decode of a JWT's ``exp`` claim (seconds since epoch)."""
    try:
        payload_b64 = token.split(".")[1]
        payload_b64 += "=" * (-len(payload_b64) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload_b64))
        exp = claims.get("exp")
        return float(exp) if exp is not None else None
    except Exception:  # noqa: BLE001
        return None


def _bundle_expires_at(bundle: dict) -> float | None:
    """The access_token JWT exp (seconds), or None if undecodable."""
    token = (bundle.get("tokens") or {}).get("access_token") or ""
    return _jwt_exp(token)


class CodexLogin(RotatingLogin):
    """The ChatGPT subscription login ``codex login`` produces."""

    label = "ChatGPT/codex"
    event_name = "codex"

    def bundle_of(self, record: ConnectionRecord) -> dict | None:
        bundle = record.secret.get(_SECRET_KEY)
        return bundle if isinstance(bundle, dict) and bundle else None

    def to_record(self, bundle: dict, previous: ConnectionRecord | None) -> ConnectionRecord:
        from ..providers.base import (  # noqa: PLC0415 - import cycle
            AUTH_CLI_OAUTH,
            STATUS_CONNECTED,
            ConnectionRecord,
        )

        return ConnectionRecord(
            provider=self.provider,
            status=STATUS_CONNECTED,
            auth_method=(previous.auth_method if previous else None) or AUTH_CLI_OAUTH,
            account="chatgpt-subscription",
            meta={
                "auth_mode": bundle.get("auth_mode", "chatgpt"),
                "account_id": (bundle.get("tokens") or {}).get("account_id"),
                "last_refresh": bundle.get("last_refresh"),
            },
            secret={_SECRET_KEY: bundle},
            connected_at=previous.connected_at if previous else None,
        )

    def access_token(self, bundle: dict) -> str | None:
        return (bundle.get("tokens") or {}).get("access_token")

    def refresh_token(self, bundle: dict) -> str | None:
        return (bundle.get("tokens") or {}).get("refresh_token")

    def seconds_left(self, bundle: dict) -> float:
        exp = _bundle_expires_at(bundle)
        if exp is not None:
            return exp - time.time()
        # No readable expiry: assume an hour from the last refresh.
        try:
            issued = datetime.fromisoformat(
                (bundle.get("last_refresh") or "").replace("Z", "+00:00")).timestamp()
        except (AttributeError, TypeError, ValueError):
            return float("-inf")
        return issued + 3600 - time.time()

    def exchange(self, bundle: dict) -> dict:
        # Sync httpx: every caller runs this off the event loop.
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(os.getenv(REFRESH_URL_ENV) or DEFAULT_REFRESH_URL, json={
                "client_id": CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": self.refresh_token(bundle),
            })
        if resp.status_code != 200:
            raise RuntimeError(
                f"ChatGPT OAuth refresh failed ({resp.status_code}): {resp.text[:300]}"
            )
        payload = resp.json()
        renewed = {key: payload[key] for key in ("id_token", "access_token", "refresh_token")
                   if payload.get(key)}
        return {**bundle, "tokens": {**bundle["tokens"], **renewed},
                "last_refresh": datetime.now(timezone.utc).isoformat()}


#: The deployment's one ChatGPT subscription login.
login = CodexLogin(_PROVIDER_ID)


def get_access_token(
    *, force_refresh: bool = False, rejected_token_sha256: str | None = None,
) -> CodexToken:
    """Resolve the app-owned ChatGPT access token, renewed when near expiry.

    A reader recovering from a 401 passes ``force_refresh`` with the rejected
    token's SHA-256, so a login someone else already renewed is reused.
    """
    bundle = login.current(force=force_refresh, rejected_token_sha256=rejected_token_sha256)
    token = login.access_token(bundle) if bundle else None
    if not bundle or not token:
        return CodexToken(None, None, state="missing")
    exp = _bundle_expires_at(bundle)
    return CodexToken(
        token=token,
        account_id=bundle["tokens"].get("account_id"),
        expires_at=exp,
        state="stale" if exp is not None and exp <= time.time() else "ok",
    )


def refresh_health() -> dict:
    """Cleartext refresh-chain health for the provider health layer (no tokens)."""
    return login.health()


async def proactive_refresh_loop() -> None:
    """Keep the ChatGPT login fresh. Started from the app lifespan."""
    await keep_fresh(lambda: [login])
