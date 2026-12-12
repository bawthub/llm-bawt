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

One-time cutover: on first load, if the DB row has no bundle but the legacy
file exists (:func:`claude_credentials_path`), the file is imported into the
DB — so existing deployments switch over with zero re-login.

Refresh is serialized behind a process-wide lock and re-checks freshness after
acquiring it, so concurrent callers (usage fetch, broker endpoint, proactive
loop) can never race the single-use refresh token. A proactive background loop
(:func:`proactive_refresh_loop`, started from the app lifespan) refreshes at
``expiresAt - buffer`` so the access token never lapses even when idle.

TASK-3033: a deployment may connect more than one Claude subscription. Each
account (``claude``, ``claude-2``, … — see :mod:`llm_bawt.claude_accounts`) is
its own encrypted row with its own lock, refresh outcome and pending rotation;
every function takes ``provider`` (default ``claude``). The legacy-file import
and the setup-token fallback belong to the first account only.

``CLAUDE_USAGE_CREDENTIALS_MODE=shared`` is obsolete: the app owns the row and
is always the refresher. The legacy file, when it exists, is only ever READ
(once, for the migration import) — never written.

The bundle is the standard wrapper ``{"claudeAiOauth": {...}}`` on disk; in the
DB secret it is stored as the bare bundle (``accessToken``/``refreshToken``/
``expiresAt``/``scopes``/…).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from . import credential_events

logger = logging.getLogger(__name__)

# Same OAuth client the Claude CLI / bridge use for subscription refresh.
_OAUTH_TOKEN_URL = "https://platform.claude.com/v1/oauth/token"
_OAUTH_CLIENT_ID = "9d1c250a-e61b-44d9-88ed-5944d1962f5e"
_REFRESH_BUFFER_MS = 5 * 60 * 1000
# Proactive loop: check cadence + how early before expiry we refresh. The
# refresh window is deliberately wider than the on-demand buffer so the loop
# (not a request) is what normally performs the refresh.
_PROACTIVE_CHECK_S = 300.0
_PROACTIVE_BUFFER_MS = 20 * 60 * 1000

_PROVIDER_ID = "claude"
_SECRET_KEY = "claudeAiOauth"

# Serializes refresh across the usage fetch, the broker endpoint, and the
# proactive loop — the refresh token is single-use, so two concurrent
# refreshes would invalidate each other (the exact race TASK-635 exists to
# prevent). One lock per account: accounts are independent chains.
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()

# Refresh-outcome tracking (TASK-637) — the invisible-failure fix. The app is
# the SOLE refresher (TASK-635), so module-level state is authoritative for
# this process. When refresh starts failing while the access token is still
# valid, there is up to ~expiresAt of runway — these fields let the health
# layer surface that warning window instead of burying it in logs.
# provider -> {"ok_at", "error", "error_at"} (epoch ms / text).
_OUTCOMES: dict[str, dict] = {}

# A rotated bundle whose DB save failed (TASK-2267). The provider has already
# consumed the refresh token still in the DB, so this bundle is the only valid
# one: it is used in place of the DB bundle and its save is retried, while the
# DB row still holds the refresh token it replaced (a reconnect or disconnect
# meanwhile drops it). Process memory only; not crash-proof.
# provider -> (consumed refresh token, rotated bundle)
_pending: dict[str, tuple[str, dict]] = {}


def _lock(provider: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(provider, threading.Lock())


# Back-compat name for the first account's lock.
_REFRESH_LOCK = _lock(_PROVIDER_ID)

# Migration import runs at most once per process.
_migrated = False

# SHA-256 of a login access token that inference rejected and that a forced
# recovery could not replace (TASK-2768). While the login still holds that
# bearer, the broker serves the setup-token fallback without another 401 per
# request. Any refresh or Reconnect yields a new bearer, which clears it.
_rejected_access_sha256: str | None = None


def _record_refresh_outcome(error: str | None, *, provider: str = _PROVIDER_ID) -> None:
    state = _OUTCOMES.setdefault(provider, {"ok_at": None, "error": None, "error_at": None})
    was_failing = state["error"] is not None
    now = int(time.time() * 1000)
    if error is None:
        state.update(ok_at=now, error=None, error_at=None)
    else:
        state.update(error=error[:300], error_at=now)
    if was_failing != (error is not None):
        # Provider health reads this without a credential write: publish the flip.
        from llm_bawt.service.health_changes import publish
        publish("refresh-outcome")


def refresh_health(provider: str = _PROVIDER_ID) -> dict:
    """Cleartext refresh-chain health for the provider health layer (no tokens)."""
    state = _OUTCOMES.get(provider) or {}
    return {
        "last_refresh_at": state.get("ok_at"),
        "last_refresh_error": state.get("error"),
        "last_refresh_error_at": state.get("error_at"),
    }


def claude_credentials_path() -> Path:
    """The LEGACY app-owned Claude credential bundle file (migration source).

    TASK-636: no longer the source of truth — the encrypted DB row is. This
    path is only ever read (one-time import on first load) and kept so older
    docs/scripts still resolve. ``CLAUDE_CREDENTIALS_PATH`` /
    ``CLAUDE_USAGE_CREDENTIALS_PATH`` env overrides honored for the import.
    """
    override = os.getenv("CLAUDE_CREDENTIALS_PATH") or os.getenv(
        "CLAUDE_USAGE_CREDENTIALS_PATH"
    )
    if override:
        return Path(override)
    return Path.home() / ".config" / "llm-bawt" / "claude-usage-credentials.json"


# Backwards-compatible alias — existing callers/docs use the usage-era name.
usage_credentials_path = claude_credentials_path


def credentials_mode() -> str:
    """Legacy knob — always ``owned`` now (the app owns the DB row)."""
    return "owned"


# Backwards-compatible private alias (internal callers use _mode()).
_mode = credentials_mode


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


# ── DB-backed bundle storage (CredentialStore) ───────────────────────


def _credential_store():
    """The app's CredentialStore, or None when the service isn't up yet."""
    try:
        from ..dependencies import get_service  # noqa: PLC0415

        from ..providers.base import CredentialStore  # noqa: PLC0415

        return CredentialStore(get_service().config)
    except Exception:  # noqa: BLE001 — service not initialized (CLI contexts)
        return None


def _read_file_bundle() -> dict | None:
    """Read the legacy bundle file (wrapper or bare form). Never writes."""
    path = claude_credentials_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to read legacy Claude credential %s: %s", path, e)
        return None
    if not isinstance(data, dict):
        return None
    bundle = data.get("claudeAiOauth")
    if bundle is None and data.get("accessToken"):
        bundle = data
    return bundle if isinstance(bundle, dict) else None


def _load(*, provider: str = _PROVIDER_ID) -> tuple[dict, dict | None]:
    """Return (raw_record_json, oauth_bundle), preferring an unsaved rotation.

    Never clears ``_pending``: a reader's DB snapshot may be stale, so only the
    locked save path (:func:`_persist_rotated`) decides a pending bundle is done.
    """
    pending = _pending.get(provider)
    raw, bundle = _load_db(provider=provider)
    if pending is not None and bundle and bundle.get("refreshToken") == pending[0]:
        return raw, pending[1]
    return raw, bundle


def _persist_rotated(
    raw: dict, consumed: str | None, rotated: dict, *, provider: str = _PROVIDER_ID,
) -> bool:
    """Save a rotated bundle; on failure keep it pending and report degraded.

    The save is conditional on the DB row still holding ``consumed`` (checked
    under a row lock), so a reconnect or disconnect that landed meanwhile wins
    and the stale rotation is dropped. Returns True when nothing is left
    pending. Caller holds the account's lock.
    """
    try:
        saved = _save(raw, rotated, expect_refresh_token=consumed, provider=provider)
    except Exception as e:  # noqa: BLE001
        logger.warning("Refreshed Claude token (%s) but could not persist to DB; keeping it in memory and retrying: %s", provider, e)
        if consumed:
            _pending[provider] = (consumed, rotated)
        _record_refresh_outcome(f"rotated token not yet saved: {e}", provider=provider)
        return False
    _pending.pop(provider, None)
    if not saved:
        logger.warning("Claude credential %s changed during refresh (reconnect or disconnect); dropping rotated bundle", provider)
    _record_refresh_outcome(None, provider=provider)
    return True


def _retry_pending_save(*, provider: str = _PROVIDER_ID) -> bool:
    """Retry saving an unsaved rotation. Returns True when nothing is pending."""
    with _lock(provider):
        pending = _pending.get(provider)
        if pending is None:
            return True
        raw, _ = _load_db(provider=provider)
        return _persist_rotated(raw, pending[0], pending[1], provider=provider)


def _load_db(*, provider: str = _PROVIDER_ID) -> tuple[dict, dict | None]:
    """Return (raw_record_json, oauth_bundle). bundle is None if absent.

    Source of truth is the DB row; the first load imports the legacy file
    into the DB when the row has no bundle (one-time cutover, TASK-636).
    """
    global _migrated
    first = provider == _PROVIDER_ID
    store = _credential_store()
    if store is None or not store.available:
        # Service down / no DB — fall back to the legacy file read-only so
        # CLI contexts keep working (first account only).
        return {}, _read_file_bundle() if first else None

    record = store.load(provider)
    raw = record.public() if record else {}
    bundle = None
    if record:
        candidate = record.secret.get(_SECRET_KEY)
        if isinstance(candidate, dict):
            bundle = candidate

    if bundle is None and first and not _migrated:
        _migrated = True
        legacy = _read_file_bundle()
        if legacy:
            try:
                _save(raw, legacy)
                logger.info(
                    "Migrated legacy Claude credential file into the encrypted DB store"
                )
                bundle = legacy
            except Exception as e:  # noqa: BLE001
                logger.warning("Claude credential DB migration failed: %s", e)
    return raw, bundle


def _save(
    raw: dict, bundle: dict, *, expect_refresh_token: str | None = None,
    provider: str = _PROVIDER_ID,
) -> bool:
    """Persist the bundle to the DB row (the only write path, TASK-636).

    With ``expect_refresh_token``, saves only if the row still holds that
    refresh token (atomic under a row lock); returns False when it does not.
    """
    store = _credential_store()
    if store is None or not store.available:
        raise RuntimeError("CredentialStore unavailable — cannot persist Claude bundle")
    from ..providers.base import (  # noqa: PLC0415
        AUTH_CLI_OAUTH,
        STATUS_CONNECTED,
        ConnectionRecord,
    )

    record = ConnectionRecord(
        provider=provider,
        status=STATUS_CONNECTED,
        auth_method=AUTH_CLI_OAUTH,
        account=bundle.get("subscriptionType") or "claude-subscription",
        meta={
            "scopes": bundle.get("scopes") or [],
            "expires_at": bundle.get("expiresAt"),
            # Preserve the wizard login timestamp across refreshes — the
            # ~30-day session-lifetime warning keys off it (providers/claude.py).
            **(
                {"connected_at": raw["connected_at"]}
                if raw.get("connected_at")
                else {}
            ),
        },
        secret={_SECRET_KEY: bundle},
        connected_at=raw.get("connected_at"),
    )
    if expect_refresh_token is None:
        store.save(record)
        return True

    def _holds_expected(current) -> bool:
        current_bundle = (current.secret or {}).get(_SECRET_KEY) if current else None
        return isinstance(current_bundle, dict) and current_bundle.get("refreshToken") == expect_refresh_token

    return store.save_if(record, _holds_expected)


def _expired(expires_at: int | None, *, buffer_ms: int = 0) -> bool:
    if not expires_at:
        return False
    return (int(time.time() * 1000) + buffer_ms) >= int(expires_at)


def _refresh_upstream(bundle: dict) -> dict:
    """Exchange the refresh token upstream. Caller must hold _REFRESH_LOCK."""
    refresh_token = bundle.get("refreshToken")
    if not refresh_token:
        raise RuntimeError("Claude credential has no refreshToken")
    scopes = bundle.get("scopes") or []
    resp = httpx.post(
        _OAUTH_TOKEN_URL,
        json={
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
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
        "refreshToken": payload.get("refresh_token", refresh_token),
        "expiresAt": int(time.time() * 1000) + int(payload["expires_in"]) * 1000,
        "scopes": payload.get("scope", "").split() if payload.get("scope") else scopes,
    }


def _refresh_serialized(
    *, buffer_ms: int, force: bool = False, rejected_token_sha256: str | None = None,
    provider: str = _PROVIDER_ID,
) -> dict | None:
    """Refresh + persist the bundle under the lock.

    Re-loads inside the lock and skips the upstream call if another caller
    already refreshed while we waited. Returns the current bundle (refreshed
    or not), or None if no bundle exists. Raises on upstream refresh failure.
    """
    with _lock(provider):
        raw, bundle = _load(provider=provider)
        if not bundle:
            return None
        # A 401 refers to the token used by ONE request, not necessarily the
        # current bundle. Compare under the same lock as rotation: concurrent
        # rejected-A callers must reuse B, not each rotate B -> C -> D.
        if force and rejected_token_sha256:
            current_hash = hashlib.sha256(
                str(bundle.get("accessToken") or "").encode()
            ).hexdigest()
            if current_hash != rejected_token_sha256:
                force = False
        pending = _pending.get(provider)
        if pending is not None and bundle is pending[1]:
            # Still unsaved: retry the save before anything else.
            _persist_rotated(raw, pending[0], bundle, provider=provider)
        if not force and not _expired(bundle.get("expiresAt"), buffer_ms=buffer_ms):
            return bundle  # someone else refreshed while we waited
        pending = _pending.get(provider)
        consumed = pending[0] if pending is not None and bundle is pending[1] else bundle.get("refreshToken")
        try:
            refreshed = _refresh_upstream(bundle)
        except Exception as e:  # noqa: BLE001 — record then re-raise for callers
            _record_refresh_outcome(str(e), provider=provider)
            credential_events.record(provider, credential_events.REFRESH_FAILED)
            raise
        # Health stays degraded until the rotated bundle is saved.
        _persist_rotated(raw, consumed, refreshed, provider=provider)
        logger.info("Refreshed Claude OAuth token (%s)", provider)
        credential_events.record(provider, credential_events.REFRESHED)
        return refreshed


def get_access_token(
    *, force_refresh: bool = False, rejected_token_sha256: str | None = None,
    provider: str = _PROVIDER_ID,
) -> UsageToken:
    """Resolve the app-owned Claude access token.

    Refreshes when near expiry or forced. A reader recovering from a 401
    supplies the rejected token's SHA-256 so an already-rotated bundle is
    reused instead of revoking tokens held by other concurrent requests.
    """
    raw, bundle = _load(provider=provider)
    if not bundle:
        return UsageToken(None, "missing")

    expired = _expired(bundle.get("expiresAt"))
    needs = force_refresh or _expired(bundle.get("expiresAt"), buffer_ms=_REFRESH_BUFFER_MS)
    if needs:
        try:
            bundle = _refresh_serialized(
                buffer_ms=_REFRESH_BUFFER_MS, force=force_refresh,
                rejected_token_sha256=rejected_token_sha256, provider=provider,
            ) or bundle
            expired = _expired(bundle.get("expiresAt"))
        except Exception as e:  # noqa: BLE001 — fall back to existing token
            logger.warning("Failed to refresh Claude token (%s): %s", provider, e)
            expired = _expired(bundle.get("expiresAt"))

    token = bundle.get("accessToken")
    if not token:
        return UsageToken(None, "missing")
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

    def digest(token: str | None) -> str | None:
        return hashlib.sha256(token.encode()).hexdigest() if token else None

    guessed = None
    if force_refresh and rejected_token_sha256 is None:
        # An older caller's forced recovery names no bearer. It always
        # refreshes; if the login comes back unchanged, answer this one call
        # with the fallback, but record nothing: the guess may be a newer
        # bearer inference never rejected.
        _, before = _load()
        guessed = digest((before or {}).get("accessToken"))
    result = get_access_token(
        force_refresh=force_refresh, rejected_token_sha256=rejected_token_sha256,
    )
    token_sha = digest(result.token)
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
    _, bundle = _load(provider=provider)
    if not bundle:
        return {"present": False}
    return {
        "present": True,
        "expired": _expired(bundle.get("expiresAt")),
        "expires_at": bundle.get("expiresAt"),
        "scopes": bundle.get("scopes") or [],
        "subscription": bundle.get("subscriptionType"),
        "mode": _mode(),
        **refresh_health(provider),
    }


async def proactive_refresh_loop() -> None:
    """Keep the bundle fresh forever — refresh at expiresAt - buffer.

    Started from the app lifespan. Sleeps only when no bundle exists yet.
    Failures are logged and retried next tick; the on-demand path in
    :func:`get_access_token` remains the backstop.
    """
    logger.info("Claude credential proactive refresh loop started (DB store)")
    while True:
        for provider in await asyncio.to_thread(_account_providers):
            try:
                await asyncio.to_thread(_retry_pending_save, provider=provider)
                # TASK-2814: _load reads the DB (and can wait on a pool checkout).
                _, bundle = await asyncio.to_thread(_load, provider=provider)
                if bundle and _expired(bundle.get("expiresAt"), buffer_ms=_PROACTIVE_BUFFER_MS):
                    await asyncio.to_thread(
                        _refresh_serialized, buffer_ms=_PROACTIVE_BUFFER_MS, provider=provider,
                    )
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                logger.warning("Proactive Claude token refresh failed for %s (will retry): %s", provider, e)
        await asyncio.sleep(_PROACTIVE_CHECK_S)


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
