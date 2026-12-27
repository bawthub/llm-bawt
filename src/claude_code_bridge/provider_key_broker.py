"""Read a provider's API key from the app's generic API-key broker (TASK-1295).

The app keeps connected provider keys encrypted in its CredentialStore and
serves them at ``GET /v1/providers/<provider_id>/token`` (TASK-825). Bridge
consumers ask on every use, so rotation and disconnects are visible
immediately; nothing is cached here or in the proxy adapters.

``BrokerKeyNotInstalled`` (HTTP 503) is the only outcome a caller may treat
as "no DB connection exists"; every other failure is a distinct error so it
is never masked by a fallback credential.
"""

from __future__ import annotations

import logging
import os

import httpx

from agent_bridge import bridge_token
from llm_bawt.providers.account_numbers import api_key_provider, provider_for_api_key_path
from llm_bawt.settings_locations import MODELS_SETTINGS

from .broker_http import broker_get

logger = logging.getLogger(__name__)

BROKER_TIMEOUT_S = 15.0


class BrokerKeyError(RuntimeError):
    """The broker could not supply a key (unreachable, refused, malformed)."""

    #: The HTTP status this failure amounts to for the caller.
    status_code = 503

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = status_code


class BrokerKeyNotInstalled(BrokerKeyError):
    """The broker answered 503: no key is connected for this provider."""

    status_code = 401


def broker_response(provider_id: str, *, wait_s: float | None = 0) -> httpx.Response:
    """The broker's raw answer for ``provider_id`` (also read by the cutover probe).

    Raises ``BrokerKeyError`` when ``LLM_BAWT_API_URL`` is unset and lets
    ``httpx.HTTPError`` through on a transport failure. The probe's read never
    waits for a restarting app; turns pass ``wait_s=None`` for the default wait.
    """
    api_url = (os.environ.get("LLM_BAWT_API_URL") or "").rstrip("/")
    if not api_url:
        raise BrokerKeyError(
            f"LLM_BAWT_API_URL not set — cannot reach the {provider_id} API-key broker"
        )
    return broker_get(
        f"{api_url}/v1/providers/{provider_id}/token",
        headers=bridge_token.headers(),
        timeout=BROKER_TIMEOUT_S,
        wait_s=wait_s,
    )


def fetch_provider_api_key(provider_id: str) -> str:
    """Return the connected key for ``provider_id`` or raise ``BrokerKeyError``."""
    try:
        response = broker_response(provider_id, wait_s=None)
    except httpx.HTTPError as exc:
        raise BrokerKeyError(f"{provider_id} API-key broker unreachable: {exc}") from exc
    if response.is_error:
        detail = (response.text or "")[:200]
        if response.status_code == 503:
            raise BrokerKeyNotInstalled(f"no {provider_id} API key is connected ({detail})")
        raise BrokerKeyError(
            f"{provider_id} API-key broker returned {response.status_code}: {detail}",
            response.status_code,
        )
    try:
        key = (response.json() or {}).get("access_token")
    except ValueError as exc:
        raise BrokerKeyError(f"{provider_id} API-key broker returned invalid JSON") from exc
    if not key:
        raise BrokerKeyError(f"{provider_id} API-key broker returned no key")
    logger.info("Fetched %s API key from app broker", provider_id)
    return str(key)


def key_provider(provider_id: str, access_path: str | None) -> str:
    """Whose key pays for a request: ``provider_id``, or one of its extra keys.

    A request on ``openai-responses-2`` is paid by the provider's second key,
    ``openai-api-2``. A turn's path rides on every request it makes, so a
    subagent on another provider sees a path that isn't its own: it uses that
    provider's first key.
    """
    owner = provider_for_api_key_path(access_path)
    found = api_key_provider(owner)
    return owner if owner and found and found[0] == provider_id else provider_id


def provider_api_key(
    provider_id: str, label: str, *, legacy_envs: tuple[str, ...] = (),
    access_path: str | None = None,
) -> str:
    """The key a proxy adapter sends upstream; a ``BrokerKeyError`` names ``label``.

    Only the broker's "nothing stored" answer lets a legacy env key apply. Any
    other broker failure (a disconnected or unreadable connection, the store
    down, the app unreachable) is raised, so a stale env key can't mask it.
    ``access_path`` is the turn's endpoint; it picks among a provider's keys.
    Blocking I/O; async callers run it off the event loop.
    """
    paid_by = key_provider(provider_id, access_path)
    if paid_by != provider_id:
        # An environment key can only stand in for the first key.
        legacy_envs = ()
    try:
        return fetch_provider_api_key(paid_by)
    except BrokerKeyNotInstalled:
        pass
    except BrokerKeyError as exc:
        raise BrokerKeyError(f"{label} API key unavailable: {exc}", exc.status_code) from exc
    for env in legacy_envs:
        key = os.getenv(env)
        if key:
            logger.warning(
                "Using %s from the bridge environment because no %s key "
                "is stored in the app (legacy)", env, label,
            )
            return key
    raise BrokerKeyNotInstalled(f"{label} API key required: connect it in {MODELS_SETTINGS}.")
