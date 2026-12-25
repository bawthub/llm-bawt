"""Long-lived Claude setup-token: inference fallback for the Claude login (TASK-2768).

``claude setup-token`` mints a year-long, inference-only OAuth token
(``user:inference``). It can't read ``/v1/usage``, so it never replaces the
full ``claude`` login. The Claude token broker hands it out only when that
login can't serve inference (missing, expired, or its refresh chain rejected),
so bots keep running while the usage meter waits for Reconnect.

Stored encrypted as ``provider_connection:claude-setup-token``. It owns no
access path: bots keep their ``anthropic-oauth`` endpoint, and only the
Claude broker reads this key, so the generic key broker doesn't serve it.
"""

from __future__ import annotations

import httpx

from .api_key import ApiKeyAdapter

_CHECK_URL = "https://api.anthropic.com/v1/models"
_ANTHROPIC_VERSION = "2023-06-01"
_OAUTH_BETA = "oauth-2025-04-20"


class ClaudeSetupTokenAdapter(ApiKeyAdapter):
    """The inference-only fallback token for the ``claude`` subscription login."""

    id = "claude-setup-token"
    label = "Claude long-lived token (fallback)"
    access_path_keys = ()
    billing_mode = "subscription"
    generic_broker = False

    @classmethod
    def _probe(cls, key: str) -> tuple[str | None, str | None]:
        if not key.startswith("sk-ant-oat"):
            return None, "This isn't a Claude setup-token (run `claude setup-token`)."
        try:
            resp = httpx.get(
                _CHECK_URL,
                headers={
                    "authorization": f"Bearer {key}",
                    "anthropic-version": _ANTHROPIC_VERSION,
                    "anthropic-beta": _OAUTH_BETA,
                },
                timeout=15.0,
            )
        except httpx.HTTPError as exc:
            return None, f"Anthropic unreachable: {type(exc).__name__}"
        if resp.status_code in (401, 403):
            return None, "Anthropic rejected the token"
        if resp.is_error:
            return None, f"Anthropic token check returned HTTP {resp.status_code}"
        org = str(resp.headers.get("anthropic-organization-id") or "").strip()
        return org or "claude-subscription", None


def setup_token() -> str | None:
    """The stored fallback token, or None when absent or unreadable."""
    try:
        from ..service.dependencies import get_service  # noqa: PLC0415

        return ClaudeSetupTokenAdapter(get_service().config).api_key()
    except Exception:  # noqa: BLE001 — store down or service not up: no fallback
        return None
