"""Home Assistant URL and token, only from the encrypted store (TASK-1681).

The ``integration_connection:home-assistant`` record (the Integrations
credentials form, shared with BawtHub's weather card) is authoritative.
Legacy URL/token settings are not a credential source, even without a row.

A record that exists but can't be used (disconnected, undecryptable, store
down) raises :class:`ConnectionUnavailable` and never falls back to env: a
disconnect must not bring an old token back. Disconnect therefore keeps a
credential-free ``disconnected`` record (``keeps_disconnected_record``).

Resolve per operation, not once per process, so a saved or rotated token is
used without a restart.
"""

from __future__ import annotations

from dataclasses import dataclass

from llm_bawt.service.connection_secrets import integration_spec, read_connection

INTEGRATION_ID = "home-assistant"
_MCP_PATH = "/api/mcp"


@dataclass(frozen=True)
class HACredentials:
    base_url: str  # without a trailing slash or /api/mcp
    token: str

    @property
    def mcp_url(self) -> str:
        return self.base_url + _MCP_PATH

    def __repr__(self) -> str:  # never show the token
        return f"HACredentials(base_url={self.base_url!r}, token=<set>)"


def _base_url(url: str) -> str:
    return url.strip().rstrip("/").removesuffix(_MCP_PATH).rstrip("/")


def _stored(config):
    """The usable record, ``None`` when none exists; raises when unusable."""
    return read_connection(config, "integration", INTEGRATION_ID, integration_spec(INTEGRATION_ID))


def check_stored_connection(config) -> bool:
    """Whether a usable record exists (``False`` when none does).

    Raises :class:`ConnectionUnavailable` for a record that exists but
    can't be used, so env-only clients (the legacy MCP server) stay off after
    a disconnect, the same as the native readers.
    """
    return _stored(config) is not None


def resolve_ha_credentials(config) -> HACredentials | None:
    """The Home Assistant credentials to use now, or ``None`` when none are set."""
    found = _stored(config)
    if found is not None:
        return HACredentials(_base_url(found.meta["url"]), found.secret["token"].strip())
    return None


__all__ = [
    "HACredentials",
    "INTEGRATION_ID",
    "check_stored_connection",
    "resolve_ha_credentials",
]
