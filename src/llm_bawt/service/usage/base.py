"""Provider usage-adapter interface.

A ``UsageAdapter`` knows how to fetch ONE provider's subscription usage and
map it into the canonical :class:`ProviderUsage`. Each adapter is free to
source its data however it needs — a direct OAuth call (Claude), a static API
key (z.ai), or an RPC to the bridge that owns the credential (codex) — the
registry and the HTTP route don't care.

Adapters must NOT raise for *expected* failure modes (missing credential,
upstream 403/429); they return a ``ProviderUsage`` with the appropriate
``status`` so the UI can render it. Raising is reserved for genuinely
unexpected errors, which the registry catches and turns into a stale/error
snapshot.
"""

from __future__ import annotations

import contextlib
import time
from abc import ABC, abstractmethod
from datetime import datetime

from ...providers.account_numbers import numbered
from .balance import BALANCE_ANCHOR
from .canonical import ProviderUsage


class UsageAdapter(ABC):
    provider: str = ""             # canonical provider id
    display_name: str = ""         # human label
    backend: str | None = None     # owning agent backend, if any
    access_path_keys: tuple[str, ...] = ()  # exact catalog paths this report covers
    kind: str = "subscription_windows"
    # Prepaid credit (see usage.balance): "anchor" = user-entered amount counted
    # down per turn; "provider" = the provider's balance API; None = no balance.
    balance_mode: str | None = None
    # Seconds a successful report is reused; None = LLM_BAWT_USAGE_CACHE_TTL.
    report_ttl: float | None = None
    # providers.registry id of the key or login this report belongs to. Set it on
    # a provider that can have several: each further one is ``type(self)(number)``.
    connection_id: str = ""
    number: int = 1

    def __init__(self, number: int = 1) -> None:
        if number != 1:
            self.number = number
            self.provider = numbered(self.provider, number)
            self.connection_id = numbered(self.connection_id, number)
            self.access_path_keys = tuple(numbered(key, number) for key in self.access_path_keys)

    @abstractmethod
    async def fetch(self) -> ProviderUsage:
        """Return a fresh canonical snapshot. May be slow (external call)."""
        raise NotImplementedError

    def credential_connected_at(self, connection=None) -> datetime | None:
        """When the billed credential was last connected; an older anchor is void.

        Read on the database ``connection`` when the caller holds one."""
        return None

    def key_connected(self) -> bool:
        """A pay-per-token key is connected, so its card shows without a chat model."""
        return False

    def anchored_balance_row(self, store):
        """Read the live anchor; dual-source adapters may reconcile ledger gaps."""
        return store.read(self.provider)

    @contextlib.contextmanager
    def pinned_balance_mode(self, mode: str | None):
        """Serve ``balance_mode`` as ``mode`` inside this block (TASK-3293).

        Adapters whose mode needs a database read pin the value read once off
        the event loop, so the report path never repeats that read on the loop.
        """
        yield

    def capabilities(self) -> dict[str, bool]:
        """Balance capability flags every report of this adapter carries."""
        return {"balance_supported": bool(self.balance_mode),
                "manual_balance_supported": self.balance_mode == BALANCE_ANCHOR}

    def report_identity(self):
        """Optional source identity: never reuse a report across source/account changes.

        Most providers have one fixed source. Dual manual/native reporters can
        return a non-secret credential fingerprint, read on each request.
        """
        return None

    # -- helpers for subclasses ------------------------------------------

    def _base(self, **overrides) -> ProviderUsage:
        """Build a ProviderUsage pre-filled with this adapter's identity.

        Every report, including the registry's fetch-error report, is built here.
        """
        fields = dict(
            provider=self.provider,
            display_name=self.display_name,
            backend=self.backend,
            kind=self.kind,
            fetched_at=int(time.time()),
            **self.capabilities(),
        )
        fields.update(overrides)
        return ProviderUsage(**fields)
