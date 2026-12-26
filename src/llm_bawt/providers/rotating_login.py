"""One app-owned OAuth login whose refresh token works once.

The provider invalidates a refresh token the moment it is used, so every login
of this kind needs the same care, and gets it here:

* one refresh at a time, re-reading the stored login after waiting;
* a caller recovering from a 401 names the rejected token by SHA-256, so
  callers that all lost the same token share one renewal;
* a renewed login whose save failed stays in use and is saved again. The
  stored refresh token is already spent, so losing it means signing in again;
* a save lands only while the row still holds the refresh token it replaces,
  so a reconnect or disconnect meanwhile wins;
* a refresh that just failed is not repeated per request;
* the outcome is kept for provider health.

A provider subclasses :class:`RotatingLogin` with what its bundle looks like
and how to exchange its refresh token.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from . import credential_events
from .failed_refresh import FailedRefreshes

if TYPE_CHECKING:
    from .base import ConnectionRecord, CredentialStore

logger = logging.getLogger(__name__)

#: Renew on demand this long before expiry.
REFRESH_BUFFER_S = 5 * 60.0
#: The background loop renews earlier than that, so it (not a request) is what
#: normally does the renewal.
PROACTIVE_BUFFER_S = 20 * 60.0
PROACTIVE_CHECK_S = 300.0


def token_sha256(token: str | None) -> str | None:
    """How a caller names a token without sending it."""
    return hashlib.sha256(token.encode()).hexdigest() if token else None


class RotatingLogin(ABC):
    """One stored login. The app holds a single instance per login."""

    #: Name shown in logs.
    label: str
    #: Name in credential events and alerts; None records none.
    event_name: str | None = None

    def __init__(self, provider: str) -> None:
        self.provider = provider
        self._lock = threading.Lock()
        self._failed = FailedRefreshes()
        # (spent refresh token still in the DB, renewed bundle). Memory only.
        self._unsaved: tuple[str, dict] | None = None
        self._ok_at: int | None = None
        self._error: str | None = None
        self._error_at: int | None = None

    # -- what a provider supplies ------------------------------------------

    @abstractmethod
    def bundle_of(self, record: ConnectionRecord) -> dict | None:
        """The login inside a stored record, or None when it holds none."""

    @abstractmethod
    def to_record(self, bundle: dict, previous: ConnectionRecord | None) -> ConnectionRecord:
        """The record to store for a renewed ``bundle``."""

    @abstractmethod
    def access_token(self, bundle: dict) -> str | None: ...

    @abstractmethod
    def refresh_token(self, bundle: dict) -> str | None: ...

    @abstractmethod
    def seconds_left(self, bundle: dict) -> float:
        """Seconds until the access token expires."""

    @abstractmethod
    def exchange(self, bundle: dict) -> dict:
        """Spend the refresh token upstream; return a new bundle, leave ``bundle`` alone."""

    # -- storage -----------------------------------------------------------

    def store(self) -> CredentialStore | None:
        """The app's CredentialStore, or None when the service isn't up yet."""
        try:
            from ..service.dependencies import get_service
            from .base import CredentialStore

            store = CredentialStore(get_service().config)
        except Exception:  # noqa: BLE001 - service not initialized (CLI contexts)
            return None
        return store if store.available else None

    def load(self) -> dict | None:
        """The current bundle: a renewal still waiting to be saved, else the stored one.

        The DB row is the only source: a login file on disk is never read, so a
        disconnected account stays disconnected. Never drops the waiting
        renewal: this read may be older than it.
        """
        unsaved = self._unsaved  # before the read, so a renewal saved meanwhile isn't missed
        store = self.store()
        return self._in_use(store.load(self.provider) if store else None, unsaved)

    def in_use(self, record: ConnectionRecord | None) -> dict | None:
        """:meth:`load` for a caller that already read the stored ``record``."""
        return self._in_use(record, self._unsaved)

    def _in_use(self, record: ConnectionRecord | None, unsaved: tuple[str, dict] | None) -> dict | None:
        bundle = self.bundle_of(record) if record else None
        if unsaved and bundle and self.refresh_token(bundle) == unsaved[0]:
            return unsaved[1]
        return bundle

    def refused(self, record: ConnectionRecord | None) -> bool:
        """Whether the last failed renewal was of the login ``record`` holds."""
        bundle = self.in_use(record)
        return bundle is not None and self._failed.still_failing(
            self.provider, self.refresh_token(bundle)) is not None

    def _save(self, spent: str, bundle: dict) -> None:
        """Save a renewed bundle, or keep it for the next try. Caller holds the lock."""

        def still_holds_spent(current: ConnectionRecord | None) -> bool:
            held = self.bundle_of(current) if current else None
            return held is not None and self.refresh_token(held) == spent

        try:
            store = self.store()
            if store is None:
                raise RuntimeError("credential storage is unavailable")
            previous = store.load(self.provider)
            saved = store.save_if(self.to_record(bundle, previous), still_holds_spent)
        except Exception as e:  # noqa: BLE001
            logger.warning("Renewed the %s login but could not save it; keeping it in memory "
                           "and retrying: %s", self.label, e)
            self._unsaved = (spent, bundle)
            self._record_outcome(f"rotated token not yet saved: {e}")
            return
        self._unsaved = None
        if not saved:
            logger.warning("The %s login changed during its renewal (reconnect or disconnect); "
                           "dropping the renewed one", self.label)
        self._record_outcome(None)

    # -- refresh -----------------------------------------------------------

    def refresh(self, *, buffer_s: float, force: bool = False,
                rejected_token_sha256: str | None = None) -> dict | None:
        """Renew the login if it expires within ``buffer_s`` or is forced.

        Returns the current bundle, renewed or not, or None when there is no
        login. Raises when the provider refuses or can't be reached.
        """
        with self._lock:
            if self._unsaved:
                self._save(*self._unsaved)
            bundle = self.load()
            if bundle is None:
                return None
            # A 401 is about the token ONE request used, not necessarily the
            # current one. Compared under the lock: everyone who lost token A
            # reuses B instead of each renewing B -> C -> D.
            if rejected_token_sha256 and token_sha256(self.access_token(bundle)) != rejected_token_sha256:
                force = False
            if not force and self.seconds_left(bundle) > buffer_s:
                return bundle
            sent = self.refresh_token(bundle)
            known = self._failed.still_failing(self.provider, sent)
            if known:
                self._record_event(credential_events.REFRESH_FAILED)
                raise RuntimeError(known)
            try:
                if not sent:
                    raise RuntimeError(f"the {self.label} login has no refresh token; reconnect it")
                renewed = self.exchange(bundle)
            except Exception as e:
                self._failed.remember(self.provider, sent, str(e))
                self._record_outcome(str(e))
                self._record_event(credential_events.REFRESH_FAILED)
                raise
            # The row holds an older token than the one just spent while an
            # earlier renewal is still unsaved.
            self._save(self._unsaved[0] if self._unsaved and bundle is self._unsaved[1] else sent, renewed)
            logger.info("Renewed the %s login", self.label)
            self._record_event(credential_events.REFRESHED)
            return renewed

    def current(self, *, buffer_s: float = REFRESH_BUFFER_S, force: bool = False,
                rejected_token_sha256: str | None = None) -> dict | None:
        """The bundle to use now: renewed when due, else what is stored."""
        bundle = self.load()
        if bundle is None or not (force or self.seconds_left(bundle) <= buffer_s):
            return bundle
        try:
            return self.refresh(buffer_s=buffer_s, force=force,
                                rejected_token_sha256=rejected_token_sha256) or bundle
        except Exception as e:  # noqa: BLE001 - recorded above; the old token may still work
            logger.warning("Could not renew the %s login: %s", self.label, e)
            return bundle

    # -- health ------------------------------------------------------------

    def _record_event(self, change: str) -> None:
        if self.event_name:
            credential_events.record(self.event_name, change)

    def _record_outcome(self, error: str | None) -> None:
        was_failing = self._error is not None
        now = int(time.time() * 1000)
        if error is None:
            self._ok_at, self._error, self._error_at = now, None, None
        else:
            self._error, self._error_at = error[:300], now
        if was_failing != (error is not None):
            # Provider health reads this without a credential write: publish the flip.
            from ..utils.health_changes import publish

            publish("refresh-outcome")

    def health(self) -> dict[str, Any]:
        """The last renewal's outcome (no tokens). While renewals fail, the
        current access token still has some time left: health warns then."""
        return {
            "last_refresh_at": self._ok_at,
            "last_refresh_error": self._error,
            "last_refresh_error_at": self._error_at,
        }


async def keep_fresh(logins: Callable[[], Iterable[RotatingLogin]]) -> None:
    """Renew each login before it expires, forever, even when nothing uses it.

    ``logins`` is asked again every round, so an added account joins. A failure
    waits for the next round; :meth:`RotatingLogin.current` is the backstop.
    """
    while True:
        for login in await asyncio.to_thread(lambda: list(logins())):
            try:
                await asyncio.to_thread(login.refresh, buffer_s=PROACTIVE_BUFFER_S)
            except Exception as e:  # noqa: BLE001
                logger.warning("Background renewal of the %s login failed (will retry): %s",
                               login.label, e)
        await asyncio.sleep(PROACTIVE_CHECK_S)
