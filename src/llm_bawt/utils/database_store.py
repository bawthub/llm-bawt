"""Base for stores that prepare their own tables on the shared engine."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Self

from sqlalchemy.engine import Engine

from .error_text import StoreUnavailable

logger = logging.getLogger(__name__)

# Preparing can block for a whole lock timeout, so callers during an outage
# share one attempt per interval instead of each waiting for their own.
RETRY_SECONDS = 5.0


class DatabaseStore:
    """A store whose ``engine`` is usable only once its tables are ready.

    A failed preparation (a lock timeout, a database restart) leaves ``engine``
    None and is tried again on a later use, so one bad moment never disables
    the store for the life of the process. ``engine`` stays None for good only
    when no database is configured.
    """

    store_label = "Database store"

    # Class defaults, so ``on_engine`` needs no ``__init__``. A subclass declares its own the same way.
    config: Any = None
    _engine: Engine | None = None
    _pending: Engine | None = None
    _preparing_thread: int | None = None
    _retry_at: float = 0.0
    # Announces changes to open windows; set by the stores that publish them.
    events: Any = None
    # Why ``engine`` is None although a database is configured.
    init_error: str | None = None

    @classmethod
    def on_engine(cls, engine: Engine | None, config: Any = None) -> Self:
        """The store on a database that is already prepared: no connection, no setup."""
        store = cls.__new__(cls)
        store._prepare_lock = threading.Lock()
        store.config, store.engine = config, engine
        return store

    def _open(self, config: Any, engine: Engine | None = None) -> None:
        """Prepare on ``engine`` (errors propagate) or on the shared engine."""
        self._prepare_lock = threading.Lock()
        if engine is not None:
            self.engine = engine
            self._prepare()
            return
        from .config import has_database_credentials
        from .db import get_shared_engine

        try:
            if not has_database_credentials(config):
                return
            self._pending = get_shared_engine(config)  # TASK-202: shared pool
        except Exception as exc:  # noqa: BLE001 - bad connection settings
            self.init_error = f"{self.store_label} DB unavailable: {exc}"
            logger.warning(self.init_error)
            return
        if self._pending is None:
            self.init_error = f"{self.store_label} DB URL unavailable"
            return
        self._try_prepare()

    def _prepare(self) -> None:
        """Create tables and run one-time upgrades; raise to be tried again."""
        self._ensure_tables_exist()

    def _ensure_tables_exist(self) -> None:
        """Nothing to do for a store whose tables a migration owns."""

    @property
    def engine(self) -> Engine | None:
        if self._engine is not None or self._pending is None:
            return self._engine
        if self._preparing_thread == threading.get_ident():
            return self._pending
        if time.monotonic() >= self._retry_at:
            self._try_prepare()
        return self._engine

    @engine.setter
    def engine(self, engine: Engine | None) -> None:
        self._engine, self._pending = engine, None

    def _try_prepare(self) -> None:
        # One caller tries; the others see the store as still unavailable.
        if not self._prepare_lock.acquire(blocking=False):
            return
        try:
            if self._pending is None:
                return
            self._preparing_thread = threading.get_ident()
            try:
                self._prepare()
            except Exception as exc:  # noqa: BLE001 - reported, and tried again
                self.init_error = f"{self.store_label} DB unavailable: {exc}"
                self._retry_at = time.monotonic() + RETRY_SECONDS
                logger.warning("%s; trying again on a later use", self.init_error)
                return
            finally:
                self._preparing_thread = None
            if self.init_error is not None:
                logger.info("%s DB available again", self.store_label)
            self.init_error = None
            self.engine = self._pending
        finally:
            self._prepare_lock.release()

    def require_ready(self) -> None:
        """Raise when a configured database is not ready for this store."""
        if self.engine is None and self.init_error is not None:
            raise StoreUnavailable(f"{self.store_label} database is unavailable")


class StorePart:
    """One subject's queries on a ``DatabaseStore``'s engine.

    It asks the store for the engine on every use, because a store that is
    still waiting for its database gets one later.
    """

    def __init__(self, store: DatabaseStore) -> None:
        self._store = store

    @property
    def engine(self) -> Engine | None:
        return self._store.engine

    @property
    def events(self) -> Any:
        return self._store.events
