"""Caller-safe exception text (TASK-1565, TASK-1611).

An exception's text can name infrastructure: a psycopg2 connect error carries
the DB host, IP and user. Text that reaches a caller (HTTP body, SSE frame,
task result, status field) uses these helpers: a DB/Redis driver error is
replaced by generic text plus the exception type and a short ``ref``, and the
full text is logged under the same ref so an operator can match the two.
Domain errors keep their message, which is written for the caller.

Standard library only, so CLI and memory modules can use it without the
optional web service dependencies.
"""

from __future__ import annotations

import logging
import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger("llm_bawt.service.http_errors")

SEE_LOG = "see the app log"

_failing: dict[str, str] = {}

# Driver packages whose exception text names the DB/Redis host, IP or user.
# Matched on the top-level module of every exception in the chain, so a
# domain error raised ``from`` a driver error is caught too.
_INFRASTRUCTURE_MODULES = frozenset({"psycopg", "psycopg2", "psycopg_pool", "sqlalchemy", "asyncpg", "redis"})


class StoreUnavailable(RuntimeError):
    """A read or write couldn't reach its store; an outage, never "no data".

    The message is written for the caller and shown as is, even when raised
    ``from`` a driver error. The service answers 503 with it.
    """


def new_error_ref() -> str:
    """Short correlation id shared by a sanitized message and its log line."""
    return secrets.token_hex(4)


def internal_error_detail(exc: BaseException, public: str = "Internal error", ref: str | None = None) -> str:
    """Caller-safe text: ``public`` plus the exception type (and ``ref``), never its message."""
    tag = f"{type(exc).__name__}, ref {ref}" if ref else type(exc).__name__
    return f"{public} ({tag}); {SEE_LOG}"


def names_infrastructure(exc: BaseException) -> bool:
    """True if ``exc`` or anything in its cause/context chain is a DB/Redis driver error.

    A :class:`StoreUnavailable` is exempt: its text is already caller-safe.
    """
    if isinstance(exc, StoreUnavailable):
        return False
    seen: set[int] = set()
    pending: list[BaseException | None] = [exc]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if type(current).__module__.split(".", 1)[0] in _INFRASTRUCTURE_MODULES:
            return True
        pending.extend((current.__cause__, current.__context__))
    return False


def is_bad_input(exc: BaseException) -> bool:
    """True when this one row or job is at fault, so it alone is failed.

    False for database trouble (outage, lock timeout, deadlock), which passes.
    """
    return type(exc).__name__ in {"DataError", "IntegrityError"} or not (
        isinstance(exc, StoreUnavailable) or names_infrastructure(exc))


@contextmanager
def store_errors(action: str) -> Iterator[None]:
    """Raise :class:`StoreUnavailable` ("Couldn't {action}") for a driver error.

    A ``with`` block or a decorator for a store call, so an outage reaches the
    caller as an outage. Any other exception passes through unchanged.
    """
    try:
        yield
    except Exception as exc:
        if not names_infrastructure(exc):
            raise
        raise StoreUnavailable(f"Couldn't {action}. Try again in a moment.") from exc


def note_fallback(what: str, exc: BaseException | None) -> None:
    """Warn when reading ``what`` starts failing and its fallback takes over.

    For reads that carry on without their stored value. Call it with None after
    a good read, so a long outage logs one line instead of one per read.
    """
    if exc is None:
        if _failing.pop(what, None):
            logger.info("%s can be read again", what)
        return
    kind = type(exc).__name__
    if _failing.get(what) != kind:
        _failing[what] = kind
        logger.warning("Couldn't read %s (%s: %s); using the fallback", what, kind, exc)


class FailureLog:
    """Logs an outage of ``what`` once instead of on every retry.

    The first failure of each kind is logged with its traceback, the rest are
    counted in a line every few minutes, and the first success ends the outage.
    """

    REPEAT_SECONDS = 300.0

    def __init__(self, what: str, log: logging.Logger = logger):
        self.what = what
        self.log = log
        self._end()

    def _end(self) -> None:
        self._refs: dict[str, str] = {}
        self._count = 0
        self._noted_at = 0.0

    def failed(self, exc: BaseException) -> str:
        """Record one failure; returns the ref its traceback was logged under."""
        self._count += 1
        now = time.monotonic()
        kind = type(exc).__name__
        ref = self._refs.get(kind)
        if ref is None:
            ref = self._refs[kind] = new_error_ref()
            self._noted_at = now
            self.log.error("%s failed [ref %s]; retrying: %s", self.what, ref, exc, exc_info=exc)
        elif now - self._noted_at >= self.REPEAT_SECONDS:
            self._noted_at = now
            self.log.warning("%s still failing: %d times so far [ref %s]", self.what, self._count, ref)
        return ref

    def succeeded(self) -> None:
        if self._count:
            self.log.info("%s works again after %d failure(s)", self.what, self._count)
            self._end()


def safe_error_text(exc: BaseException, public: str = "Internal error") -> str:
    """:func:`client_error_text` for callers that already log the traceback.

    Use where a caught exception becomes a string stored in a result, status
    or history row that a caller can later read. Logs one line tying the ref
    to the full text, without a second traceback.
    """
    if not names_infrastructure(exc):
        return str(exc)
    ref = new_error_ref()
    logger.warning("%s [ref %s]: %s", public, ref, exc)
    return internal_error_detail(exc, public, ref)


def client_error_text(exc: BaseException, context: str, public: str = "Internal error") -> str:
    """Text for a caller-visible error frame or detail field.

    Domain errors keep their message; a DB/Redis driver error anywhere in the
    chain is logged in full under ``context`` and replaced by
    :func:`internal_error_detail`.
    """
    if not names_infrastructure(exc):
        return str(exc)
    ref = new_error_ref()
    logger.error("%s [ref %s]: %s", context, ref, exc, exc_info=exc)
    return internal_error_detail(exc, public, ref)
