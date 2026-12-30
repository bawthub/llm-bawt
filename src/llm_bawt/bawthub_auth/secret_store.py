"""Encrypted named secrets for BawtHub auth (TASK-1467 §10, TASK-1472).

BawtHub keeps its session-signing secret and OIDC client secrets here, read
through the service-token-gated ``/v1/internal/secrets/bawthub-auth/*`` API.

TASK-2942: the same table holds the secrets a user gives bots through the
in-chat secret form, as ``bot/<name>``. Only those may expire: a bot secret
with ``expires_at`` in the past is deleted the next time anything reads or
lists it, so it is never returned after its expiry.

TASK-3871: a signed-in person may view a bot secret (``reveal``); each view
is recorded by name, person and time in ``bot_secret_reveals``, never the value.

TASK-4735: a bot secret also says what it is for, the bot that asked for it and
the person who saved it. ``edit`` changes any of value, purpose and expiry and
leaves the rest as it was.

Values are encrypted with the provider-credential Fernet envelope
(``providers.crypto``). They live in their own table, not in
``runtime_settings``: the generic ``/v1/settings`` routes list and overwrite
that table without the service token, and an overwritten session secret would
let a caller forge BawtHub sessions. Reads accept only ciphertext, so a
plaintext row written behind the API's back is refused rather than trusted.
"""

from __future__ import annotations

import re
import secrets as token_source
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import Column, DateTime, MetaData, String, Table, Text, delete, select, update
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Connection, Engine

from llm_bawt.providers import crypto

SESSION_SECRET = "session-secret"
# TASK-2812: the web push VAPID key pair, generated once by BawtHub.
WEB_PUSH_VAPID = "web-push/vapid"
_OIDC_NAME = re.compile(r"oidc/[a-z0-9][a-z0-9_-]{0,62}")
# TASK-2458: credentials BawtHub monitors send to the services they probe.
_MONITOR_NAME = re.compile(r"monitor/[a-z0-9][a-z0-9_-]{0,62}")
# TASK-3041: admin credentials BawtHub uses to manage an outside service it runs
# (for example the install name service).
_SERVICE_NAME = re.compile(r"service/[a-z0-9][a-z0-9_-]{0,62}")
# TASK-2942: secrets the user typed into a bot's in-chat secret form.
BOT_PREFIX = "bot/"
_BOT_SHORT_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,62}")
# TASK-3871: short-lived copies a bot script stores for the user to view.
SHARED_PREFIX = "show-"
_SHARED_NAME = re.compile(re.escape(SHARED_PREFIX) + r"[0-9a-f]{16}")
MAX_VALUE_CHARS = 8192
MAX_PURPOSE_CHARS = 300
# ON CONFLICT DO NOTHING is the create-if-absent fence; both dialects have it.
_UPSERT_DIALECTS = {"postgresql": postgresql, "sqlite": sqlite}

_metadata = MetaData()
_secrets = Table(
    "bawthub_auth_secrets", _metadata,
    Column("name", String(80), primary_key=True),
    Column("value_enc", Text, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=True),
    Column("purpose", Text, nullable=True),
    Column("asked_by", String(255), nullable=True),
    Column("added_by", String(255), nullable=True),
)
_INFO = (_secrets.c.name, _secrets.c.created_at, _secrets.c.updated_at, _secrets.c.expires_at,
         _secrets.c.purpose, _secrets.c.asked_by, _secrets.c.added_by)
_reveals = Table(
    "bot_secret_reveals", _metadata,
    Column("id", String(32), primary_key=True),
    Column("name", String(80), nullable=False),
    Column("user_id", String(255), nullable=False),
    Column("revealed_at", DateTime(timezone=True), nullable=False, index=True),
)


class SecretUnreadable(Exception):
    """A stored value can't be decrypted (wrong key, or not ciphertext)."""


@dataclass(frozen=True)
class BotSecretInfo:
    """A bot secret's name, dates, purpose and origin. Never carries the value."""

    name: str  # short name, without ``bot/``
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None
    purpose: str | None = None
    asked_by: str | None = None  # the bot whose form it was saved in
    added_by: str | None = None  # the person who saved it


@dataclass(frozen=True)
class SecretNote:
    """What a save says about a bot secret; an unset field keeps what is stored."""

    purpose: str | None = None
    asked_by: str | None = None
    added_by: str | None = None

    def values(self) -> dict[str, str]:
        return {key: value for key, value in vars(self).items() if value}


def valid_bot_secret_name(short_name: str) -> bool:
    """A bot secret's short name: lowercase letters, digits, ``_ . -``."""
    return _BOT_SHORT_NAME.fullmatch(short_name) is not None


def is_bot_secret(name: str) -> bool:
    return name.startswith(BOT_PREFIX) and valid_bot_secret_name(name[len(BOT_PREFIX):])


def valid_secret_name(name: str) -> bool:
    """Only ``session-secret``, ``web-push/vapid``, ``oidc/<providerId>``,
    ``monitor/<name>``, ``service/<name>`` and ``bot/<name>`` exist."""
    return (name in (SESSION_SECRET, WEB_PUSH_VAPID) or _OIDC_NAME.fullmatch(name) is not None
            or _MONITOR_NAME.fullmatch(name) is not None
            or _SERVICE_NAME.fullmatch(name) is not None or is_bot_secret(name))


def is_create_only(name: str) -> bool:
    """``session-secret`` and the VAPID pair are written once (create-if-absent:
    replacing the VAPID pair would orphan every device subscription); OIDC,
    monitor, service and bot credentials upsert, so a rotated token replaces the old one
    in place."""
    return name in (SESSION_SECRET, WEB_PUSH_VAPID)


class BawtHubAuthSecretStore:
    """Get, create-if-absent, upsert and (bot secrets only) list and delete."""

    def __init__(self, engine: Engine, now=lambda: datetime.now(UTC)):
        self.engine = engine
        self._now = now

    def get(self, name: str) -> str | None:
        _require_name(name)
        with self.engine.begin() as conn:
            self._purge_expired(conn)
            return self._read(conn, name)

    def reveal(self, name: str, user_id: str) -> str | None:
        """A bot secret's value for ``user_id`` to look at, recorded in the same
        transaction: a view that can't be recorded returns no value."""
        if not is_bot_secret(name):
            raise ValueError("only bot secrets can be revealed")
        if not user_id:
            raise ValueError("a reveal needs a user")
        with self.engine.begin() as conn:
            self._purge_expired(conn)
            value = self._read(conn, name)
            if value is not None:
                conn.execute(_reveals.insert().values(
                    id=token_source.token_hex(16), name=name, user_id=user_id, revealed_at=self._now()))
            return value

    def share(self, value: str, expires_at: datetime) -> str:
        """Store ``value`` under a new random short name, which is returned.
        Never replaces a stored secret."""
        while True:
            short_name = SHARED_PREFIX + token_source.token_hex(8)
            with self.engine.begin() as conn:
                self._purge_expired(conn)
                if self._insert(conn, BOT_PREFIX + short_name, value, expires_at):
                    return short_name

    @staticmethod
    def _read(conn: Connection, name: str) -> str | None:
        stored = conn.execute(
            select(_secrets.c.value_enc).where(_secrets.c.name == name)
        ).scalar_one_or_none()
        if stored is None:
            return None
        if not crypto.is_encrypted(stored):
            raise SecretUnreadable(name)
        try:
            return crypto.decrypt(stored)
        except Exception as error:  # noqa: BLE001 - any decrypt failure is unreadable
            raise SecretUnreadable(name) from error

    def create_if_absent(self, name: str, value: str, expires_at: datetime | None = None,
                         note: SecretNote = SecretNote()) -> bool:
        """Store ``value`` unless ``name`` exists. True when this call created it."""
        _require_bot_fields(name, expires_at, note)
        with self.engine.begin() as conn:
            self._purge_expired(conn)
            return self._insert(conn, name, value, expires_at, note)

    def put(self, name: str, value: str, expires_at: datetime | None = None,
            note: SecretNote = SecretNote()) -> bool:
        """Create or replace ``name``. True when this call created it.

        ``expires_at`` applies to bot secrets only and replaces any earlier
        expiry; ``None`` keeps the secret until it is deleted.
        """
        _require_bot_fields(name, expires_at, note)
        with self.engine.begin() as conn:
            self._purge_expired(conn)
            if self._insert(conn, name, value, expires_at, note):
                return True
            conn.execute(
                update(_secrets).where(_secrets.c.name == name)
                .values(value_enc=_encrypt(value), updated_at=self._now(), expires_at=expires_at, **note.values())
            )
            return False

    def edit(self, name: str, changes: dict[str, object]) -> BotSecretInfo | None:
        """Change only the given ``value``, ``purpose`` and ``expires_at`` of a bot secret.

        ``updated_at`` moves with the value alone, so it says how old the value is.
        ``None`` when the secret isn't stored.
        """
        if not is_bot_secret(name):
            raise ValueError("only bot secrets can be edited")
        columns = {key: changes[key] for key in ("purpose", "expires_at") if key in changes}
        if "value" in changes:
            columns |= {"value_enc": _encrypt(str(changes["value"])), "updated_at": self._now()}
        with self.engine.begin() as conn:
            self._purge_expired(conn)
            if columns:
                conn.execute(update(_secrets).where(_secrets.c.name == name).values(**columns))
            row = conn.execute(select(*_INFO).where(_secrets.c.name == name)).one_or_none()
        return _info(row) if row else None

    def info(self, name: str) -> BotSecretInfo | None:
        """A bot secret's dates, or ``None`` when it isn't stored (or has expired)."""
        if not is_bot_secret(name):
            raise ValueError("unknown secret name")
        with self.engine.begin() as conn:
            self._purge_expired(conn)
            row = conn.execute(select(*_INFO).where(_secrets.c.name == name)).one_or_none()
        return _info(row) if row else None

    def list_bot(self) -> list[BotSecretInfo]:
        """Every unexpired bot secret, by name, without the short-lived copies ``share`` makes.
        Values are never read."""
        with self.engine.begin() as conn:
            self._purge_expired(conn)
            rows = conn.execute(
                select(*_INFO).where(_secrets.c.name.like(BOT_PREFIX + "%")).order_by(_secrets.c.name)
            ).all()
        return [_info(row) for row in rows if is_bot_secret(row.name) and not _is_shared_copy(row)]

    def delete(self, name: str) -> bool:
        """Delete a bot secret. True when one was deleted."""
        if not is_bot_secret(name):
            raise ValueError("only bot secrets can be deleted")
        with self.engine.begin() as conn:
            return conn.execute(delete(_secrets).where(_secrets.c.name == name)).rowcount > 0

    def _purge_expired(self, conn: Connection) -> None:
        conn.execute(delete(_secrets).where(
            _secrets.c.name.like(BOT_PREFIX + "%"),
            _secrets.c.expires_at.is_not(None),
            _secrets.c.expires_at <= self._now(),
        ))

    def _insert(self, conn, name: str, value: str, expires_at: datetime | None,
                note: SecretNote = SecretNote()) -> bool:
        now = self._now()
        dialect = _UPSERT_DIALECTS[conn.dialect.name]
        statement = dialect.insert(_secrets).values(
            name=name, value_enc=_encrypt(value), created_at=now, updated_at=now, expires_at=expires_at,
            **note.values(),
        ).on_conflict_do_nothing(index_elements=[_secrets.c.name])
        return conn.execute(statement).rowcount == 1


def _is_shared_copy(row) -> bool:
    """``share`` always sets an expiry and never says who saved it; anything else is listed whatever its name."""
    return (_SHARED_NAME.fullmatch(row.name[len(BOT_PREFIX):]) is not None
            and row.expires_at is not None and row.added_by is None)


def _info(row) -> BotSecretInfo:
    return BotSecretInfo(name=row.name[len(BOT_PREFIX):], created_at=_aware(row.created_at),
                         updated_at=_aware(row.updated_at), expires_at=_aware(row.expires_at),
                         purpose=row.purpose, asked_by=row.asked_by, added_by=row.added_by)


def _aware(value: datetime | None) -> datetime | None:
    # SQLite returns naive datetimes; every stored time is UTC.
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _require_name(name: str) -> None:
    if not valid_secret_name(name):
        raise ValueError("unknown secret name")


def _require_bot_fields(name: str, expires_at: datetime | None, note: SecretNote) -> None:
    _require_name(name)
    if (expires_at is not None or note.values()) and not is_bot_secret(name):
        raise ValueError("only bot secrets expire or carry a purpose")


def _encrypt(value: str) -> str:
    if not value or len(value) > MAX_VALUE_CHARS:
        raise ValueError("secret value must be 1..%d characters" % MAX_VALUE_CHARS)
    return crypto.encrypt(value)
