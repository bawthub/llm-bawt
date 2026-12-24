"""Install registry and per-install outbox for remote bot mail (TASK-2946).

``remote_installs`` holds this install's own id (``is_self``) and every other
install heard from. A peer's label, the ``install`` part of its bots'
addresses here, is the slug of the connection this install holds to it, else
the name the peer gives itself. ``account`` is the account here a peer signed in
with the first time it called; nobody else may speak for it. ``remote_outbox`` keeps mail for a peer that
has no connection from here; the peer collects it over its own connection.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text

from ..utils.schema import SchemaBootstrapGuard, ensure_columns, ensure_relations

_RELATIONS = {
    "remote_installs": """
        CREATE TABLE IF NOT EXISTS remote_installs (
            install_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            is_self BOOLEAN NOT NULL DEFAULT false,
            connection_slug TEXT,
            account TEXT,
            last_seen TIMESTAMPTZ NOT NULL DEFAULT now(),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )""",
    "remote_installs_self": """
        CREATE UNIQUE INDEX IF NOT EXISTS remote_installs_self ON remote_installs (is_self) WHERE is_self""",
    "remote_outbox": """
        CREATE TABLE IF NOT EXISTS remote_outbox (
            id TEXT PRIMARY KEY,
            to_install_id TEXT NOT NULL,
            envelope JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            delivered_at TIMESTAMPTZ
        )""",
    "remote_outbox_pending": """
        CREATE INDEX IF NOT EXISTS remote_outbox_pending ON remote_outbox (to_install_id, created_at)
        WHERE delivered_at IS NULL""",
}
_schema_guard = SchemaBootstrapGuard()
FETCH_LIMIT = 20
MAX_ACKS = 100
DELIVERED_KEEP_DAYS = 7


class PeerAccountError(ValueError):
    """The install id belongs to another account."""


def _bootstrap(conn) -> None:
    ensure_relations(conn, _RELATIONS)
    ensure_columns(conn, "remote_installs", {"account": ("TEXT", None)})


@dataclass(frozen=True)
class Peer:
    install_id: str
    name: str
    connection_slug: str | None

    @property
    def label(self) -> str:
        return self.connection_slug or self.name


class RemoteMailStore:
    def __init__(self, engine) -> None:
        self.engine = engine

    def _conn(self):
        _schema_guard.run(self.engine, "remote-mail", _bootstrap)
        return self.engine.begin()

    # --- identity -----------------------------------------------------------

    def self_id(self) -> str:
        with self._conn() as conn:
            conn.execute(text("""
                INSERT INTO remote_installs (install_id, name, is_self) VALUES (:id, '', true)
                ON CONFLICT DO NOTHING"""), {"id": uuid.uuid4().hex})
            return conn.execute(text("SELECT install_id FROM remote_installs WHERE is_self")).scalar_one()

    # --- peers --------------------------------------------------------------

    def seen(self, install_id: str, name: str, connection_slug: str | None = None,
             account: str | None = None) -> Peer:
        """Record a peer heard from; a connection slug is kept once learned.

        ``account`` is who the peer signed in as when it called us. The first
        one owns the install id; another raises :class:`PeerAccountError`.
        """
        with self._conn() as conn:
            row = conn.execute(text("""
                INSERT INTO remote_installs (install_id, name, connection_slug, account)
                VALUES (:id, :name, :slug, :account)
                ON CONFLICT (install_id) DO UPDATE SET name = EXCLUDED.name, last_seen = now(),
                    connection_slug = COALESCE(EXCLUDED.connection_slug, remote_installs.connection_slug),
                    account = COALESCE(remote_installs.account, EXCLUDED.account)
                WHERE NOT remote_installs.is_self AND (remote_installs.account IS NULL
                    OR EXCLUDED.account IS NULL OR remote_installs.account = EXCLUDED.account)
                RETURNING install_id, name, connection_slug"""),
                {"id": install_id, "name": name, "slug": connection_slug, "account": account}).first()
            if row is None:
                if conn.execute(text("SELECT is_self FROM remote_installs WHERE install_id = :id"),
                                {"id": install_id}).scalar():
                    raise ValueError("own install id")
                raise PeerAccountError("this install is registered here to another account")
        return Peer(row.install_id, row.name, row.connection_slug)

    def peer_by_label(self, label: str) -> Peer | None:
        with self._conn() as conn:
            row = conn.execute(text("""
                SELECT install_id, name, connection_slug FROM remote_installs
                WHERE NOT is_self AND (connection_slug = :l OR (connection_slug IS NULL AND name = :l))
                ORDER BY (connection_slug IS NOT NULL) DESC, last_seen DESC LIMIT 1"""), {"l": label}).first()
        return Peer(row.install_id, row.name, row.connection_slug) if row else None

    # --- outbox -------------------------------------------------------------

    def enqueue(self, to_install_id: str, envelope: dict[str, Any]) -> str:
        with self._conn() as conn:
            conn.execute(text("""
                INSERT INTO remote_outbox (id, to_install_id, envelope) VALUES (:id, :to, CAST(:env AS jsonb))
                ON CONFLICT (id) DO NOTHING"""),
                {"id": envelope["id"], "to": to_install_id, "env": json.dumps(envelope)})
        return envelope["id"]

    def ack(self, install_id: str, ids: list[str]) -> int:
        ids = [i for i in ids if isinstance(i, str)][:MAX_ACKS]
        if not ids:
            return 0
        with self._conn() as conn:
            return conn.execute(text("""
                UPDATE remote_outbox SET delivered_at = now()
                WHERE to_install_id = :to AND id = ANY(:ids) AND delivered_at IS NULL"""),
                {"to": install_id, "ids": ids}).rowcount

    def pending(self, install_id: str) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(text("""
                SELECT envelope FROM remote_outbox WHERE to_install_id = :to AND delivered_at IS NULL
                ORDER BY created_at LIMIT :n"""), {"to": install_id, "n": FETCH_LIMIT}).all()
        return [r.envelope if isinstance(r.envelope, dict) else json.loads(r.envelope) for r in rows]

    def queued(self, install_id: str, mail_id: str) -> dict[str, Any] | None:
        """One uncollected envelope for ``install_id``, or None."""
        with self._conn() as conn:
            row = conn.execute(text("""
                SELECT envelope FROM remote_outbox
                WHERE to_install_id = :to AND id = :id AND delivered_at IS NULL"""),
                {"to": install_id, "id": mail_id}).first()
        return row.envelope if row else None

    def prune(self) -> int:
        """Delete mail collected more than ``DELIVERED_KEEP_DAYS`` ago."""
        with self._conn() as conn:
            return conn.execute(text("""
                DELETE FROM remote_outbox WHERE delivered_at < now() - make_interval(days => :days)"""),
                {"days": DELIVERED_KEEP_DAYS}).rowcount
