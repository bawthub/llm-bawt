"""Install registry and per-install outbox for remote bot mail (TASK-2946).

``remote_installs`` holds this install's own id (``is_self``) and every other
install heard from. A peer's label, the ``install`` part of its bots'
addresses here, is the slug of the connection this install holds to it, else
the name the peer gives itself. ``remote_outbox`` keeps mail for a peer that
has no connection from here; the peer collects it over its own connection.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text

from ..utils.schema import SchemaBootstrapGuard, ensure_relations

_RELATIONS = {
    "remote_installs": """
        CREATE TABLE IF NOT EXISTS remote_installs (
            install_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            is_self BOOLEAN NOT NULL DEFAULT false,
            connection_slug TEXT,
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
        _schema_guard.run(self.engine, "remote-mail", lambda conn: ensure_relations(conn, _RELATIONS))
        return self.engine.begin()

    # --- identity -----------------------------------------------------------

    def self_id(self) -> str:
        with self._conn() as conn:
            conn.execute(text("""
                INSERT INTO remote_installs (install_id, name, is_self) VALUES (:id, '', true)
                ON CONFLICT DO NOTHING"""), {"id": uuid.uuid4().hex})
            return conn.execute(text("SELECT install_id FROM remote_installs WHERE is_self")).scalar_one()

    # --- peers --------------------------------------------------------------

    def seen(self, install_id: str, name: str, connection_slug: str | None = None) -> Peer:
        """Record a peer heard from; a connection slug is kept once learned."""
        with self._conn() as conn:
            row = conn.execute(text("""
                INSERT INTO remote_installs (install_id, name, connection_slug) VALUES (:id, :name, :slug)
                ON CONFLICT (install_id) DO UPDATE SET name = EXCLUDED.name, last_seen = now(),
                    connection_slug = COALESCE(EXCLUDED.connection_slug, remote_installs.connection_slug)
                WHERE NOT remote_installs.is_self
                RETURNING install_id, name, connection_slug"""),
                {"id": install_id, "name": name, "slug": connection_slug}).first()
        if row is None:
            raise ValueError("own install id")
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
