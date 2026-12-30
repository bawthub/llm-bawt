"""Remote MCP server rows and their bot/tag grants (TASK-2610).

SQL only. Secrets (bearer tokens, OAuth client registration and tokens) never
live here: they stay in the encrypted integration store under ``mcp:<slug>``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from sqlalchemy import text

TRANSPORTS = ("streamable_http", "sse")
AUTH_KINDS = ("oauth", "bearer", "none")
GRANT_SCOPES = ("bot", "tag")
#: Built-in MCP servers whose names a remote server may never take.
RESERVED_SLUGS = frozenset({"bawthub", "playwright", "crawl4ai", "mcp", "homeassistant", "ha"})
#: Lowercase, starts with a letter, no double underscore: tools are named ``<slug>__<tool>``.
SLUG_RE = re.compile(r"^[a-z][a-z0-9_-]{0,30}$")


class McpServerError(Exception):
    """A bounded public error code; never contains a secret or an upstream body."""


@dataclass(frozen=True)
class McpServer:
    slug: str
    name: str
    url: str
    transport: str
    auth_kind: str
    enabled: bool
    #: Random per-row identity. Every stored secret records it, so a slug that
    #: was removed and re-added never uses the earlier server's credentials.
    generation: str = ""
    #: Who last changed the row; the person told when its sign-in needs renewal.
    updated_by: str | None = field(default=None, compare=False)

    def public(self) -> dict:
        """What any signed-in person may see: the server's origin, never its path or query."""
        return {"slug": self.slug, "name": self.name, "url": display_url(self.url),
                "transport": self.transport, "auth_kind": self.auth_kind, "enabled": self.enabled}


@dataclass(frozen=True)
class Grant:
    scope_type: str
    scope_id: str


def validate_slug(slug: str) -> str:
    if not isinstance(slug, str) or not SLUG_RE.fullmatch(slug) or "__" in slug or slug.endswith(("_", "-")):
        raise McpServerError("invalid_slug")
    if slug in RESERVED_SLUGS:
        raise McpServerError("reserved_slug")
    return slug


def validate_url(url: str) -> str:
    """An absolute http(s) URL without credentials or fragment (the MCP resource identifier)."""
    url = (url or "").strip() if isinstance(url, str) else ""
    if not url or len(url) > 2048 or any(ord(c) < 0x21 or ord(c) == 0x7F for c in url) or "\\" in url:
        raise McpServerError("invalid_url")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise McpServerError("invalid_url") from exc
    if (parts.scheme not in ("https", "http") or not parts.hostname or "@" in parts.netloc
            or parts.fragment or url.endswith("#") or port == 0):
        raise McpServerError("invalid_url")
    return url


def display_url(url: str) -> str:
    """The server's origin, with "/…" when there is more; a path or query may carry a credential."""
    parts = urlsplit(url)
    more = parts.path not in ("", "/") or parts.query
    return f"{parts.scheme}://{parts.netloc}" + ("/…" if more else "")


def _row(r) -> McpServer:
    return McpServer(r.slug, r.name, r.url, r.transport, r.auth_kind, r.enabled, r.generation,
                     getattr(r, "updated_by", None))


def _add_grants(conn, slug: str, grants: Iterable[Grant], actor: str | None) -> None:
    for g in grants:
        conn.execute(text("""
            INSERT INTO mcp_server_grants (server_slug, scope_type, scope_id, updated_by)
            VALUES (:s, :t, :i, :a) ON CONFLICT DO NOTHING"""),
            {"s": slug, "t": g.scope_type, "i": g.scope_id, "a": actor})


class McpServerStore:
    def __init__(self, engine) -> None:
        self.engine = engine

    def _conn(self):
        if self.engine is None:
            raise McpServerError("storage_unavailable")
        return self.engine.begin()

    def list(self) -> list[McpServer]:
        with self._conn() as conn:
            rows = conn.execute(text("SELECT * FROM mcp_servers ORDER BY slug")).all()
        return [_row(r) for r in rows]

    def get(self, slug: str) -> McpServer | None:
        with self._conn() as conn:
            r = conn.execute(text("SELECT * FROM mcp_servers WHERE slug = :s"), {"s": slug}).first()
        return _row(r) if r else None

    def create(self, server: McpServer, actor: str | None, grants: Iterable[Grant] = ()) -> None:
        """Add a server and who may use it, or neither."""
        with self._conn() as conn:
            inserted = conn.execute(text("""
                INSERT INTO mcp_servers (slug, name, url, transport, auth_kind, enabled, generation, updated_by)
                VALUES (:slug, :name, :url, :transport, :auth_kind, :enabled, :generation, :actor)
                ON CONFLICT (slug) DO NOTHING"""),
                {"slug": server.slug, "name": server.name, "url": server.url, "transport": server.transport,
                 "auth_kind": server.auth_kind, "enabled": server.enabled, "generation": server.generation,
                 "actor": actor}).rowcount
            if inserted != 1:
                raise McpServerError("slug_taken")
            _add_grants(conn, server.slug, grants, actor)

    def update(self, slug: str, *, name: str | None, enabled: bool | None, actor: str | None) -> bool:
        with self._conn() as conn:
            return conn.execute(text("""
                UPDATE mcp_servers SET name = COALESCE(:name, name), enabled = COALESCE(:enabled, enabled),
                       updated_by = :actor, updated_at = now() WHERE slug = :slug"""),
                {"slug": slug, "name": name, "enabled": enabled, "actor": actor}).rowcount == 1

    def delete(self, slug: str) -> bool:
        with self._conn() as conn:
            return conn.execute(text("DELETE FROM mcp_servers WHERE slug = :s"), {"s": slug}).rowcount == 1

    def grants(self, slug: str) -> list[Grant]:
        with self._conn() as conn:
            rows = conn.execute(text("""
                SELECT scope_type, scope_id FROM mcp_server_grants WHERE server_slug = :s
                ORDER BY scope_type, scope_id"""), {"s": slug}).all()
        return [Grant(r.scope_type, r.scope_id) for r in rows]

    def set_grants(self, slug: str, grants: list[Grant], actor: str | None) -> None:
        """Replace a server's grants in one transaction."""
        with self._conn() as conn:
            if conn.execute(text("SELECT 1 FROM mcp_servers WHERE slug = :s FOR UPDATE"), {"s": slug}).first() is None:
                raise McpServerError("not_found")
            conn.execute(text("DELETE FROM mcp_server_grants WHERE server_slug = :s"), {"s": slug})
            _add_grants(conn, slug, grants, actor)

    def servers_for(self, bot_slug: str, tags: Iterable[str]) -> list[McpServer]:
        """Enabled servers granted to this bot directly or through one of its tags."""
        with self._conn() as conn:
            rows = conn.execute(text("""
                SELECT DISTINCT s.* FROM mcp_servers s JOIN mcp_server_grants g ON g.server_slug = s.slug
                WHERE s.enabled AND ((g.scope_type = 'bot' AND g.scope_id = :bot)
                                     OR (g.scope_type = 'tag' AND g.scope_id = ANY(:tags)))
                ORDER BY s.slug"""), {"bot": bot_slug, "tags": list(tags)}).all()
        return [_row(r) for r in rows]
