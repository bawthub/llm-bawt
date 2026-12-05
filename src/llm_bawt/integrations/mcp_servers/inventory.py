"""MCP servers the agent bridges load directly (TASK-2845).

Each bridge reports its harness config's servers to Redis
(``agent_bridge.mcp_inventory``). This merges those reports into one read-only
row per server name, listing which bridges have it, for Settings > MCP servers.
"""
from __future__ import annotations

import json
import re
from typing import Any

KEY_RE = re.compile(r"^agent:mcp_inventory:([A-Za-z0-9_.-]+):([a-z0-9_-]+)$")
_FIELDS = ("name", "transport", "target")


def merge(reports: list[tuple[str, str, str | None]]) -> list[dict]:
    """``reports``: (slot, backend, raw JSON). One row per server name.

    A name whose transport or target differs between bridges gets one row per
    variant, so nothing a bridge actually loads is hidden behind another's.
    """
    rows: dict[tuple, dict] = {}
    for slot, backend, raw in reports:
        try:
            record = json.loads(raw) if raw else None
        except ValueError:
            continue
        if not isinstance(record, dict) or not isinstance(record.get("servers"), list):
            continue
        harness = record.get("harness") if record.get("harness") in ("claude", "codex") else "claude"
        for server in record["servers"]:
            if not isinstance(server, dict) or not all(isinstance(server.get(f), str) for f in _FIELDS):
                continue
            key = tuple(server[f] for f in _FIELDS)
            row = rows.setdefault(key, {**{f: server[f] for f in _FIELDS}, "built_in": True,
                                        "hand_added": False, "bridges": []})
            row["hand_added"] |= server.get("built_in") is False
            row["bridges"].append({"harness": harness, "backend": backend, "slot": slot})
    for row in rows.values():
        row["bridges"].sort(key=lambda b: (b["harness"], b["slot"] != "mansion", b["slot"], b["backend"]))
    return sorted(rows.values(), key=lambda r: (r["hand_added"], r["name"], r["target"]))


async def read(client: Any) -> list[dict]:
    reports: list[tuple[str, str, str | None]] = []
    async for key in client.scan_iter(match="agent:mcp_inventory:*", count=200):
        if m := KEY_RE.match(key):
            reports.append((m.group(1), m.group(2), await client.get(key)))
    return merge(reports)


async def read_inventory(redis_url: str) -> list[dict] | None:
    """The merged rows, or None when Redis can't be read (shown as unknown, not empty)."""
    import redis.asyncio as aioredis

    client = aioredis.from_url(redis_url, decode_responses=True,
                               socket_timeout=2.0, socket_connect_timeout=2.0)
    try:
        return await read(client)
    except Exception:
        return None
    finally:
        await client.aclose()
